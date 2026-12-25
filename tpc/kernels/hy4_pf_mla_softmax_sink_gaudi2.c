// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash ULTRA-FAST 2-Head Interleaved Compact Prefill 128-Wide BF16 Bit-Trick Exp2 MLA Softmax!
//   1. 2-head simultaneous interleaving (h0, h1) for BOTH SWA NV==5 AND Sparse NV==16 -> cuts serial rmax/rsum/exp/recip stalls ~2x!
//   2. ZERO prologue sink sweep (L0D-cached lazy sink reads) + in-place coord increments (0 IRF spills!).
//   3. 5-op BF16 bit-trick exp2 with 16-entry borrow-free correction LUT (cos=0.999991 vs F32!).
// Tensors (dim 0 fastest):
//   scores_bf bf16 [S, D1, D2]
//   sinks     f32  [H]
//   pos       i32  [T]
//   probs     bf16 [S, D1, D2]
// Scalar params: scale (0.0625f), mode (int: 0=dense, 1=swa, 3=sparse4), win_base (int), s_valid (int), swap_th (int), t_off (int).
// Index space: [T_sub * H].
#include "hy4_math_gaudi2.h"

__local__ bfloat128 hy4_pfsm_b0[16];  // 4 KiB VLM (head A)
__local__ bfloat128 hy4_pfsm_b1[16];  // 4 KiB VLM (head B)
__local__ short128  hy4_pfsm_swm[5];  // 1.25 KiB VLM (SWA masks -> frees 5 VRF regs across whole kernel!)

static inline bfloat128 hy4_exp2_corr_lut_(void) {
    const ushort128 l16u = read_lane_id_2b_b() & (ushort128)15;
    const short128 l16 = *((short128*)&l16u);
    short128 tc = (short128)0;
    tc = v_i16_sel_eq_i16_b(l16, (short)1,  (short)3,  tc);
    tc = v_i16_sel_eq_i16_b(l16, (short)2,  (short)5,  tc);
    tc = v_i16_sel_eq_i16_b(l16, (short)3,  (short)7,  tc);
    tc = v_i16_sel_eq_i16_b(l16, (short)4,  (short)8,  tc);
    tc = v_i16_sel_eq_i16_b(l16, (short)5,  (short)9,  tc);
    tc = v_i16_sel_eq_i16_b(l16, (short)6,  (short)10, tc);
    tc = v_i16_sel_eq_i16_b(l16, (short)7,  (short)11, tc);
    tc = v_i16_sel_eq_i16_b(l16, (short)8,  (short)11, tc);
    tc = v_i16_sel_eq_i16_b(l16, (short)9,  (short)11, tc);
    tc = v_i16_sel_eq_i16_b(l16, (short)10, (short)10, tc);
    tc = v_i16_sel_eq_i16_b(l16, (short)11, (short)9,  tc);
    tc = v_i16_sel_eq_i16_b(l16, (short)12, (short)8,  tc);
    tc = v_i16_sel_eq_i16_b(l16, (short)13, (short)6,  tc);
    tc = v_i16_sel_eq_i16_b(l16, (short)14, (short)4,  tc);
    tc = v_i16_sel_eq_i16_b(l16, (short)15, (short)2,  tc);
    return *((bfloat128*)&tc);
}

#define HY4_EXP2_BF16_X4(S0, S1, S2, S3, RM, E0, E1, E2, E3) do { \
    const bfloat128 _ts0 = v_bf16_max_b(((S0) - (RM)) * sc128_b, min_ts_b); \
    const bfloat128 _ts1 = v_bf16_max_b(((S1) - (RM)) * sc128_b, min_ts_b); \
    const bfloat128 _ts2 = v_bf16_max_b(((S2) - (RM)) * sc128_b, min_ts_b); \
    const bfloat128 _ts3 = v_bf16_max_b(((S3) - (RM)) * sc128_b, min_ts_b); \
    const short128 _q0 = v_convert_bf16_to_i16_b(_ts0, SW_RD); \
    const short128 _q1 = v_convert_bf16_to_i16_b(_ts1, SW_RD); \
    const short128 _q2 = v_convert_bf16_to_i16_b(_ts2, SW_RD); \
    const short128 _q3 = v_convert_bf16_to_i16_b(_ts3, SW_RD); \
    const short128 _i0 = ((_q0 >> (short)3) & (short128)15) | (short128)0x80; \
    const short128 _i1 = ((_q1 >> (short)3) & (short128)15) | (short128)0x80; \
    const short128 _i2 = ((_q2 >> (short)3) & (short128)15) | (short128)0x80; \
    const short128 _i3 = ((_q3 >> (short)3) & (short128)15) | (short128)0x80; \
    const bfloat128 _c0 = v_bf16_shuffle_b(corr_tab, *((uchar256*)&_i0), 0, (bfloat128)0); \
    const bfloat128 _c1 = v_bf16_shuffle_b(corr_tab, *((uchar256*)&_i1), 0, (bfloat128)0); \
    const bfloat128 _c2 = v_bf16_shuffle_b(corr_tab, *((uchar256*)&_i2), 0, (bfloat128)0); \
    const bfloat128 _c3 = v_bf16_shuffle_b(corr_tab, *((uchar256*)&_i3), 0, (bfloat128)0); \
    const short128 _r0 = (_q0 + (short128)0x3f80) - *((short128*)&_c0); \
    const short128 _r1 = (_q1 + (short128)0x3f80) - *((short128*)&_c1); \
    const short128 _r2 = (_q2 + (short128)0x3f80) - *((short128*)&_c2); \
    const short128 _r3 = (_q3 + (short128)0x3f80) - *((short128*)&_c3); \
    (E0) = *((bfloat128*)&_r0); (E1) = *((bfloat128*)&_r1); \
    (E2) = *((bfloat128*)&_r2); (E3) = *((bfloat128*)&_r3); \
} while (0)

#define HY4_EXP2_BF16_X2(S0, RM0, E0, S1, RM1, E1) do { \
    const bfloat128 _ts0 = v_bf16_max_b(((S0) - (RM0)) * sc128_b, min_ts_b); \
    const bfloat128 _ts1 = v_bf16_max_b(((S1) - (RM1)) * sc128_b, min_ts_b); \
    const short128 _q0 = v_convert_bf16_to_i16_b(_ts0, SW_RD); \
    const short128 _q1 = v_convert_bf16_to_i16_b(_ts1, SW_RD); \
    const short128 _i0 = ((_q0 >> (short)3) & (short128)15) | (short128)0x80; \
    const short128 _i1 = ((_q1 >> (short)3) & (short128)15) | (short128)0x80; \
    const bfloat128 _c0 = v_bf16_shuffle_b(corr_tab, *((uchar256*)&_i0), 0, (bfloat128)0); \
    const bfloat128 _c1 = v_bf16_shuffle_b(corr_tab, *((uchar256*)&_i1), 0, (bfloat128)0); \
    const short128 _r0 = (_q0 + (short128)0x3f80) - *((short128*)&_c0); \
    const short128 _r1 = (_q1 + (short128)0x3f80) - *((short128*)&_c1); \
    (E0) = *((bfloat128*)&_r0); (E1) = *((bfloat128*)&_r1); \
} while (0)

#define HY4_EXP2_BF16_X1(S0, RM, E0) do { \
    const bfloat128 _ts0 = v_bf16_max_b(((S0) - (RM)) * sc128_b, min_ts_b); \
    const short128 _q0 = v_convert_bf16_to_i16_b(_ts0, SW_RD); \
    const short128 _i0 = ((_q0 >> (short)3) & (short128)15) | (short128)0x80; \
    const bfloat128 _c0 = v_bf16_shuffle_b(corr_tab, *((uchar256*)&_i0), 0, (bfloat128)0); \
    const short128 _r0 = (_q0 + (short128)0x3f80) - *((short128*)&_c0); \
    (E0) = *((bfloat128*)&_r0); \
} while (0)

// 2-way interleaved 64-lane F32 reductions + exp2 + recip (hides 4-cycle VPU latency!)
#define HY4_RMAX2(A, B) do { \
    (A) = v_f32_max_b((A), v_f32_mov_dual_group_all_b((A), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (B) = v_f32_max_b((B), v_f32_mov_dual_group_all_b((B), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (A) = v_f32_max_b((A), v_f32_mov_dual_group_all_b((A), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (B) = v_f32_max_b((B), v_f32_mov_dual_group_all_b((B), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (A) = v_f32_max_b((A), v_f32_mov_group_b((A), 0xffffffff, 63, 0)); \
    (B) = v_f32_max_b((B), v_f32_mov_group_b((B), 0xffffffff, 63, 0)); \
    (A) = v_f32_max_b((A), v_f32_shuffle_b((A), c4, 0, (A))); \
    (B) = v_f32_max_b((B), v_f32_shuffle_b((B), c4, 0, (B))); \
    (A) = v_f32_max_b((A), v_f32_shuffle_b((A), c2, 0, (A))); \
    (B) = v_f32_max_b((B), v_f32_shuffle_b((B), c2, 0, (B))); \
    (A) = v_f32_max_b((A), v_f32_shuffle_b((A), c1, 0, (A))); \
    (B) = v_f32_max_b((B), v_f32_shuffle_b((B), c1, 0, (B))); \
} while (0)

#define HY4_RSUM2(A, B) do { \
    (A) += v_f32_mov_dual_group_all_b((A), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
    (B) += v_f32_mov_dual_group_all_b((B), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
    (A) += v_f32_mov_dual_group_all_b((A), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
    (B) += v_f32_mov_dual_group_all_b((B), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
    (A) += v_f32_mov_group_b((A), 0xffffffff, 63, 0); \
    (B) += v_f32_mov_group_b((B), 0xffffffff, 63, 0); \
    (A) += v_f32_shuffle_b((A), c4, 0, (A)); \
    (B) += v_f32_shuffle_b((B), c4, 0, (B)); \
    (A) += v_f32_shuffle_b((A), c2, 0, (A)); \
    (B) += v_f32_shuffle_b((B), c2, 0, (B)); \
    (A) += v_f32_shuffle_b((A), c1, 0, (A)); \
    (B) += v_f32_shuffle_b((B), c1, 0, (B)); \
} while (0)

#define HY4_SINK_INV2(SUM_A, SINK_A, RMAX_A, IV_A, SUM_B, SINK_B, RMAX_B, IV_B) do { \
    const float64 _ta = v_f32_min_b(v_f32_max_b(((float64)(SINK_A) - (RMAX_A)) * (float64)sc_log2e, (float64)(-126.0f)), (float64)0.0f); \
    const float64 _tb = v_f32_min_b(v_f32_max_b(((float64)(SINK_B) - (RMAX_B)) * (float64)sc_log2e, (float64)(-126.0f)), (float64)0.0f); \
    const int64 _na = v_convert_f32_to_i32_b(_ta, SW_RHNE), _nb = v_convert_f32_to_i32_b(_tb, SW_RHNE); \
    const float64 _fa = _ta - v_convert_i32_to_f32_b(_na, 0), _fb = _tb - v_convert_i32_to_f32_b(_nb, 0); \
    float64 _pa = (float64)0.0096181291f, _pb = (float64)0.0096181291f; \
    _pa = v_f32_mac_b(_pa, _fa, (float64)0.0555041087f); _pb = v_f32_mac_b(_pb, _fb, (float64)0.0555041087f); \
    _pa = v_f32_mac_b(_pa, _fa, (float64)0.2402265070f); _pb = v_f32_mac_b(_pb, _fb, (float64)0.2402265070f); \
    _pa = v_f32_mac_b(_pa, _fa, (float64)0.6931471806f); _pb = v_f32_mac_b(_pb, _fb, (float64)0.6931471806f); \
    _pa = v_f32_mac_b(_pa, _fa, (float64)1.0f);          _pb = v_f32_mac_b(_pb, _fb, (float64)1.0f); \
    const float64 _da = (SUM_A) + _pa * as_float64((_na + 127) << 23); \
    const float64 _db = (SUM_B) + _pb * as_float64((_nb + 127) << 23); \
    float64 _ia = as_float64((int64)0x7ef311c3 - as_int64(_da)); \
    float64 _ib = as_float64((int64)0x7ef311c3 - as_int64(_db)); \
    _ia = _ia * (2.0f - _da * _ia); _ib = _ib * (2.0f - _db * _ib); \
    _ia = _ia * (2.0f - _da * _ia); _ib = _ib * (2.0f - _db * _ib); \
    (IV_A) = v_convert_f32_to_bf16_all_b((float64_pair_t){_ia, _ia}); \
    (IV_B) = v_convert_f32_to_bf16_all_b((float64_pair_t){_ib, _ib}); \
} while (0)

void main(tensor scores_bf, tensor sinks, tensor pos, tensor probs,
          float scale, int mode, int win_base, int s_valid, int swap_th, int t_off)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    const int S = get_dim_size(scores_bf, 0);
    const int H = swap_th ? get_dim_size(scores_bf, 1) : get_dim_size(scores_bf, 2);
    const int NV = S >> 7;
    const int NV_Q = NV & ~3;

    const float inv_scale = ink_srecip(scale);
    const bfloat128 corr_tab = hy4_exp2_corr_lut_();
    const uint64 ulanes      = read_lane_id_4b_b();
    const ushort128 l128u    = read_lane_id_2b_b();
    const short128  l128     = *((short128*)&l128u);
    const uint64 l8          = ulanes & 7u;
    const uint64 c4u         = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u         = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u         = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4        = *((uchar256*)&c4u);
    const uchar256 c2        = *((uchar256*)&c2u);
    const uchar256 c1        = *((uchar256*)&c1u);

    const float sc_log2e     = scale * 1.4426950408889634f;
    const bfloat128 sc128_b  = (bfloat128)(bf16)(sc_log2e * 128.0f);
    const bfloat128 ninf_b   = (bfloat128)(bf16)(-1.0e30f);
    const bfloat128 min_ts_b = (bfloat128)(bf16)(-3840.0f);
    const bfloat128 one_b    = (bfloat128)(bf16)1.0f;

    int t = start[0] / H;
    int h = start[0] - t * H;
    int prev_t = -1;
    int p = 0, k_lo = 0, k_hi = -1, n_prior4 = 0, local_base4 = 2044, own_end = 2044, fast_unmasked = 0;
    int t_g_loc0 = 0, t_k_prior = 508;
    if (mode == 4) {
        const int p_first = s_i32_ld_g((__global__ int*)gen_addr((int5){t_off,      0, 0, 0, 0}, pos));
        const int p_last  = s_i32_ld_g((__global__ int*)gen_addr((int5){t_off + 15, 0, 0, 0, 0}, pos));
        t_g_loc0 = p_first >> 2;
        int n_loc = ((p_last >> 2) + 1) - t_g_loc0;
        if (n_loc < 1) n_loc = 1;
        if (n_loc > 5) n_loc = 5;
        t_k_prior = 512 - n_loc;
    }

    int wi = start[0];
    #pragma loop_unroll(1)
    for (; wi < end[0]; ) {
        if (t != prev_t) {
            prev_t = t;
            p = s_i32_ld_g((__global__ int*)gen_addr((int5){t + t_off, 0, 0, 0, 0}, pos));
            if (mode == 0) {
                k_lo = 0;
                k_hi = (p < s_valid - 1) ? p : (s_valid - 1);
            } else if (mode == 1) {
                k_lo = (p - 511) - win_base;
                if (k_lo < 0) k_lo = 0;
                k_hi = p - win_base;
                if (k_hi > s_valid - 1) k_hi = s_valid - 1;
                if (NV == 5) {
                    const short lo_s = (short)k_lo, hi_s = (short)k_hi;
                    for (int m = 0; m < 5; ++m) {
                        const short128 km = l128 + (short)(m << 7);
                        hy4_pfsm_swm[m] = v_i16_sel_less_i16_b(km, lo_s, (short128)0, v_i16_sel_grt_i16_b(km, hi_s, (short128)0, (short128)1));
                    }
                }
            } else if (mode == 4) {
                local_base4 = t_k_prior << 2;
                n_prior4 = (t_g_loc0 < t_k_prior ? t_g_loc0 : t_k_prior) << 2;
                own_end = local_base4 + (p - (t_g_loc0 << 2));
                if (own_end > 2047) own_end = 2047;
                fast_unmasked = (n_prior4 == local_base4);
            } else {
                const int own_g = p >> 2;
                local_base4 = 2044;
                n_prior4 = (own_g < 511 ? own_g : 511) << 2;
                own_end = 2044 + (p & 3);
                fast_unmasked = (n_prior4 == 2044);
            }
        }

        // FAST PATH 1: 2-HEAD INTERLEAVED SWA NV==5 (S=640), VLM-STAGED -> ZERO COMPILER VRF SPILLS!
        if (mode == 1 && NV == 5 && !swap_th && h + 1 < H && wi + 1 < end[0]) {
            const float snkA = s_f32_ld_g((__global__ float*)gen_addr((int5){h,     0, 0, 0, 0}, sinks)) * inv_scale;
            const float snkB = s_f32_ld_g((__global__ float*)gen_addr((int5){h + 1, 0, 0, 0, 0}, sinks)) * inv_scale;
            int5 cA = {0, t, h,     0, 0};
            int5 cB = {0, t, h + 1, 0, 0};
            bfloat128 mA = (bfloat128)(bf16)snkA, mB = (bfloat128)(bf16)snkB;
            #pragma loop_unroll(1)
            for (int v = 0; v < 5; ++v) {
                const short128 wm = hy4_pfsm_swm[v];
                const bfloat128 sa = v_bf16_sel_eq_i16_b(wm, (short)0, ninf_b, v_bf16_ld_tnsr_b(cA, scores_bf, SW_L0CS)); cA[0] += 128;
                const bfloat128 sb = v_bf16_sel_eq_i16_b(wm, (short)0, ninf_b, v_bf16_ld_tnsr_b(cB, scores_bf, SW_L0CS)); cB[0] += 128;
                hy4_pfsm_b0[v] = sa; hy4_pfsm_b1[v] = sb;
                mA = v_bf16_max_b(mA, sa); mB = v_bf16_max_b(mB, sb);
            }

            const float64_pair_t mfA = v_convert_bf16_to_f32_all_b(mA);
            const float64_pair_t mfB = v_convert_bf16_to_f32_all_b(mB);
            float64 rmA_f = v_f32_max_b(mfA.v1, mfA.v2);
            float64 rmB_f = v_f32_max_b(mfB.v1, mfB.v2);
            HY4_RMAX2(rmA_f, rmB_f);
            const bfloat128 rmA = v_convert_f32_to_bf16_all_b((float64_pair_t){rmA_f, rmA_f});
            const bfloat128 rmB = v_convert_f32_to_bf16_all_b((float64_pair_t){rmB_f, rmB_f});

            // Tight-VRF sequential-head exp2 + immediate MAC -> eliminates compiler VRF spills!
            float128 sA = {0}, sB = {0};
            {
                bfloat128 e0, e1, e2, e3;
                HY4_EXP2_BF16_X4(hy4_pfsm_b0[0], hy4_pfsm_b0[1], hy4_pfsm_b0[2], hy4_pfsm_b0[3], rmA, e0, e1, e2, e3);
                hy4_pfsm_b0[0] = e0; hy4_pfsm_b0[1] = e1; hy4_pfsm_b0[2] = e2; hy4_pfsm_b0[3] = e3;
                sA = v_bf16_mac_acc32_b(e0, one_b, sA, 0);
                sA = v_bf16_mac_acc32_b(e1, one_b, sA, 0);
                sA = v_bf16_mac_acc32_b(e2, one_b, sA, 0);
                sA = v_bf16_mac_acc32_b(e3, one_b, sA, 0);
            }
            {
                bfloat128 e0, e1, e2, e3;
                HY4_EXP2_BF16_X4(hy4_pfsm_b1[0], hy4_pfsm_b1[1], hy4_pfsm_b1[2], hy4_pfsm_b1[3], rmB, e0, e1, e2, e3);
                hy4_pfsm_b1[0] = e0; hy4_pfsm_b1[1] = e1; hy4_pfsm_b1[2] = e2; hy4_pfsm_b1[3] = e3;
                sB = v_bf16_mac_acc32_b(e0, one_b, sB, 0);
                sB = v_bf16_mac_acc32_b(e1, one_b, sB, 0);
                sB = v_bf16_mac_acc32_b(e2, one_b, sB, 0);
                sB = v_bf16_mac_acc32_b(e3, one_b, sB, 0);
            }
            {
                bfloat128 ea4, eb4;
                HY4_EXP2_BF16_X2(hy4_pfsm_b0[4], rmA, ea4, hy4_pfsm_b1[4], rmB, eb4);
                hy4_pfsm_b0[4] = ea4; hy4_pfsm_b1[4] = eb4;
                sA = v_bf16_mac_acc32_b(ea4, one_b, sA, 0);
                sB = v_bf16_mac_acc32_b(eb4, one_b, sB, 0);
            }

            float64 sumA = sA.v1 + sA.v2;
            float64 sumB = sB.v1 + sB.v2;
            HY4_RSUM2(sumA, sumB);
            bfloat128 ivA, ivB;
            HY4_SINK_INV2(sumA, snkA, rmA_f, ivA, sumB, snkB, rmB_f, ivB);

            cA[0] = 0; cB[0] = 0;
            #pragma loop_unroll(1)
            for (int v = 0; v < 5; ++v) {
                v_bf16_st_tnsr(cA, probs, hy4_pfsm_b0[v] * ivA); cA[0] += 128;
                v_bf16_st_tnsr(cB, probs, hy4_pfsm_b1[v] * ivB); cB[0] += 128;
            }

            h += 2; wi += 2;
            if (h == H) { h = 0; ++t; }
            continue;
        }

        // FAST PATH 2: 2-HEAD INTERLEAVED SPARSE NV==16 (S=2048, fast_unmasked for mode 3 & mode 4!)
        if ((mode == 3 || mode == 4) && fast_unmasked && NV == 16 && h + 1 < H && wi + 1 < end[0]) {
            const int d1A = swap_th ? h       : t;
            const int d2A = swap_th ? t       : h;
            const int d1B = swap_th ? (h + 1) : t;
            const int d2B = swap_th ? t       : (h + 1);
            const float snkA = s_f32_ld_g((__global__ float*)gen_addr((int5){h,     0, 0, 0, 0}, sinks)) * inv_scale;
            const float snkB = s_f32_ld_g((__global__ float*)gen_addr((int5){h + 1, 0, 0, 0, 0}, sinks)) * inv_scale;

            bfloat128 mA0 = (bfloat128)(bf16)snkA, mA1 = mA0, mB0 = (bfloat128)(bf16)snkB, mB1 = mB0;
            int5 cA = {0, d1A, d2A, 0, 0};
            int5 cB = {0, d1B, d2B, 0, 0};
            #pragma loop_unroll(1)
            for (int v = 0; v < 14; v += 2) {
                const bfloat128 a0 = v_bf16_ld_tnsr_b(cA, scores_bf, SW_L0CS); cA[0] += 128;
                const bfloat128 a1 = v_bf16_ld_tnsr_b(cA, scores_bf, SW_L0CS); cA[0] += 128;
                const bfloat128 b0 = v_bf16_ld_tnsr_b(cB, scores_bf, SW_L0CS); cB[0] += 128;
                const bfloat128 b1 = v_bf16_ld_tnsr_b(cB, scores_bf, SW_L0CS); cB[0] += 128;
                hy4_pfsm_b0[v + 0] = a0; hy4_pfsm_b0[v + 1] = a1;
                hy4_pfsm_b1[v + 0] = b0; hy4_pfsm_b1[v + 1] = b1;
                mA0 = v_bf16_max_b(mA0, a0); mA1 = v_bf16_max_b(mA1, a1);
                mB0 = v_bf16_max_b(mB0, b0); mB1 = v_bf16_max_b(mB1, b1);
            }
            const short rem_v = (short)(own_end - 1920 + 1);
            const bfloat128 a14 = v_bf16_ld_tnsr_b(cA, scores_bf, SW_L0CS); cA[0] += 128;
            const bfloat128 a15 = v_bf16_sel_less_i16_b(l128, rem_v, v_bf16_ld_tnsr_b(cA, scores_bf, SW_L0CS), ninf_b);
            const bfloat128 b14 = v_bf16_ld_tnsr_b(cB, scores_bf, SW_L0CS); cB[0] += 128;
            const bfloat128 b15 = v_bf16_sel_less_i16_b(l128, rem_v, v_bf16_ld_tnsr_b(cB, scores_bf, SW_L0CS), ninf_b);
            hy4_pfsm_b0[14] = a14; hy4_pfsm_b0[15] = a15;
            hy4_pfsm_b1[14] = b14; hy4_pfsm_b1[15] = b15;
            mA0 = v_bf16_max_b(v_bf16_max_b(mA0, a14), v_bf16_max_b(mA1, a15));
            mB0 = v_bf16_max_b(v_bf16_max_b(mB0, b14), v_bf16_max_b(mB1, b15));

            const float64_pair_t mfA = v_convert_bf16_to_f32_all_b(mA0);
            const float64_pair_t mfB = v_convert_bf16_to_f32_all_b(mB0);
            float64 rmA_f = v_f32_max_b(mfA.v1, mfA.v2);
            float64 rmB_f = v_f32_max_b(mfB.v1, mfB.v2);
            HY4_RMAX2(rmA_f, rmB_f);
            const bfloat128 rmA = v_convert_f32_to_bf16_all_b((float64_pair_t){rmA_f, rmA_f});
            const bfloat128 rmB = v_convert_f32_to_bf16_all_b((float64_pair_t){rmB_f, rmB_f});

            float128 sA = {0}, sB = {0};
            #pragma loop_unroll(1)
            for (int v = 0; v < 16; v += 4) {
                {
                    bfloat128 e0, e1, e2, e3;
                    HY4_EXP2_BF16_X4(hy4_pfsm_b0[v + 0], hy4_pfsm_b0[v + 1], hy4_pfsm_b0[v + 2], hy4_pfsm_b0[v + 3], rmA, e0, e1, e2, e3);
                    hy4_pfsm_b0[v + 0] = e0; hy4_pfsm_b0[v + 1] = e1; hy4_pfsm_b0[v + 2] = e2; hy4_pfsm_b0[v + 3] = e3;
                    sA = v_bf16_mac_acc32_b(e0, one_b, sA, 0);
                    sA = v_bf16_mac_acc32_b(e1, one_b, sA, 0);
                    sA = v_bf16_mac_acc32_b(e2, one_b, sA, 0);
                    sA = v_bf16_mac_acc32_b(e3, one_b, sA, 0);
                }
                {
                    bfloat128 e0, e1, e2, e3;
                    HY4_EXP2_BF16_X4(hy4_pfsm_b1[v + 0], hy4_pfsm_b1[v + 1], hy4_pfsm_b1[v + 2], hy4_pfsm_b1[v + 3], rmB, e0, e1, e2, e3);
                    hy4_pfsm_b1[v + 0] = e0; hy4_pfsm_b1[v + 1] = e1; hy4_pfsm_b1[v + 2] = e2; hy4_pfsm_b1[v + 3] = e3;
                    sB = v_bf16_mac_acc32_b(e0, one_b, sB, 0);
                    sB = v_bf16_mac_acc32_b(e1, one_b, sB, 0);
                    sB = v_bf16_mac_acc32_b(e2, one_b, sB, 0);
                    sB = v_bf16_mac_acc32_b(e3, one_b, sB, 0);
                }
            }

            float64 sumA = sA.v1 + sA.v2;
            float64 sumB = sB.v1 + sB.v2;
            HY4_RSUM2(sumA, sumB);
            bfloat128 ivA, ivB;
            HY4_SINK_INV2(sumA, snkA, rmA_f, ivA, sumB, snkB, rmB_f, ivB);

            cA[0] = 0; cB[0] = 0;
            #pragma loop_unroll(1)
            for (int v = 0; v < 16; v += 4) {
                v_bf16_st_tnsr(cA, probs, hy4_pfsm_b0[v + 0] * ivA); cA[0] += 128;
                v_bf16_st_tnsr(cA, probs, hy4_pfsm_b0[v + 1] * ivA); cA[0] += 128;
                v_bf16_st_tnsr(cA, probs, hy4_pfsm_b0[v + 2] * ivA); cA[0] += 128;
                v_bf16_st_tnsr(cA, probs, hy4_pfsm_b0[v + 3] * ivA); cA[0] += 128;
                v_bf16_st_tnsr(cB, probs, hy4_pfsm_b1[v + 0] * ivB); cB[0] += 128;
                v_bf16_st_tnsr(cB, probs, hy4_pfsm_b1[v + 1] * ivB); cB[0] += 128;
                v_bf16_st_tnsr(cB, probs, hy4_pfsm_b1[v + 2] * ivB); cB[0] += 128;
                v_bf16_st_tnsr(cB, probs, hy4_pfsm_b1[v + 3] * ivB); cB[0] += 128;
            }

            h += 2; wi += 2;
            if (h == H) { h = 0; ++t; }
            continue;
        }

        // GENERAL SINGLE-HEAD FALLBACK (odd head boundary, Dense S<=2048, early Sparse)
        const int d1 = swap_th ? h : t;
        const int d2 = swap_th ? t : h;
        const float sink_unsc = s_f32_ld_g((__global__ float*)gen_addr((int5){h, 0, 0, 0, 0}, sinks)) * inv_scale;

        bfloat128 m0 = (bfloat128)(bf16)sink_unsc, m1 = m0;
        int5 cc = {0, d1, d2, 0, 0};
        #pragma loop_unroll(1)
        for (int v = 0; v < NV; ++v) {
            const int k0 = v << 7;
            bfloat128 sb = v_bf16_ld_tnsr_b(cc, scores_bf, SW_L0CS); cc[0] += 128;
            if (mode <= 1) {
                if (k0 + 127 < k_lo || k0 > k_hi) {
                    sb = ninf_b;
                } else if (k0 < k_lo || k0 + 127 > k_hi) {
                    const short128 k128 = l128 + (short)k0;
                    sb = v_bf16_sel_less_i16_b(k128, (short)k_lo, ninf_b, sb);
                    sb = v_bf16_sel_grt_i16_b(k128, (short)k_hi, ninf_b, sb);
                }
            } else {
                if (!fast_unmasked || k0 >= 1920) {
                    const short128 k128 = l128 + (short)k0;
                    const bfloat128 keep_hi = v_bf16_sel_less_i16_b(k128, (short)local_base4, ninf_b, sb);
                    sb = v_bf16_sel_less_i16_b(k128, (short)n_prior4, sb, keep_hi);
                    sb = v_bf16_sel_grt_i16_b(k128, (short)own_end, ninf_b, sb);
                }
            }
            hy4_pfsm_b0[v] = sb;
            if (v & 1) m1 = v_bf16_max_b(m1, sb);
            else       m0 = v_bf16_max_b(m0, sb);
        }

        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(m0, m1));
        const float64 rmax_f = hy4_r_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
        const bfloat128 rm = v_convert_f32_to_bf16_all_b((float64_pair_t){rmax_f, rmax_f});

        float128 vs0 = {0}, vs1 = {0}, vs2 = {0}, vs3 = {0};
        #pragma loop_unroll(1)
        for (int v = 0; v < NV_Q; v += 4) {
            bfloat128 e0, e1, e2, e3;
            HY4_EXP2_BF16_X4(hy4_pfsm_b0[v + 0], hy4_pfsm_b0[v + 1], hy4_pfsm_b0[v + 2], hy4_pfsm_b0[v + 3], rm, e0, e1, e2, e3);
            vs0 = v_bf16_mac_acc32_b(e0, one_b, vs0, 0); vs1 = v_bf16_mac_acc32_b(e1, one_b, vs1, 0);
            vs2 = v_bf16_mac_acc32_b(e2, one_b, vs2, 0); vs3 = v_bf16_mac_acc32_b(e3, one_b, vs3, 0);
            hy4_pfsm_b0[v + 0] = e0; hy4_pfsm_b0[v + 1] = e1; hy4_pfsm_b0[v + 2] = e2; hy4_pfsm_b0[v + 3] = e3;
        }
        for (int v = NV_Q; v < NV; ++v) {
            bfloat128 e0;
            HY4_EXP2_BF16_X1(hy4_pfsm_b0[v], rm, e0);
            vs0 = v_bf16_mac_acc32_b(e0, one_b, vs0, 0);
            hy4_pfsm_b0[v] = e0;
        }

        const float64 sum_f = hy4_r_sum64(((vs0.v1 + vs0.v2) + (vs1.v1 + vs1.v2)) + ((vs2.v1 + vs2.v2) + (vs3.v1 + vs3.v2)), c4, c2, c1);
        const float64 sink_exp = hy4_exp2_le0_64(((float64)sink_unsc - rmax_f) * (float64)sc_log2e);
        const float64 denom = sum_f + sink_exp;
        float64 inv_d = as_float64((int64)0x7ef311c3 - as_int64(denom));
        inv_d = inv_d * (2.0f - denom * inv_d);
        inv_d = inv_d * (2.0f - denom * inv_d);
        const bfloat128 iv = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_d, inv_d});

        cc[0] = 0;
        #pragma loop_unroll(1)
        for (int v = 0; v < NV; ++v) {
            v_bf16_st_tnsr(cc, probs, hy4_pfsm_b0[v] * iv);
            cc[0] += 128;
        }

        ++wi;
        if (++h == H) { h = 0; ++t; }
    }
}
