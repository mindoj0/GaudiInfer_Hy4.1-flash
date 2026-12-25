// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Dedicated ZERO-SPILL 4-Head Interleaved Multi-Tile Batched Sparse QT=16 (S=2048, H=32) Prefill Softmax!
//   - Processes 4 heads (h..h+3) simultaneously -> 4-way RMAX4 / RSUM4 / SINK_INV4 hides 4-cycle VPU latency!
//   - Supports batching multiple consecutive QT=16 tiles (e.g. quad=4 tiles -> 1 single launch of 512 WIs!).
//   - 100% in-place safe (probs may alias scores_bf in SRAM -> halves SRAM footprint!).
// Tensors (dim 0 fastest):
//   scores_bf bf16 [2048, 16, 32 * n_tiles_batch]
//   sinks     f32  [32]
//   pos       i32  [T]
//   probs     bf16 [2048, 16, 32 * n_tiles_batch]
// Scalar params: scale (0.0625f), t_off (int: token offset of tile_local==0 in pos).
// Index space: [n_tiles_batch * 16 * 8] (8 groups of 4 heads per token; H=32 always!).
#include "hy4_math_gaudi2.h"

__local__ bfloat128 hy4_spsm_b0[16];  // 4 KiB VLM (head +0)
__local__ bfloat128 hy4_spsm_b1[16];  // 4 KiB VLM (head +1)
__local__ bfloat128 hy4_spsm_b2[16];  // 4 KiB VLM (head +2)
__local__ bfloat128 hy4_spsm_b3[16];  // 4 KiB VLM (head +3)

static inline bfloat128 hy4_sp_exp2_lut_(void) {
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

#define HY4_SP_EXP2_X4(S0, S1, S2, S3, RM, E0, E1, E2, E3) do { \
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

#define HY4_SP_RMAX4(A, B, C, D) do { \
    (A) = v_f32_max_b((A), v_f32_mov_dual_group_all_b((A), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (B) = v_f32_max_b((B), v_f32_mov_dual_group_all_b((B), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (C) = v_f32_max_b((C), v_f32_mov_dual_group_all_b((C), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (D) = v_f32_max_b((D), v_f32_mov_dual_group_all_b((D), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (A) = v_f32_max_b((A), v_f32_mov_dual_group_all_b((A), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (B) = v_f32_max_b((B), v_f32_mov_dual_group_all_b((B), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (C) = v_f32_max_b((C), v_f32_mov_dual_group_all_b((C), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (D) = v_f32_max_b((D), v_f32_mov_dual_group_all_b((D), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (A) = v_f32_max_b((A), v_f32_mov_group_b((A), 0xffffffff, 63, 0)); \
    (B) = v_f32_max_b((B), v_f32_mov_group_b((B), 0xffffffff, 63, 0)); \
    (C) = v_f32_max_b((C), v_f32_mov_group_b((C), 0xffffffff, 63, 0)); \
    (D) = v_f32_max_b((D), v_f32_mov_group_b((D), 0xffffffff, 63, 0)); \
    (A) = v_f32_max_b((A), v_f32_shuffle_b((A), c4, 0, (A))); \
    (B) = v_f32_max_b((B), v_f32_shuffle_b((B), c4, 0, (B))); \
    (C) = v_f32_max_b((C), v_f32_shuffle_b((C), c4, 0, (C))); \
    (D) = v_f32_max_b((D), v_f32_shuffle_b((D), c4, 0, (D))); \
    (A) = v_f32_max_b((A), v_f32_shuffle_b((A), c2, 0, (A))); \
    (B) = v_f32_max_b((B), v_f32_shuffle_b((B), c2, 0, (B))); \
    (C) = v_f32_max_b((C), v_f32_shuffle_b((C), c2, 0, (C))); \
    (D) = v_f32_max_b((D), v_f32_shuffle_b((D), c2, 0, (D))); \
    (A) = v_f32_max_b((A), v_f32_shuffle_b((A), c1, 0, (A))); \
    (B) = v_f32_max_b((B), v_f32_shuffle_b((B), c1, 0, (B))); \
    (C) = v_f32_max_b((C), v_f32_shuffle_b((C), c1, 0, (C))); \
    (D) = v_f32_max_b((D), v_f32_shuffle_b((D), c1, 0, (D))); \
} while (0)

#define HY4_SP_RSUM4(A, B, C, D) do { \
    (A) += v_f32_mov_dual_group_all_b((A), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
    (B) += v_f32_mov_dual_group_all_b((B), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
    (C) += v_f32_mov_dual_group_all_b((C), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
    (D) += v_f32_mov_dual_group_all_b((D), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
    (A) += v_f32_mov_dual_group_all_b((A), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
    (B) += v_f32_mov_dual_group_all_b((B), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
    (C) += v_f32_mov_dual_group_all_b((C), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
    (D) += v_f32_mov_dual_group_all_b((D), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
    (A) += v_f32_mov_group_b((A), 0xffffffff, 63, 0); \
    (B) += v_f32_mov_group_b((B), 0xffffffff, 63, 0); \
    (C) += v_f32_mov_group_b((C), 0xffffffff, 63, 0); \
    (D) += v_f32_mov_group_b((D), 0xffffffff, 63, 0); \
    (A) += v_f32_shuffle_b((A), c4, 0, (A)); \
    (B) += v_f32_shuffle_b((B), c4, 0, (B)); \
    (C) += v_f32_shuffle_b((C), c4, 0, (C)); \
    (D) += v_f32_shuffle_b((D), c4, 0, (D)); \
    (A) += v_f32_shuffle_b((A), c2, 0, (A)); \
    (B) += v_f32_shuffle_b((B), c2, 0, (B)); \
    (C) += v_f32_shuffle_b((C), c2, 0, (C)); \
    (D) += v_f32_shuffle_b((D), c2, 0, (D)); \
    (A) += v_f32_shuffle_b((A), c1, 0, (A)); \
    (B) += v_f32_shuffle_b((B), c1, 0, (B)); \
    (C) += v_f32_shuffle_b((C), c1, 0, (C)); \
    (D) += v_f32_shuffle_b((D), c1, 0, (D)); \
} while (0)

#define HY4_SP_SINK_INV4(S0, K0, R0, IV0, S1, K1, R1, IV1, S2, K2, R2, IV2, S3, K3, R3, IV3) do { \
    const float64 _t0 = v_f32_min_b(v_f32_max_b(((float64)(K0) - (R0)) * (float64)sc_log2e, (float64)(-126.0f)), (float64)0.0f); \
    const float64 _t1 = v_f32_min_b(v_f32_max_b(((float64)(K1) - (R1)) * (float64)sc_log2e, (float64)(-126.0f)), (float64)0.0f); \
    const float64 _t2 = v_f32_min_b(v_f32_max_b(((float64)(K2) - (R2)) * (float64)sc_log2e, (float64)(-126.0f)), (float64)0.0f); \
    const float64 _t3 = v_f32_min_b(v_f32_max_b(((float64)(K3) - (R3)) * (float64)sc_log2e, (float64)(-126.0f)), (float64)0.0f); \
    const int64 _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE), _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE); \
    const int64 _n2 = v_convert_f32_to_i32_b(_t2, SW_RHNE), _n3 = v_convert_f32_to_i32_b(_t3, SW_RHNE); \
    const float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, 0), _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0); \
    const float64 _f2 = _t2 - v_convert_i32_to_f32_b(_n2, 0), _f3 = _t3 - v_convert_i32_to_f32_b(_n3, 0); \
    float64 _p0 = (float64)0.0096181291f, _p1 = (float64)0.0096181291f; \
    float64 _p2 = (float64)0.0096181291f, _p3 = (float64)0.0096181291f; \
    _p0 = v_f32_mac_b(_p0, _f0, (float64)0.0555041087f); _p1 = v_f32_mac_b(_p1, _f1, (float64)0.0555041087f); \
    _p2 = v_f32_mac_b(_p2, _f2, (float64)0.0555041087f); _p3 = v_f32_mac_b(_p3, _f3, (float64)0.0555041087f); \
    _p0 = v_f32_mac_b(_p0, _f0, (float64)0.2402265070f); _p1 = v_f32_mac_b(_p1, _f1, (float64)0.2402265070f); \
    _p2 = v_f32_mac_b(_p2, _f2, (float64)0.2402265070f); _p3 = v_f32_mac_b(_p3, _f3, (float64)0.2402265070f); \
    _p0 = v_f32_mac_b(_p0, _f0, (float64)0.6931471806f); _p1 = v_f32_mac_b(_p1, _f1, (float64)0.6931471806f); \
    _p2 = v_f32_mac_b(_p2, _f2, (float64)0.6931471806f); _p3 = v_f32_mac_b(_p3, _f3, (float64)0.6931471806f); \
    _p0 = v_f32_mac_b(_p0, _f0, (float64)1.0f);          _p1 = v_f32_mac_b(_p1, _f1, (float64)1.0f); \
    _p2 = v_f32_mac_b(_p2, _f2, (float64)1.0f);          _p3 = v_f32_mac_b(_p3, _f3, (float64)1.0f); \
    const float64 _d0 = (S0) + _p0 * as_float64((_n0 + 127) << 23); \
    const float64 _d1 = (S1) + _p1 * as_float64((_n1 + 127) << 23); \
    const float64 _d2 = (S2) + _p2 * as_float64((_n2 + 127) << 23); \
    const float64 _d3 = (S3) + _p3 * as_float64((_n3 + 127) << 23); \
    float64 _i0 = as_float64((int64)0x7ef311c3 - as_int64(_d0)); \
    float64 _i1 = as_float64((int64)0x7ef311c3 - as_int64(_d1)); \
    float64 _i2 = as_float64((int64)0x7ef311c3 - as_int64(_d2)); \
    float64 _i3 = as_float64((int64)0x7ef311c3 - as_int64(_d3)); \
    _i0 = _i0 * (2.0f - _d0 * _i0); _i1 = _i1 * (2.0f - _d1 * _i1); \
    _i2 = _i2 * (2.0f - _d2 * _i2); _i3 = _i3 * (2.0f - _d3 * _i3); \
    _i0 = _i0 * (2.0f - _d0 * _i0); _i1 = _i1 * (2.0f - _d1 * _i1); \
    _i2 = _i2 * (2.0f - _d2 * _i2); _i3 = _i3 * (2.0f - _d3 * _i3); \
    (IV0) = v_convert_f32_to_bf16_all_b((float64_pair_t){_i0, _i0}); \
    (IV1) = v_convert_f32_to_bf16_all_b((float64_pair_t){_i1, _i1}); \
    (IV2) = v_convert_f32_to_bf16_all_b((float64_pair_t){_i2, _i2}); \
    (IV3) = v_convert_f32_to_bf16_all_b((float64_pair_t){_i3, _i3}); \
} while (0)

void main(tensor scores_bf, tensor sinks, tensor pos, tensor probs,
          float scale, int t_off)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    const float inv_scale    = ink_srecip(scale);
    const bfloat128 corr_tab = hy4_sp_exp2_lut_();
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

    int prev_tile = -1, prev_tok = -1;
    int t_g_loc0 = 0, local_base4 = 2028, n_prior4 = 2028, fast_unmasked = 1, own_end = 2047;

    #pragma loop_unroll(1)
    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int h      = (wi & 7) << 2;
        const int tok    = wi >> 3;
        const int lt     = tok & 15;
        const int tile_l = tok >> 4;
        const int d2     = (tile_l << 5) + h;

        if (tile_l != prev_tile) {
            prev_tile = tile_l;
            const int tb = t_off + (tile_l << 4);
            const int p_first = s_i32_ld_g((__global__ int*)gen_addr((int5){tb,      0, 0, 0, 0}, pos));
            const int p_last  = s_i32_ld_g((__global__ int*)gen_addr((int5){tb + 15, 0, 0, 0, 0}, pos));
            t_g_loc0 = p_first >> 2;
            int n_loc = ((p_last >> 2) + 1) - t_g_loc0;
            if (n_loc < 1) n_loc = 1;
            if (n_loc > 5) n_loc = 5;
            const int t_k_prior = 512 - n_loc;
            local_base4 = t_k_prior << 2;
            n_prior4 = (t_g_loc0 < t_k_prior ? t_g_loc0 : t_k_prior) << 2;
            fast_unmasked = (n_prior4 == local_base4);
        }
        if (tok != prev_tok) {
            prev_tok = tok;
            const int p = s_i32_ld_g((__global__ int*)gen_addr((int5){t_off + tok, 0, 0, 0, 0}, pos));
            own_end = local_base4 + (p - (t_g_loc0 << 2));
            if (own_end > 2047) own_end = 2047;
        }

        const float snk0 = s_f32_ld_g((__global__ float*)gen_addr((int5){h + 0, 0, 0, 0, 0}, sinks)) * inv_scale;
        const float snk1 = s_f32_ld_g((__global__ float*)gen_addr((int5){h + 1, 0, 0, 0, 0}, sinks)) * inv_scale;
        const float snk2 = s_f32_ld_g((__global__ float*)gen_addr((int5){h + 2, 0, 0, 0, 0}, sinks)) * inv_scale;
        const float snk3 = s_f32_ld_g((__global__ float*)gen_addr((int5){h + 3, 0, 0, 0, 0}, sinks)) * inv_scale;

        int5 c0  = {0, lt, d2 + 0, 0, 0};
        int5 c1c = {0, lt, d2 + 1, 0, 0};
        int5 c2c = {0, lt, d2 + 2, 0, 0};
        int5 c3  = {0, lt, d2 + 3, 0, 0};
        bfloat128 m0 = (bfloat128)(bf16)snk0, m1 = (bfloat128)(bf16)snk1;
        bfloat128 m2 = (bfloat128)(bf16)snk2, m3 = (bfloat128)(bf16)snk3;

        if (fast_unmasked) {
            #pragma loop_unroll(1)
            for (int v = 0; v < 15; ++v) {
                const bfloat128 a0 = v_bf16_ld_tnsr_b(c0,  scores_bf, SW_L0CS); c0[0]  += 128;
                const bfloat128 a1 = v_bf16_ld_tnsr_b(c1c, scores_bf, SW_L0CS); c1c[0] += 128;
                const bfloat128 a2 = v_bf16_ld_tnsr_b(c2c, scores_bf, SW_L0CS); c2c[0] += 128;
                const bfloat128 a3 = v_bf16_ld_tnsr_b(c3,  scores_bf, SW_L0CS); c3[0]  += 128;
                hy4_spsm_b0[v] = a0; hy4_spsm_b1[v] = a1;
                hy4_spsm_b2[v] = a2; hy4_spsm_b3[v] = a3;
                m0 = v_bf16_max_b(m0, a0); m1 = v_bf16_max_b(m1, a1);
                m2 = v_bf16_max_b(m2, a2); m3 = v_bf16_max_b(m3, a3);
            }
            const short rem_v = (short)(own_end - 1920 + 1);
            const bfloat128 a0 = v_bf16_sel_less_i16_b(l128, rem_v, v_bf16_ld_tnsr_b(c0,  scores_bf, SW_L0CS), ninf_b);
            const bfloat128 a1 = v_bf16_sel_less_i16_b(l128, rem_v, v_bf16_ld_tnsr_b(c1c, scores_bf, SW_L0CS), ninf_b);
            const bfloat128 a2 = v_bf16_sel_less_i16_b(l128, rem_v, v_bf16_ld_tnsr_b(c2c, scores_bf, SW_L0CS), ninf_b);
            const bfloat128 a3 = v_bf16_sel_less_i16_b(l128, rem_v, v_bf16_ld_tnsr_b(c3,  scores_bf, SW_L0CS), ninf_b);
            hy4_spsm_b0[15] = a0; hy4_spsm_b1[15] = a1;
            hy4_spsm_b2[15] = a2; hy4_spsm_b3[15] = a3;
            m0 = v_bf16_max_b(m0, a0); m1 = v_bf16_max_b(m1, a1);
            m2 = v_bf16_max_b(m2, a2); m3 = v_bf16_max_b(m3, a3);
        } else {
            const short np_s = (short)n_prior4, lb_s = (short)local_base4, oe_s = (short)own_end;
            #pragma loop_unroll(1)
            for (int v = 0; v < 16; ++v) {
                const short128 k128 = l128 + (short)(v << 7);
                const short128 keep = v_i16_sel_grt_i16_b(k128, oe_s, (short128)0,
                                      v_i16_sel_less_i16_b(k128, np_s, (short128)1,
                                      v_i16_sel_less_i16_b(k128, lb_s, (short128)0, (short128)1)));
                const bfloat128 a0 = v_bf16_sel_eq_i16_b(keep, (short)0, ninf_b, v_bf16_ld_tnsr_b(c0,  scores_bf, SW_L0CS)); c0[0]  += 128;
                const bfloat128 a1 = v_bf16_sel_eq_i16_b(keep, (short)0, ninf_b, v_bf16_ld_tnsr_b(c1c, scores_bf, SW_L0CS)); c1c[0] += 128;
                const bfloat128 a2 = v_bf16_sel_eq_i16_b(keep, (short)0, ninf_b, v_bf16_ld_tnsr_b(c2c, scores_bf, SW_L0CS)); c2c[0] += 128;
                const bfloat128 a3 = v_bf16_sel_eq_i16_b(keep, (short)0, ninf_b, v_bf16_ld_tnsr_b(c3,  scores_bf, SW_L0CS)); c3[0]  += 128;
                hy4_spsm_b0[v] = a0; hy4_spsm_b1[v] = a1;
                hy4_spsm_b2[v] = a2; hy4_spsm_b3[v] = a3;
                m0 = v_bf16_max_b(m0, a0); m1 = v_bf16_max_b(m1, a1);
                m2 = v_bf16_max_b(m2, a2); m3 = v_bf16_max_b(m3, a3);
            }
        }

        const float64_pair_t mf0 = v_convert_bf16_to_f32_all_b(m0);
        const float64_pair_t mf1 = v_convert_bf16_to_f32_all_b(m1);
        const float64_pair_t mf2 = v_convert_bf16_to_f32_all_b(m2);
        const float64_pair_t mf3 = v_convert_bf16_to_f32_all_b(m3);
        float64 rm0_f = v_f32_max_b(mf0.v1, mf0.v2);
        float64 rm1_f = v_f32_max_b(mf1.v1, mf1.v2);
        float64 rm2_f = v_f32_max_b(mf2.v1, mf2.v2);
        float64 rm3_f = v_f32_max_b(mf3.v1, mf3.v2);
        HY4_SP_RMAX4(rm0_f, rm1_f, rm2_f, rm3_f);

        const bfloat128 rm0 = v_convert_f32_to_bf16_all_b((float64_pair_t){rm0_f, rm0_f});
        const bfloat128 rm1 = v_convert_f32_to_bf16_all_b((float64_pair_t){rm1_f, rm1_f});
        const bfloat128 rm2 = v_convert_f32_to_bf16_all_b((float64_pair_t){rm2_f, rm2_f});
        const bfloat128 rm3 = v_convert_f32_to_bf16_all_b((float64_pair_t){rm3_f, rm3_f});

        float128 s0 = {0}, s1 = {0}, s2 = {0}, s3 = {0};
        #pragma loop_unroll(1)
        for (int v = 0; v < 16; v += 4) {
            {
                bfloat128 e0, e1, e2, e3;
                HY4_SP_EXP2_X4(hy4_spsm_b0[v + 0], hy4_spsm_b0[v + 1], hy4_spsm_b0[v + 2], hy4_spsm_b0[v + 3], rm0, e0, e1, e2, e3);
                hy4_spsm_b0[v + 0] = e0; hy4_spsm_b0[v + 1] = e1; hy4_spsm_b0[v + 2] = e2; hy4_spsm_b0[v + 3] = e3;
                s0 = v_bf16_mac_acc32_b(e0, one_b, s0, 0); s0 = v_bf16_mac_acc32_b(e1, one_b, s0, 0);
                s0 = v_bf16_mac_acc32_b(e2, one_b, s0, 0); s0 = v_bf16_mac_acc32_b(e3, one_b, s0, 0);
            }
            {
                bfloat128 e0, e1, e2, e3;
                HY4_SP_EXP2_X4(hy4_spsm_b1[v + 0], hy4_spsm_b1[v + 1], hy4_spsm_b1[v + 2], hy4_spsm_b1[v + 3], rm1, e0, e1, e2, e3);
                hy4_spsm_b1[v + 0] = e0; hy4_spsm_b1[v + 1] = e1; hy4_spsm_b1[v + 2] = e2; hy4_spsm_b1[v + 3] = e3;
                s1 = v_bf16_mac_acc32_b(e0, one_b, s1, 0); s1 = v_bf16_mac_acc32_b(e1, one_b, s1, 0);
                s1 = v_bf16_mac_acc32_b(e2, one_b, s1, 0); s1 = v_bf16_mac_acc32_b(e3, one_b, s1, 0);
            }
            {
                bfloat128 e0, e1, e2, e3;
                HY4_SP_EXP2_X4(hy4_spsm_b2[v + 0], hy4_spsm_b2[v + 1], hy4_spsm_b2[v + 2], hy4_spsm_b2[v + 3], rm2, e0, e1, e2, e3);
                hy4_spsm_b2[v + 0] = e0; hy4_spsm_b2[v + 1] = e1; hy4_spsm_b2[v + 2] = e2; hy4_spsm_b2[v + 3] = e3;
                s2 = v_bf16_mac_acc32_b(e0, one_b, s2, 0); s2 = v_bf16_mac_acc32_b(e1, one_b, s2, 0);
                s2 = v_bf16_mac_acc32_b(e2, one_b, s2, 0); s2 = v_bf16_mac_acc32_b(e3, one_b, s2, 0);
            }
            {
                bfloat128 e0, e1, e2, e3;
                HY4_SP_EXP2_X4(hy4_spsm_b3[v + 0], hy4_spsm_b3[v + 1], hy4_spsm_b3[v + 2], hy4_spsm_b3[v + 3], rm3, e0, e1, e2, e3);
                hy4_spsm_b3[v + 0] = e0; hy4_spsm_b3[v + 1] = e1; hy4_spsm_b3[v + 2] = e2; hy4_spsm_b3[v + 3] = e3;
                s3 = v_bf16_mac_acc32_b(e0, one_b, s3, 0); s3 = v_bf16_mac_acc32_b(e1, one_b, s3, 0);
                s3 = v_bf16_mac_acc32_b(e2, one_b, s3, 0); s3 = v_bf16_mac_acc32_b(e3, one_b, s3, 0);
            }
        }

        float64 sum0 = s0.v1 + s0.v2, sum1 = s1.v1 + s1.v2;
        float64 sum2 = s2.v1 + s2.v2, sum3 = s3.v1 + s3.v2;
        HY4_SP_RSUM4(sum0, sum1, sum2, sum3);
        bfloat128 iv0, iv1, iv2, iv3;
        HY4_SP_SINK_INV4(sum0, snk0, rm0_f, iv0, sum1, snk1, rm1_f, iv1,
                         sum2, snk2, rm2_f, iv2, sum3, snk3, rm3_f, iv3);

        c0[0] = 0; c1c[0] = 0; c2c[0] = 0; c3[0] = 0;
        #pragma loop_unroll(1)
        for (int v = 0; v < 16; v += 2) {
            v_bf16_st_tnsr(c0,  probs, hy4_spsm_b0[v + 0] * iv0); c0[0]  += 128;
            v_bf16_st_tnsr(c0,  probs, hy4_spsm_b0[v + 1] * iv0); c0[0]  += 128;
            v_bf16_st_tnsr(c1c, probs, hy4_spsm_b1[v + 0] * iv1); c1c[0] += 128;
            v_bf16_st_tnsr(c1c, probs, hy4_spsm_b1[v + 1] * iv1); c1c[0] += 128;
            v_bf16_st_tnsr(c2c, probs, hy4_spsm_b2[v + 0] * iv2); c2c[0] += 128;
            v_bf16_st_tnsr(c2c, probs, hy4_spsm_b2[v + 1] * iv2); c2c[0] += 128;
            v_bf16_st_tnsr(c3,  probs, hy4_spsm_b3[v + 0] * iv3); c3[0]  += 128;
            v_bf16_st_tnsr(c3,  probs, hy4_spsm_b3[v + 1] * iv3); c3[0]  += 128;
        }
    }
}
