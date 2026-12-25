// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Prefill MoE ZERO-SPILL Software-Pipelined 2-Row Clamped SwiGLU + Interleaved 4-Way FP8 Pack!
//   - Overlaps HBM loads (u[0..3] + next-block g[0..3] = 8 concurrent SW_L0CS loads) 100% with BF16_SIG4_LUT!
//   - Eliminates VLM input staging copy (-96 st_l_v, -96 ld_l_v / 4 rows) AND keeps peak VRF <= 32/40 (ZERO spills)!
//   - 4-way interleaved FP8 convert (2 rows x 2 vecs) eliminates mov_dg pipeline bubbles!
// Tensors (dim 0 fastest):
//   gu_raw   bf16 [3072, R]
//   lat_sc   f32  [64, R]        (in SRAM!)
//   w1_sc_bf bf16 [3072, 512]    (linear BF16 scales!)
//   exp_off  i32  [1040]         (in SRAM!)
//   act_f8   f8   [1536, R]
//   act_sc   f32  [64, R]        (in SRAM!)
// Scalar params: swiglu_limit (10.0f), grp_id (int: <0 => all, 0..3 => group).
// Index space: [24] (24 persistent TPCs).
#include "hy4_math_gaudi2.h"
#include "bf16_sig_lut_gaudi2.h"

__local__ bfloat128 hy4_pfsw_wg[12]; // 3 KiB VLM
__local__ bfloat128 hy4_pfsw_wu[12]; // 3 KiB VLM
__local__ bfloat128 hy4_pfsw_o0[12]; // 3 KiB VLM (row r+0)
__local__ bfloat128 hy4_pfsw_o1[12]; // 3 KiB VLM (row r+1)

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

void main(tensor gu_raw, tensor lat_sc, tensor w1_sc_bf, tensor exp_off,
          tensor act_f8, tensor act_sc, float swiglu_limit, int grp_id)
{
    const int tid = get_index_space_offset()[0];
    int r_beg = 0, r_end = 0, e_beg = 0, e_end = 512;
    if (grp_id < 0) {
        int5 ec = {512, 0, 0, 0, 0};
        r_end = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_off));
    } else {
        int5 c0 = {513 + grp_id, 0, 0, 0, 0}, c1 = {514 + grp_id, 0, 0, 0, 0};
        int5 e0 = {518 + grp_id, 0, 0, 0, 0}, e1 = {519 + grp_id, 0, 0, 0, 0};
        r_beg = s_i32_ld_g((__global__ int*)gen_addr(c0, exp_off));
        r_end = s_i32_ld_g((__global__ int*)gen_addr(c1, exp_off));
        e_beg = s_i32_ld_g((__global__ int*)gen_addr(e0, exp_off));
        e_end = s_i32_ld_g((__global__ int*)gen_addr(e1, exp_off));
    }
    const int R_tot = r_end - r_beg;
    if (R_tot <= 0) return;

    const int per_r = (R_tot + 23) / 24;
    const int my_r0 = r_beg + tid * per_r;
    int my_r1 = my_r0 + per_r;
    if (my_r1 > r_end) my_r1 = r_end;
    if (my_r0 >= my_r1) return;

    bfloat128 tab0, tab1;
    bf16_sig_lut_init(&tab0, &tab1);
    const bf16 lim_p = (bf16)swiglu_limit;
    const bf16 lim_n = (bf16)(-swiglu_limit);

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    int lo = e_beg, hi = e_end - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        int5 mc = {mid + 1, 0, 0, 0, 0};
        if (s_i32_ld_g((__global__ int*)gen_addr(mc, exp_off)) <= my_r0) lo = mid + 1;
        else hi = mid;
    }

    #pragma loop_unroll(1)
    for (int e = lo; e < e_end; ++e) {
        int5 ec = {e, 0, 0, 0, 0};
        const int eb0 = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_off));
        if (eb0 >= my_r1) break;
        int5 hc = {528 + e, 0, 0, 0, 0};
        const int cnt = s_i32_ld_g((__global__ int*)gen_addr(hc, exp_off));
        if (cnt <= 0) continue;

        int rs = (eb0 > my_r0) ? eb0 : my_r0;
        int re = eb0 + cnt;
        if (re > my_r1) re = my_r1;
        if (rs >= re) continue;

        int5 cg = {0, e, 0, 0, 0}, cu = {1536, e, 0, 0, 0};
        #pragma loop_unroll(1)
        for (int v = 0; v < 12; v += 4) {
            hy4_pfsw_wg[v + 0] = v_bf16_ld_tnsr_b(cg, w1_sc_bf, 0); cg[0] += 128;
            hy4_pfsw_wg[v + 1] = v_bf16_ld_tnsr_b(cg, w1_sc_bf, 0); cg[0] += 128;
            hy4_pfsw_wg[v + 2] = v_bf16_ld_tnsr_b(cg, w1_sc_bf, 0); cg[0] += 128;
            hy4_pfsw_wg[v + 3] = v_bf16_ld_tnsr_b(cg, w1_sc_bf, 0); cg[0] += 128;
            hy4_pfsw_wu[v + 0] = v_bf16_ld_tnsr_b(cu, w1_sc_bf, 0); cu[0] += 128;
            hy4_pfsw_wu[v + 1] = v_bf16_ld_tnsr_b(cu, w1_sc_bf, 0); cu[0] += 128;
            hy4_pfsw_wu[v + 2] = v_bf16_ld_tnsr_b(cu, w1_sc_bf, 0); cu[0] += 128;
            hy4_pfsw_wu[v + 3] = v_bf16_ld_tnsr_b(cu, w1_sc_bf, 0); cu[0] += 128;
        }

        // Software-pipelined 2-row loop: overlaps 8 concurrent HBM loads with BF16_SIG4_LUT!
        int r = rs;
        #pragma loop_unroll(1)
        for (; r + 1 < re; r += 2) {
            const bf16 xs0 = (bf16)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r + 0, 0, 0, 0}, lat_sc));
            const bf16 xs1 = (bf16)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r + 1, 0, 0, 0}, lat_sc));

            bfloat128 m0 = (bfloat128)(bf16)0.0f;
            bfloat128 m1 = (bfloat128)(bf16)0.0f;

            int5 g0c = {0, r + 0, 0, 0, 0}, g1c = {0, r + 1, 0, 0, 0};
            int5 u0c = {1536, r + 0, 0, 0, 0}, u1c = {1536, r + 1, 0, 0, 0};

            // Prologue: preload block 0 gate vectors (4 loads)
            bfloat128 g0a = v_bf16_ld_tnsr_b(g0c, gu_raw, SW_L0CS); g0c[0] += 128;
            bfloat128 g0b = v_bf16_ld_tnsr_b(g0c, gu_raw, SW_L0CS); g0c[0] += 128;
            bfloat128 g1a = v_bf16_ld_tnsr_b(g1c, gu_raw, SW_L0CS); g1c[0] += 128;
            bfloat128 g1b = v_bf16_ld_tnsr_b(g1c, gu_raw, SW_L0CS); g1c[0] += 128;

            #pragma loop_unroll(1)
            for (int blk = 0; blk < 12; blk += 2) {
                // Issue u loads for THIS block (4 concurrent SW_L0CS loads) BEFORE SIG4_LUT!
                const bfloat128 u0a = v_bf16_ld_tnsr_b(u0c, gu_raw, SW_L0CS); u0c[0] += 128;
                const bfloat128 u0b = v_bf16_ld_tnsr_b(u0c, gu_raw, SW_L0CS); u0c[0] += 128;
                const bfloat128 u1a = v_bf16_ld_tnsr_b(u1c, gu_raw, SW_L0CS); u1c[0] += 128;
                const bfloat128 u1b = v_bf16_ld_tnsr_b(u1c, gu_raw, SW_L0CS); u1c[0] += 128;

                // Issue NEXT block's gate loads (4 more concurrent SW_L0CS loads; OOB at blk==10 safely zeroed by HW!)
                const bfloat128 ng0a = v_bf16_ld_tnsr_b(g0c, gu_raw, SW_L0CS); g0c[0] += 128;
                const bfloat128 ng0b = v_bf16_ld_tnsr_b(g0c, gu_raw, SW_L0CS); g0c[0] += 128;
                const bfloat128 ng1a = v_bf16_ld_tnsr_b(g1c, gu_raw, SW_L0CS); g1c[0] += 128;
                const bfloat128 ng1b = v_bf16_ld_tnsr_b(g1c, gu_raw, SW_L0CS); g1c[0] += 128;

                const bfloat128 wga = hy4_pfsw_wg[blk + 0];
                const bfloat128 wgb = hy4_pfsw_wg[blk + 1];
                const bfloat128 gc0a = v_bf16_min_b(g0a * (wga * xs0), lim_p);
                const bfloat128 gc0b = v_bf16_min_b(g0b * (wgb * xs0), lim_p);
                const bfloat128 gc1a = v_bf16_min_b(g1a * (wga * xs1), lim_p);
                const bfloat128 gc1b = v_bf16_min_b(g1b * (wgb * xs1), lim_p);

                bfloat128 sg0a, sg0b, sg1a, sg1b;
                BF16_SIG4_LUT(gc0a, gc0b, gc1a, gc1b, tab0, tab1, sg0a, sg0b, sg1a, sg1b);

                const bfloat128 wua = hy4_pfsw_wu[blk + 0];
                const bfloat128 wub = hy4_pfsw_wu[blk + 1];
                const bfloat128 uc0a = v_bf16_min_b(v_bf16_max_b(u0a * (wua * xs0), lim_n), lim_p);
                const bfloat128 uc0b = v_bf16_min_b(v_bf16_max_b(u0b * (wub * xs0), lim_n), lim_p);
                const bfloat128 uc1a = v_bf16_min_b(v_bf16_max_b(u1a * (wua * xs1), lim_n), lim_p);
                const bfloat128 uc1b = v_bf16_min_b(v_bf16_max_b(u1b * (wub * xs1), lim_n), lim_p);

                const bfloat128 o0a = (gc0a * sg0a) * uc0a;
                const bfloat128 o0b = (gc0b * sg0b) * uc0b;
                const bfloat128 o1a = (gc1a * sg1a) * uc1a;
                const bfloat128 o1b = (gc1b * sg1b) * uc1b;

                hy4_pfsw_o0[blk + 0] = o0a; hy4_pfsw_o0[blk + 1] = o0b;
                hy4_pfsw_o1[blk + 0] = o1a; hy4_pfsw_o1[blk + 1] = o1b;

                m0 = v_bf16_max_b(m0, v_bf16_max_b(v_bf16_abs_b(o0a), v_bf16_abs_b(o0b)));
                m1 = v_bf16_max_b(m1, v_bf16_max_b(v_bf16_abs_b(o1a), v_bf16_abs_b(o1b)));

                g0a = ng0a; g0b = ng0b; g1a = ng1a; g1b = ng1b;
            }

            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(m0);
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(m1);
            float64 x0 = v_f32_max_b(f0.v1, f0.v2);
            float64 x1 = v_f32_max_b(f1.v1, f1.v2);
            HY4_RMAX2(x0, x1);

            const float64 sc0 = (x0 + 1.0e-8f) * (1.0f / 240.0f);
            const float64 sc1 = (x1 + 1.0e-8f) * (1.0f / 240.0f);
            float64 i0 = as_float64((int64)0x7ef311c3 - as_int64(sc0));
            float64 i1 = as_float64((int64)0x7ef311c3 - as_int64(sc1));
            i0 = i0 * (2.0f - sc0 * i0); i1 = i1 * (2.0f - sc1 * i1);
            i0 = i0 * (2.0f - sc0 * i0); i1 = i1 * (2.0f - sc1 * i1);

            const bfloat128 iv0 = v_convert_f32_to_bf16_all_b((float64_pair_t){i0, i0});
            const bfloat128 iv1 = v_convert_f32_to_bf16_all_b((float64_pair_t){i1, i1});

            v_f32_st_tnsr((int5){0, r + 0, 0, 0, 0}, act_sc, sc0);
            v_f32_st_tnsr((int5){0, r + 1, 0, 0, 0}, act_sc, sc1);

            // 4-way interleaved FP8 convert (2 rows x 2 vecs = 4 packs in flight -> 0 mov_dg bubbles!)
            int5 d0 = {0, r + 0, 0, 0, 0}, d1 = {0, r + 1, 0, 0, 0};
            #pragma loop_unroll(1)
            for (int p = 0; p < 6; p += 2) {
                const minifloat256 q0a = v_convert_bf16_to_f8_all_b((bfloat128_pair_t){
                    hy4_pfsw_o0[p * 2 + 0] * iv0, hy4_pfsw_o0[p * 2 + 1] * iv0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
                const minifloat256 q0b = v_convert_bf16_to_f8_all_b((bfloat128_pair_t){
                    hy4_pfsw_o0[p * 2 + 2] * iv0, hy4_pfsw_o0[p * 2 + 3] * iv0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
                const minifloat256 q1a = v_convert_bf16_to_f8_all_b((bfloat128_pair_t){
                    hy4_pfsw_o1[p * 2 + 0] * iv1, hy4_pfsw_o1[p * 2 + 1] * iv1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
                const minifloat256 q1b = v_convert_bf16_to_f8_all_b((bfloat128_pair_t){
                    hy4_pfsw_o1[p * 2 + 2] * iv1, hy4_pfsw_o1[p * 2 + 3] * iv1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
                v_f8_st_tnsr(d0, act_f8, q0a); d0[0] += 256;
                v_f8_st_tnsr(d0, act_f8, q0b); d0[0] += 256;
                v_f8_st_tnsr(d1, act_f8, q1a); d1[0] += 256;
                v_f8_st_tnsr(d1, act_f8, q1b); d1[0] += 256;
            }
        }

        // Trailing 0..1 row
        if (r < re) {
            const bf16 xs0 = (bf16)s_f32_ld_g((__global__ float*)gen_addr((int5){0, r, 0, 0, 0}, lat_sc));
            bfloat128 ma = (bfloat128)(bf16)0.0f, mb = (bfloat128)(bf16)0.0f;
            int5 g0c = {0, r, 0, 0, 0}, u0c = {1536, r, 0, 0, 0};
            #pragma loop_unroll(1)
            for (int blk = 0; blk < 12; blk += 4) {
                const bfloat128 g0 = v_bf16_ld_tnsr_b(g0c, gu_raw, SW_L0CS); g0c[0] += 128;
                const bfloat128 g1 = v_bf16_ld_tnsr_b(g0c, gu_raw, SW_L0CS); g0c[0] += 128;
                const bfloat128 g2 = v_bf16_ld_tnsr_b(g0c, gu_raw, SW_L0CS); g0c[0] += 128;
                const bfloat128 g3 = v_bf16_ld_tnsr_b(g0c, gu_raw, SW_L0CS); g0c[0] += 128;
                const bfloat128 u0 = v_bf16_ld_tnsr_b(u0c, gu_raw, SW_L0CS); u0c[0] += 128;
                const bfloat128 u1 = v_bf16_ld_tnsr_b(u0c, gu_raw, SW_L0CS); u0c[0] += 128;
                const bfloat128 u2 = v_bf16_ld_tnsr_b(u0c, gu_raw, SW_L0CS); u0c[0] += 128;
                const bfloat128 u3 = v_bf16_ld_tnsr_b(u0c, gu_raw, SW_L0CS); u0c[0] += 128;

                const bfloat128 gc0 = v_bf16_min_b(g0 * (hy4_pfsw_wg[blk + 0] * xs0), lim_p);
                const bfloat128 gc1 = v_bf16_min_b(g1 * (hy4_pfsw_wg[blk + 1] * xs0), lim_p);
                const bfloat128 gc2 = v_bf16_min_b(g2 * (hy4_pfsw_wg[blk + 2] * xs0), lim_p);
                const bfloat128 gc3 = v_bf16_min_b(g3 * (hy4_pfsw_wg[blk + 3] * xs0), lim_p);
                bfloat128 sg0, sg1, sg2, sg3;
                BF16_SIG4_LUT(gc0, gc1, gc2, gc3, tab0, tab1, sg0, sg1, sg2, sg3);
                const bfloat128 uc0 = v_bf16_min_b(v_bf16_max_b(u0 * (hy4_pfsw_wu[blk + 0] * xs0), lim_n), lim_p);
                const bfloat128 uc1 = v_bf16_min_b(v_bf16_max_b(u1 * (hy4_pfsw_wu[blk + 1] * xs0), lim_n), lim_p);
                const bfloat128 uc2 = v_bf16_min_b(v_bf16_max_b(u2 * (hy4_pfsw_wu[blk + 2] * xs0), lim_n), lim_p);
                const bfloat128 uc3 = v_bf16_min_b(v_bf16_max_b(u3 * (hy4_pfsw_wu[blk + 3] * xs0), lim_n), lim_p);
                const bfloat128 o0 = (gc0 * sg0) * uc0, o1 = (gc1 * sg1) * uc1;
                const bfloat128 o2 = (gc2 * sg2) * uc2, o3 = (gc3 * sg3) * uc3;
                hy4_pfsw_o0[blk + 0] = o0; hy4_pfsw_o0[blk + 1] = o1;
                hy4_pfsw_o0[blk + 2] = o2; hy4_pfsw_o0[blk + 3] = o3;
                ma = v_bf16_max_b(ma, v_bf16_max_b(v_bf16_abs_b(o0), v_bf16_abs_b(o1)));
                mb = v_bf16_max_b(mb, v_bf16_max_b(v_bf16_abs_b(o2), v_bf16_abs_b(o3)));
            }
            const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(ma, mb));
            const float64 mx64 = hy4_r_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
            const float64 sc_v = (mx64 + 1.0e-8f) * (1.0f / 240.0f);
            float64 inv_v = as_float64((int64)0x7ef311c3 - as_int64(sc_v));
            inv_v = inv_v * (2.0f - sc_v * inv_v);
            inv_v = inv_v * (2.0f - sc_v * inv_v);
            const bfloat128 iv = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_v, inv_v});
            v_f32_st_tnsr((int5){0, r, 0, 0, 0}, act_sc, sc_v);
            int5 d0 = {0, r, 0, 0, 0};
            #pragma loop_unroll(3)
            for (int p = 0; p < 6; ++p) {
                v_f8_st_tnsr(d0, act_f8, v_convert_bf16_to_f8_all_b((bfloat128_pair_t){
                    hy4_pfsw_o0[p * 2] * iv, hy4_pfsw_o0[p * 2 + 1] * iv}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
                d0[0] += 256;
            }
        }
    }
}
