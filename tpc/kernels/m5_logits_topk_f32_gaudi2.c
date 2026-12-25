// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Direct-SCAL 1-Pass Streaming Exact Top-K / Min-P Certificate over F32 Logits [V=262144, T].
// Supports both BF16 lm_head (use_wsc=0) and FP8 lm_head (use_wsc=1: fused lv * (wv * row_xsc))!
// Each work-item (s, p) streams V/P elements (SW_L0CS on logits, 2-deep SWP, zero spills), maintaining
// exact per-lane top-4 (m1..m4, i1..i4) with smallest-index tie-breaking + exact 5th-largest upper bound m5.
// Across P partitions (P=6 for T<=4 -> 1536 candidates; P=3 for T<=32 -> 768 candidates), ANY element with
// val > max_p(max64(m5)) is 100% mathematically guaranteed present with zero omitted higher/equal elements!
//
// Tensors (dim 0 fastest):
//   logits    f32 [V=262144, T]
//   w_sc      f32 [V=262144]     (linear F32 scales; read only when use_wsc != 0)
//   x_sc      f32 [1, T]         (per-row F32 activation scale; read only when use_wsc != 0)
//   part_val  f32 [256, P, T]    (m1[64], m2[64], m3[64], m4[64])
//   part_idx  i32 [256, P, T]    (i1[64], i2[64], i3[64], i4[64])
//   part_meta f32 [64, P, T]     (lane 0 = max64(m5), lane 1 = max64(m1), lane 2 = row_xsc)
// Scalar params:
//   SRF 0: use_wsc (int: 0=BF16 lm_head, 1=FP8 lm_head)
//   SRF 1: P       (int: partitions per token, e.g. 6 or 3)
// Index space: [P * T].
#include "m5_math_gaudi2.h"

void main(tensor logits, tensor w_sc, tensor x_sc,
          tensor part_val, tensor part_idx, tensor part_meta,
          int use_wsc, int P)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    const int V        = get_dim_size(logits, 0);
    const int nv_total = V >> 6;
    const int nv_per   = (nv_total + P - 1) / P;
    const int64 lanes  = (int64)read_lane_id_4b_b();

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int s = wi / P;
        const int p = wi - s * P;
        const int v_beg = p * nv_per;
        int v_end = v_beg + nv_per;
        if (v_end > nv_total) v_end = nv_total;

        float row_xsc = 1.0f;
        if (use_wsc) {
            int5 xc = {0, s, 0, 0, 0};
            row_xsc = s_f32_ld_g((__global__ float*)gen_addr(xc, x_sc));
        }

        float64 m1 = -3.402823466e+38f;
        float64 m2 = -3.402823466e+38f;
        float64 m3 = -3.402823466e+38f;
        float64 m4 = -3.402823466e+38f;
        float64 m5 = -3.402823466e+38f;
        int64 i1 = 0, i2 = 0, i3 = 0, i4 = 0;

        #define M5_TK4_STEP(XVAL, BASE) do { \
            const float64 x_ = (XVAL); \
            const int64 idx_ = lanes + (BASE); \
            const bool64 c4_ = v_f32_cmp_grt_b(x_, m4); \
            const bool64 c3_ = v_f32_cmp_grt_b(x_, m3); \
            const bool64 c2_ = v_f32_cmp_grt_b(x_, m2); \
            const bool64 c1_ = v_f32_cmp_grt_b(x_, m1); \
            const float64 ev_ = v_f32_mov_vb(m4, 0, x_, c4_, 0); \
            m5 = v_f32_max_b(m5, ev_); \
            m4 = v_f32_mov_vb(x_,   0, m4, c4_, 0); \
            i4 = v_i32_mov_vb(idx_, 0, i4, c4_, 0); \
            m4 = v_f32_mov_vb(m3,   0, m4, c3_, 0); \
            i4 = v_i32_mov_vb(i3,   0, i4, c3_, 0); \
            m3 = v_f32_mov_vb(x_,   0, m3, c3_, 0); \
            i3 = v_i32_mov_vb(idx_, 0, i3, c3_, 0); \
            m3 = v_f32_mov_vb(m2,   0, m3, c2_, 0); \
            i3 = v_i32_mov_vb(i2,   0, i3, c2_, 0); \
            m2 = v_f32_mov_vb(x_,   0, m2, c2_, 0); \
            i2 = v_i32_mov_vb(idx_, 0, i2, c2_, 0); \
            m2 = v_f32_mov_vb(m1,   0, m2, c1_, 0); \
            i2 = v_i32_mov_vb(i1,   0, i2, c1_, 0); \
            m1 = v_f32_mov_vb(x_,   0, m1, c1_, 0); \
            i1 = v_i32_mov_vb(idx_, 0, i1, c1_, 0); \
        } while (0)

        if (v_beg < v_end) {
            int base = v_beg << 6;
            int5 lc = {base, s, 0, 0, 0};
            float64 lv = v_f32_ld_tnsr_b(lc, logits, SW_L0CS);
            if (use_wsc) {
                int5 wc = {base, 0, 0, 0, 0};
                float64 wv = v_f32_ld_tnsr_b(wc, w_sc, SW_L0CS);
                #pragma loop_unroll(1)
                for (int v = v_beg; v < v_end - 1; ++v) {
                    const int nbase = (v + 1) << 6;
                    lc[0] = nbase; wc[0] = nbase;
                    const float64 nlv = v_f32_ld_tnsr_b(lc, logits, SW_L0CS);
                    const float64 nwv = v_f32_ld_tnsr_b(wc, w_sc, SW_L0CS);
                    M5_TK4_STEP(lv * (wv * row_xsc), base);
                    lv = nlv; wv = nwv; base = nbase;
                }
                M5_TK4_STEP(lv * (wv * row_xsc), base);
            } else {
                #pragma loop_unroll(1)
                for (int v = v_beg; v < v_end - 1; ++v) {
                    const int nbase = (v + 1) << 6;
                    lc[0] = nbase;
                    const float64 nlv = v_f32_ld_tnsr_b(lc, logits, SW_L0CS);
                    M5_TK4_STEP(lv, base);
                    lv = nlv; base = nbase;
                }
                M5_TK4_STEP(lv, base);
            }
        }
        #undef M5_TK4_STEP

        const float64 max_m5 = m5_r_max64(m5);
        const float64 max_m1 = m5_r_max64(m1);
        float64 meta = max_m5;
        meta = v_f32_sel_eq_i32_b(lanes, 1, max_m1, meta);
        meta = v_f32_sel_eq_i32_b(lanes, 2, (float64)row_xsc, meta);

        int5 oc = {0, p, s, 0, 0};
        v_f32_st_tnsr(oc, part_val, m1); v_i32_st_tnsr(oc, part_idx, i1); oc[0] = 64;
        v_f32_st_tnsr(oc, part_val, m2); v_i32_st_tnsr(oc, part_idx, i2); oc[0] = 128;
        v_f32_st_tnsr(oc, part_val, m3); v_i32_st_tnsr(oc, part_idx, i3); oc[0] = 192;
        v_f32_st_tnsr(oc, part_val, m4); v_i32_st_tnsr(oc, part_idx, i4);

        int5 mc = {0, p, s, 0, 0};
        v_f32_st_tnsr(mc, part_meta, meta);
    }
}
