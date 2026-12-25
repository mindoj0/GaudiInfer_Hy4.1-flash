// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash MLA Softmax with Learnable Attention Sink (4-way VPU-Pipelined exp2 + Precomputed Masks + Range-Fast SWA/Sparse!).
// Supports BOTH F32 scores (scores_is_bf16=0: decode/DFly) AND BF16 scores (scores_is_bf16=1: 2x smaller + ZERO shuffles!).
// Modes:
//   mode == 0: Dense causal on [S, T, H] (mask k > pos[t] or k >= s_valid)
//   mode == 1: SWA causal window on [S, T, H] (k_pos = win_base + k; mask k >= s_valid or k_pos > pos[t] or k_pos < pos[t] - 511)
//   mode == 2: Legacy Sparse gathered on [S, D1, D2]: reads sel_idx[k, t], mask sel_idx < 0 or sel_idx > pos[t]
//   mode == 3: FAST 4-Token Group Sparse gathered on [2048, D1, D2] (ZERO sel_idx reads!!):
//              valid iff (k < 4 * min(pos[t]>>2, 511)) || (k >= 2044 && k <= 2044 + (pos[t] & 3))!
// Scalar params: scale (0.0625f), mode (int), win_base (int), s_valid (int), swap_th (int), t_off (int), scores_is_bf16 (int).
// Index space: [T_sub * H].
#include "hy4_math_gaudi2.h"

__local__ float64 hy4_sm_buf[36];  // up to S=2304 (36 x 64 f32 = 9 KiB VLM)

void main(tensor scores_f32, tensor scores_bf, tensor sinks, tensor pos, tensor sel_idx, tensor probs,
          float scale, int mode, int win_base, int s_valid, int swap_th, int t_off, int scores_is_bf16)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    const int S = scores_is_bf16 ? get_dim_size(scores_bf, 0) : get_dim_size(scores_f32, 0);
    const int T_sub = swap_th ? (scores_is_bf16 ? get_dim_size(scores_bf, 2) : get_dim_size(scores_f32, 2))
                              : (scores_is_bf16 ? get_dim_size(scores_bf, 1) : get_dim_size(scores_f32, 1));
    const uint64 ulanes = read_lane_id_4b_b();
    const int64 lane = (int64)ulanes;
    const int64 lane2 = lane << 1;
    const uint64 l8  = ulanes & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    const float log2e = 1.4426950408889634f;
    const float neg_inf = -1.0e20f;
    const float64 scale_l2 = (float64)(scale * log2e);

    int h = start[0] / T_sub;
    int t = start[0] - h * T_sub;
    int prev_h = -1;
    float sink_l2 = 0.0f;

    if (scores_is_bf16) {
        const int NV128 = S >> 7;
        const int NV_PAIR = NV128 & ~1;
        #pragma loop_unroll(1)
        for (int wi = start[0]; wi < end[0]; ++wi) {
            const int tg = t + t_off;
            if (h != prev_h) {
                prev_h = h;
                int5 hc = {h, 0, 0, 0, 0};
                sink_l2 = s_f32_ld_g((__global__ float*)gen_addr(hc, sinks)) * log2e;
            }
            int5 pc = {tg, 0, 0, 0, 0};
            const int p = s_i32_ld_g((__global__ int*)gen_addr(pc, pos));
            const int d1 = swap_th ? h : t;
            const int d2 = swap_th ? t : h;

            // Precompute exact valid inclusive range [k_lo, k_hi] for mode 0/1 -> single unsigned compare & interior skip!
            int k_lo = 0, k_hi = -1;
            if (mode == 0) {
                k_lo = 0;
                k_hi = (p < s_valid - 1) ? p : (s_valid - 1);
            } else if (mode == 1) {
                k_lo = (p - 511) - win_base;
                if (k_lo < 0) k_lo = 0;
                k_hi = p - win_base;
                if (k_hi > s_valid - 1) k_hi = s_valid - 1;
            }
            const unsigned int k_span = (k_hi >= k_lo) ? (unsigned int)(k_hi - k_lo) : 0u;
            const int own_g = p >> 2;
            const int n_prior4 = (own_g < 511 ? own_g : 511) << 2;
            const int own_end = 2044 + (p & 3);
            const int fast_unmasked = (mode == 3) && (n_prior4 == 2044);

            float64 mx0 = (float64)sink_l2, mx1 = (float64)sink_l2;
            if (fast_unmasked && NV128 == 16) {
                // Ultra-fast branchless 2-way pipelined pass for Sparse >2048 interior vectors (v=0..14 unmasked, v=15 masked)!
                #pragma loop_unroll(1)
                for (int v = 0; v < 14; v += 2) {
                    int5 sc0 = {v << 7,       d1, d2, 0, 0};
                    int5 sc1 = {(v + 1) << 7, d1, d2, 0, 0};
                    const float64_pair_t xf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc0, scores_bf, SW_L0CS));
                    const float64_pair_t xf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc1, scores_bf, SW_L0CS));
                    const float64 e0 = xf0.v1 * scale_l2, o0 = xf0.v2 * scale_l2;
                    const float64 e1 = xf1.v1 * scale_l2, o1 = xf1.v2 * scale_l2;
                    hy4_sm_buf[v * 2 + 0] = e0; hy4_sm_buf[v * 2 + 1] = o0;
                    hy4_sm_buf[v * 2 + 2] = e1; hy4_sm_buf[v * 2 + 3] = o1;
                    mx0 = v_f32_max_b(mx0, v_f32_max_b(e0, o0));
                    mx1 = v_f32_max_b(mx1, v_f32_max_b(e1, o1));
                }
                {
                    int5 sc14 = {14 << 7, d1, d2, 0, 0};
                    int5 sc15 = {15 << 7, d1, d2, 0, 0};
                    const float64_pair_t xf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc14, scores_bf, SW_L0CS));
                    const float64_pair_t xf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc15, scores_bf, SW_L0CS));
                    const float64 e0 = xf0.v1 * scale_l2, o0 = xf0.v2 * scale_l2;
                    const int64 ke = lane2 + 1920, ko = ke + 1;
                    const float64 e1 = v_f32_mov_vb((float64)neg_inf, 0, xf1.v1 * scale_l2, v_i32_cmp_grt_b(ke, own_end), 0);
                    const float64 o1 = v_f32_mov_vb((float64)neg_inf, 0, xf1.v2 * scale_l2, v_i32_cmp_grt_b(ko, own_end), 0);
                    hy4_sm_buf[28] = e0; hy4_sm_buf[29] = o0;
                    hy4_sm_buf[30] = e1; hy4_sm_buf[31] = o1;
                    mx0 = v_f32_max_b(mx0, v_f32_max_b(e0, o0));
                    mx1 = v_f32_max_b(mx1, v_f32_max_b(e1, o1));
                }
            } else {
                #pragma loop_unroll(1)
                for (int v = 0; v < NV128; ++v) {
                    const int k0 = v << 7;
                    int5 sc = {k0, d1, d2, 0, 0};
                    const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, scores_bf, SW_L0CS));
                    float64 xe = xf.v1 * scale_l2;
                    float64 xo = xf.v2 * scale_l2;
                    if (mode <= 1) {
                        if (k0 + 127 < k_lo || k0 > k_hi) {
                            xe = (float64)neg_inf;
                            xo = (float64)neg_inf;
                        } else if (k0 < k_lo || k0 + 127 > k_hi) {
                            const uint64 de = (uint64)(lane2 + (k0 - k_lo));
                            const uint64 do_ = de + 1u;
                            xe = v_f32_mov_vb((float64)neg_inf, 0, xe, v_u32_cmp_grt_b(de, k_span), 0);
                            xo = v_f32_mov_vb((float64)neg_inf, 0, xo, v_u32_cmp_grt_b(do_, k_span), 0);
                        }
                    } else if (!fast_unmasked || k0 >= 1920) {
                        const int64 ke = lane2 + k0;
                        const int64 ko = ke + 1;
                        const bool64 me = (v_i32_cmp_geq_b(ke, n_prior4) & v_i32_cmp_less_b(ke, 2044)) | v_i32_cmp_grt_b(ke, own_end);
                        const bool64 mo = (v_i32_cmp_geq_b(ko, n_prior4) & v_i32_cmp_less_b(ko, 2044)) | v_i32_cmp_grt_b(ko, own_end);
                        xe = v_f32_mov_vb((float64)neg_inf, 0, xe, me, 0);
                        xo = v_f32_mov_vb((float64)neg_inf, 0, xo, mo, 0);
                    }
                    hy4_sm_buf[v * 2]     = xe;
                    hy4_sm_buf[v * 2 + 1] = xo;
                    mx0 = v_f32_max_b(mx0, xe);
                    mx1 = v_f32_max_b(mx1, xo);
                }
            }
            const float64 max_v = hy4_r_max64(v_f32_max_b(mx0, mx1), c4, c2, c1);

            // Pass 2: 4-way zero-stall interleaved exp2 (2 x 128-element chunks per iter -> 3.5x faster VPU!)
            float64 sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
            #pragma loop_unroll(1)
            for (int v = 0; v < NV_PAIR; v += 2) {
                float64 e0, e1, e2, e3;
                HY4_EXP2_LE0_X4(hy4_sm_buf[v * 2 + 0] - max_v, hy4_sm_buf[v * 2 + 1] - max_v,
                                hy4_sm_buf[v * 2 + 2] - max_v, hy4_sm_buf[v * 2 + 3] - max_v,
                                e0, e1, e2, e3);
                hy4_sm_buf[v * 2 + 0] = e0; hy4_sm_buf[v * 2 + 1] = e1;
                hy4_sm_buf[v * 2 + 2] = e2; hy4_sm_buf[v * 2 + 3] = e3;
                sum0 += e0; sum1 += e1; sum2 += e2; sum3 += e3;
            }
            if (NV128 & 1) {
                const int v = NV_PAIR;
                const float64 ee = hy4_exp2_le0_64(hy4_sm_buf[v * 2]     - max_v);
                const float64 eo = hy4_exp2_le0_64(hy4_sm_buf[v * 2 + 1] - max_v);
                hy4_sm_buf[v * 2]     = ee;
                hy4_sm_buf[v * 2 + 1] = eo;
                sum0 += ee; sum1 += eo;
            }
            const float64 denom = hy4_r_sum64((sum0 + sum1) + (sum2 + sum3), c4, c2, c1) + hy4_exp2_le0_64((float64)sink_l2 - max_v);
            const float64 inv_d = m5_recip64(denom);

            // Pass 3: 2-way pipelined normalize & store BF16 probs
            #pragma loop_unroll(1)
            for (int v = 0; v < NV_PAIR; v += 2) {
                const bfloat128 pb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){
                    hy4_sm_buf[v * 2 + 0] * inv_d, hy4_sm_buf[v * 2 + 1] * inv_d
                });
                const bfloat128 pb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){
                    hy4_sm_buf[v * 2 + 2] * inv_d, hy4_sm_buf[v * 2 + 3] * inv_d
                });
                int5 oc0 = {v << 7,       d1, d2, 0, 0};
                int5 oc1 = {(v + 1) << 7, d1, d2, 0, 0};
                v_bf16_st_tnsr(oc0, probs, pb0);
                v_bf16_st_tnsr(oc1, probs, pb1);
            }
            if (NV128 & 1) {
                const int v = NV_PAIR;
                const bfloat128 pb = v_convert_f32_to_bf16_all_b((float64_pair_t){
                    hy4_sm_buf[v * 2] * inv_d, hy4_sm_buf[v * 2 + 1] * inv_d
                });
                int5 oc = {v << 7, d1, d2, 0, 0};
                v_bf16_st_tnsr(oc, probs, pb);
            }
            if (++t == T_sub) { t = 0; ++h; }
        }
        return;
    }

    // F32 scores path (decode T=1/T=8 & DFly2.1) — upgraded with 4-way exp2 + precomputed masks!
    const int NV = S >> 6;
    const int NV_QUAD = NV & ~3;
    #pragma loop_unroll(1)
    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int tg = t + t_off;
        if (h != prev_h) {
            prev_h = h;
            int5 hc = {h, 0, 0, 0, 0};
            sink_l2 = s_f32_ld_g((__global__ float*)gen_addr(hc, sinks)) * log2e;
        }
        int5 pc = {tg, 0, 0, 0, 0};
        const int p = s_i32_ld_g((__global__ int*)gen_addr(pc, pos));
        const int d1 = swap_th ? h : t;
        const int d2 = swap_th ? t : h;

        const int own_g = p >> 2;
        const int n_prior4 = (own_g < 511 ? own_g : 511) << 2;
        const int own_end = 2044 + (p & 3);

        float64 mx = (float64)sink_l2;
        #pragma loop_unroll(1)
        for (int v = 0; v < NV; ++v) {
            const int k0 = v << 6;
            int5 sc = {k0, d1, d2, 0, 0};
            float64 x = v_f32_ld_tnsr_b(sc, scores_f32, SW_L0CS) * scale_l2;
            const int64 kv = lane + k0;
            bool64 inv_m;
            if (mode == 0) {
                inv_m = v_i32_cmp_grt_b(kv, p) | v_i32_cmp_geq_b(kv, s_valid);
            } else if (mode == 1) {
                const int64 kpos = kv + win_base;
                inv_m = v_i32_cmp_grt_b(kpos, p) | v_i32_cmp_less_b(kpos, p - 511) | v_i32_cmp_geq_b(kv, s_valid);
            } else if (mode == 3) {
                inv_m = (v_i32_cmp_geq_b(kv, n_prior4) & v_i32_cmp_less_b(kv, 2044)) | v_i32_cmp_grt_b(kv, own_end);
            } else {
                int5 ic = {k0, tg, 0, 0, 0};
                const int64 idx = v_i32_ld_tnsr_b(ic, sel_idx, SW_L0CS);
                inv_m = v_i32_cmp_less_b(idx, 0) | v_i32_cmp_grt_b(idx, p);
            }
            x = v_f32_mov_vb((float64)neg_inf, 0, x, inv_m, 0);
            hy4_sm_buf[v] = x;
            mx = v_f32_max_b(mx, x);
        }
        const float64 max_v = hy4_r_max64(mx, c4, c2, c1);

        float64 sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        #pragma loop_unroll(1)
        for (int v = 0; v < NV_QUAD; v += 4) {
            float64 e0, e1, e2, e3;
            HY4_EXP2_LE0_X4(hy4_sm_buf[v + 0] - max_v, hy4_sm_buf[v + 1] - max_v,
                            hy4_sm_buf[v + 2] - max_v, hy4_sm_buf[v + 3] - max_v,
                            e0, e1, e2, e3);
            hy4_sm_buf[v + 0] = e0; hy4_sm_buf[v + 1] = e1;
            hy4_sm_buf[v + 2] = e2; hy4_sm_buf[v + 3] = e3;
            sum0 += e0; sum1 += e1; sum2 += e2; sum3 += e3;
        }
        for (int v = NV_QUAD; v < NV; ++v) {
            const float64 e = hy4_exp2_le0_64(hy4_sm_buf[v] - max_v);
            hy4_sm_buf[v] = e;
            sum0 += e;
        }
        const float64 denom = hy4_r_sum64((sum0 + sum1) + (sum2 + sum3), c4, c2, c1) + hy4_exp2_le0_64((float64)sink_l2 - max_v);
        const float64 inv_d = m5_recip64(denom);

        #pragma loop_unroll(1)
        for (int v = 0; v < NV; v += 2) {
            const bfloat128 pb = m5_f32_pair_to_bf16_linear(hy4_sm_buf[v] * inv_d,
                                                             hy4_sm_buf[v + 1] * inv_d);
            int5 oc = {v << 6, d1, d2, 0, 0};
            v_bf16_st_tnsr(oc, probs, pb);
        }

        if (++t == T_sub) { t = 0; ++h; }
    }
}
