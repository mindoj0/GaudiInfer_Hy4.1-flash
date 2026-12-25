// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Compressed Indexer Exact F32 4x Gated Key Pooling + Group-Start RoPE -> idx_k_cache.
// Exact match to HYV4FlashKeyCompressor (100% F32 matmul + softmax over 4 slots + RMSNorm + BF16 + RoPE):
//   - 8-group VLM tiling (34 KiB VLM) -> reads 128 KiB val_proj/gate_proj ONCE per 8 groups (8x less BW!).
//   - Uses native checkpoint layout val_proj[in=128, out=128] & gate_proj[in=128, out=128] (ZERO transpose!).
//   - 100% vectorized VPU (M5_SUM64_X4 across 4 slots per output channel).
// Tensors (dim 0 fastest):
//   tk_stream   bf16 [128, S_MAX]
//   val_proj    f32  [128, 128]
//   gate_proj   f32  [128, 128]
//   pos_bias    f32  [128, 4]
//   key_norm    f32  [128]
//   grp_cos     f32  [64, G_MAX]
//   grp_sin     f32  [64, G_MAX]
//   idx_k_cache bf16 [128, G_CAP]
// Scalar params: g_base (int), n_grp (int), eps (1e-5f).
// Index space: [n_grp] (up to 24 TPCs in parallel!).
#include "hy4_math_gaudi2.h"

#define HY4_KP_BG 8

__local__ float64 hy4_kp_tlo[HY4_KP_BG * 4];
__local__ float64 hy4_kp_thi[HY4_KP_BG * 4];
__local__ float64 hy4_kp_v[HY4_KP_BG * 4];
__local__ float64 hy4_kp_g[HY4_KP_BG * 4];
__local__ float64 hy4_kp_plo[HY4_KP_BG];

void main(tensor tk_stream, tensor val_proj, tensor gate_proj, tensor pos_bias,
          tensor key_norm, tensor grp_cos, tensor grp_sin, tensor idx_k_cache,
          int g_base, int n_grp, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    int g1 = end[0];
    if (g1 > n_grp) g1 = n_grp;
    if (start[0] >= g1) return;

    const uint64 ulanes = read_lane_id_4b_b();
    const float64 lane_f = v_convert_i32_to_f32_b((int64)ulanes, 0);
    const uint64 l8  = ulanes & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    int5 kn0 = {0, 0, 0, 0, 0}, kn1 = {64, 0, 0, 0, 0};
    const float64 knw0 = v_f32_ld_tnsr_b(kn0, key_norm, 0);
    const float64 knw1 = v_f32_ld_tnsr_b(kn1, key_norm, 0);

    float64 pb0[4], pb1[4];
    for (int j = 0; j < 4; ++j) {
        int5 b0 = {0, j, 0, 0, 0}, b1 = {64, j, 0, 0, 0};
        pb0[j] = v_f32_ld_tnsr_b(b0, pos_bias, 0);
        pb1[j] = v_f32_ld_tnsr_b(b1, pos_bias, 0);
    }

    const float64 zf = (float64)0.0f;

    #pragma loop_unroll(1)
    for (int g0 = start[0]; g0 < g1; g0 += HY4_KP_BG) {
        int ng = g1 - g0;
        if (ng > HY4_KP_BG) ng = HY4_KP_BG;

        // Load 4*ng BF16 tokens once into VLM as linear F32, zero-init lo accumulators
        #pragma loop_unroll(1)
        for (int k = 0; k < ng; ++k) {
            const int g = g0 + k;
            const int b = k << 2;
            for (int j = 0; j < 4; ++j) {
                int5 tc = {0, (g << 2) + j, 0, 0, 0};
                const float64_pair_t tf = m5_bf16_to_f32_linear(v_bf16_ld_tnsr_b(tc, tk_stream, SW_L0CS));
                hy4_kp_tlo[b + j] = tf.v1;
                hy4_kp_thi[b + j] = tf.v2;
                hy4_kp_v[b + j] = zf;
                hy4_kp_g[b + j] = zf;
            }
        }

        // Pass 1: Lower 64 output channels (lo) — loads val_proj/gate_proj ONCE per 8 groups!
        #pragma loop_unroll(1)
        for (int o = 0; o < 64; ++o) {
            const float of = (float)o;
            int5 w0 = {0, o, 0, 0, 0}, w1 = {64, o, 0, 0, 0};
            const float64 vw0 = v_f32_ld_tnsr_b(w0, val_proj, 0);
            const float64 vw1 = v_f32_ld_tnsr_b(w1, val_proj, 0);
            const float64 gw0 = v_f32_ld_tnsr_b(w0, gate_proj, 0);
            const float64 gw1 = v_f32_ld_tnsr_b(w1, gate_proj, 0);

            #pragma loop_unroll(1)
            for (int k = 0; k < ng; ++k) {
                const int b = k << 2;
                const float64 t0l = hy4_kp_tlo[b + 0], t0h = hy4_kp_thi[b + 0];
                const float64 t1l = hy4_kp_tlo[b + 1], t1h = hy4_kp_thi[b + 1];
                const float64 t2l = hy4_kp_tlo[b + 2], t2h = hy4_kp_thi[b + 2];
                const float64 t3l = hy4_kp_tlo[b + 3], t3h = hy4_kp_thi[b + 3];

                float64 dv0 = v_f32_mac_b(t0l, vw0, t0h * vw1);
                float64 dv1 = v_f32_mac_b(t1l, vw0, t1h * vw1);
                float64 dv2 = v_f32_mac_b(t2l, vw0, t2h * vw1);
                float64 dv3 = v_f32_mac_b(t3l, vw0, t3h * vw1);
                M5_SUM64_X4(dv0, dv1, dv2, dv3, c4, c2, c1);
                hy4_kp_v[b + 0] = v_f32_sel_eq_f32_b(lane_f, of, dv0, hy4_kp_v[b + 0]);
                hy4_kp_v[b + 1] = v_f32_sel_eq_f32_b(lane_f, of, dv1, hy4_kp_v[b + 1]);
                hy4_kp_v[b + 2] = v_f32_sel_eq_f32_b(lane_f, of, dv2, hy4_kp_v[b + 2]);
                hy4_kp_v[b + 3] = v_f32_sel_eq_f32_b(lane_f, of, dv3, hy4_kp_v[b + 3]);

                float64 dg0 = v_f32_mac_b(t0l, gw0, t0h * gw1);
                float64 dg1 = v_f32_mac_b(t1l, gw0, t1h * gw1);
                float64 dg2 = v_f32_mac_b(t2l, gw0, t2h * gw1);
                float64 dg3 = v_f32_mac_b(t3l, gw0, t3h * gw1);
                M5_SUM64_X4(dg0, dg1, dg2, dg3, c4, c2, c1);
                hy4_kp_g[b + 0] = v_f32_sel_eq_f32_b(lane_f, of, dg0, hy4_kp_g[b + 0]);
                hy4_kp_g[b + 1] = v_f32_sel_eq_f32_b(lane_f, of, dg1, hy4_kp_g[b + 1]);
                hy4_kp_g[b + 2] = v_f32_sel_eq_f32_b(lane_f, of, dg2, hy4_kp_g[b + 2]);
                hy4_kp_g[b + 3] = v_f32_sel_eq_f32_b(lane_f, of, dg3, hy4_kp_g[b + 3]);
            }
        }

        // Softmax lower 64 channels & reuse hy4_kp_v / hy4_kp_g for upper 64 channels
        #pragma loop_unroll(1)
        for (int k = 0; k < ng; ++k) {
            const int b = k << 2;
            const float64 g0v = hy4_kp_g[b + 0] + pb0[0];
            const float64 g1v = hy4_kp_g[b + 1] + pb0[1];
            const float64 g2v = hy4_kp_g[b + 2] + pb0[2];
            const float64 g3v = hy4_kp_g[b + 3] + pb0[3];
            const float64 mx = v_f32_max_b(v_f32_max_b(g0v, g1v), v_f32_max_b(g2v, g3v));
            const float64 e0 = ink_exp(g0v - mx);
            const float64 e1 = ink_exp(g1v - mx);
            const float64 e2 = ink_exp(g2v - mx);
            const float64 e3 = ink_exp(g3v - mx);
            const float64 inv = m5_recip64(e0 + e1 + e2 + e3);
            hy4_kp_plo[k] = (hy4_kp_v[b + 0] * e0 + hy4_kp_v[b + 1] * e1 +
                             hy4_kp_v[b + 2] * e2 + hy4_kp_v[b + 3] * e3) * inv;
            hy4_kp_v[b + 0] = zf; hy4_kp_v[b + 1] = zf; hy4_kp_v[b + 2] = zf; hy4_kp_v[b + 3] = zf;
            hy4_kp_g[b + 0] = zf; hy4_kp_g[b + 1] = zf; hy4_kp_g[b + 2] = zf; hy4_kp_g[b + 3] = zf;
        }

        // Pass 2: Upper 64 output channels (hi)
        #pragma loop_unroll(1)
        for (int o = 0; o < 64; ++o) {
            const float of = (float)o;
            int5 w0 = {0, o + 64, 0, 0, 0}, w1 = {64, o + 64, 0, 0, 0};
            const float64 vw0 = v_f32_ld_tnsr_b(w0, val_proj, 0);
            const float64 vw1 = v_f32_ld_tnsr_b(w1, val_proj, 0);
            const float64 gw0 = v_f32_ld_tnsr_b(w0, gate_proj, 0);
            const float64 gw1 = v_f32_ld_tnsr_b(w1, gate_proj, 0);

            #pragma loop_unroll(1)
            for (int k = 0; k < ng; ++k) {
                const int b = k << 2;
                const float64 t0l = hy4_kp_tlo[b + 0], t0h = hy4_kp_thi[b + 0];
                const float64 t1l = hy4_kp_tlo[b + 1], t1h = hy4_kp_thi[b + 1];
                const float64 t2l = hy4_kp_tlo[b + 2], t2h = hy4_kp_thi[b + 2];
                const float64 t3l = hy4_kp_tlo[b + 3], t3h = hy4_kp_thi[b + 3];

                float64 dv0 = v_f32_mac_b(t0l, vw0, t0h * vw1);
                float64 dv1 = v_f32_mac_b(t1l, vw0, t1h * vw1);
                float64 dv2 = v_f32_mac_b(t2l, vw0, t2h * vw1);
                float64 dv3 = v_f32_mac_b(t3l, vw0, t3h * vw1);
                M5_SUM64_X4(dv0, dv1, dv2, dv3, c4, c2, c1);
                hy4_kp_v[b + 0] = v_f32_sel_eq_f32_b(lane_f, of, dv0, hy4_kp_v[b + 0]);
                hy4_kp_v[b + 1] = v_f32_sel_eq_f32_b(lane_f, of, dv1, hy4_kp_v[b + 1]);
                hy4_kp_v[b + 2] = v_f32_sel_eq_f32_b(lane_f, of, dv2, hy4_kp_v[b + 2]);
                hy4_kp_v[b + 3] = v_f32_sel_eq_f32_b(lane_f, of, dv3, hy4_kp_v[b + 3]);

                float64 dg0 = v_f32_mac_b(t0l, gw0, t0h * gw1);
                float64 dg1 = v_f32_mac_b(t1l, gw0, t1h * gw1);
                float64 dg2 = v_f32_mac_b(t2l, gw0, t2h * gw1);
                float64 dg3 = v_f32_mac_b(t3l, gw0, t3h * gw1);
                M5_SUM64_X4(dg0, dg1, dg2, dg3, c4, c2, c1);
                hy4_kp_g[b + 0] = v_f32_sel_eq_f32_b(lane_f, of, dg0, hy4_kp_g[b + 0]);
                hy4_kp_g[b + 1] = v_f32_sel_eq_f32_b(lane_f, of, dg1, hy4_kp_g[b + 1]);
                hy4_kp_g[b + 2] = v_f32_sel_eq_f32_b(lane_f, of, dg2, hy4_kp_g[b + 2]);
                hy4_kp_g[b + 3] = v_f32_sel_eq_f32_b(lane_f, of, dg3, hy4_kp_g[b + 3]);
            }
        }

        // Softmax upper 64 + RMSNorm + Group-Start Interleaved GLM RoPE -> idx_k_cache
        #pragma loop_unroll(1)
        for (int k = 0; k < ng; ++k) {
            const int g = g0 + k;
            const int b = k << 2;
            const float64 g0v = hy4_kp_g[b + 0] + pb1[0];
            const float64 g1v = hy4_kp_g[b + 1] + pb1[1];
            const float64 g2v = hy4_kp_g[b + 2] + pb1[2];
            const float64 g3v = hy4_kp_g[b + 3] + pb1[3];
            const float64 mx = v_f32_max_b(v_f32_max_b(g0v, g1v), v_f32_max_b(g2v, g3v));
            const float64 e0 = ink_exp(g0v - mx);
            const float64 e1 = ink_exp(g1v - mx);
            const float64 e2 = ink_exp(g2v - mx);
            const float64 e3 = ink_exp(g3v - mx);
            const float64 inv = m5_recip64(e0 + e1 + e2 + e3);
            const float64 p_hi = (hy4_kp_v[b + 0] * e0 + hy4_kp_v[b + 1] * e1 +
                                  hy4_kp_v[b + 2] * e2 + hy4_kp_v[b + 3] * e3) * inv;
            const float64 p_lo = hy4_kp_plo[k];

            const float64 sq = v_f32_mac_b(p_lo, p_lo, p_hi * p_hi);
            const float64 inv_rms = m5_rsqrt64(m5_r_sum64(sq) * (1.0f / 128.0f) + eps);
            const bfloat128 kb = m5_f32_pair_to_bf16_linear((p_lo * inv_rms) * knw0, (p_hi * inv_rms) * knw1);

            int5 cc = {0, g, 0, 0, 0};
            const float64 cv = v_f32_ld_tnsr_b(cc, grp_cos, 0);
            const float64 sv = v_f32_ld_tnsr_b(cc, grp_sin, 0);
            const float64_pair_t kf = v_convert_bf16_to_f32_all_b(kb);
            const bfloat128 k_out = v_convert_f32_to_bf16_all_b((float64_pair_t){
                kf.v1 * cv - kf.v2 * sv,
                kf.v2 * cv + kf.v1 * sv
            });

            int5 oc = {0, g_base + g, 0, 0, 0};
            v_bf16_st_tnsr(oc, idx_k_cache, k_out);
        }
    }
}
