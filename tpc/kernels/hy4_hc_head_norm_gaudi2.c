// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Final 4-Stream iHC Collapse (hc_head) + Final RMSNorm (model.norm).
// Exact match to HYV4FlashHyperHead + HYV4FlashRMSNorm.
// Tensors (dim 0 fastest):
//   x       bf16 [12288, T]
//   hc_fn   f32  [12288, 4]
//   hc_base f32  [4]
//   hc_sc   f32  [1]
//   norm_w  bf16 [3072]
//   h_fin   bf16 [3072, T]
// Scalar params: eps (1e-5f), hc_eps (1e-6f).
// Index space: [T].
#include "hy4_math_gaudi2.h"

__local__ bfloat128 hy4_hch_buf[24];

void main(tensor x, tensor hc_fn, tensor hc_base, tensor hc_sc, tensor norm_w, tensor h_fin,
          float eps, float hc_eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    int5 sc0 = {0, 0, 0, 0, 0};
    const float h_scale = s_f32_ld_g((__global__ float*)gen_addr(sc0, hc_sc));
    float base[4];
    for (int r = 0; r < 4; ++r) {
        int5 bc = {r, 0, 0, 0, 0};
        base[r] = s_f32_ld_g((__global__ float*)gen_addr(bc, hc_base));
    }

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        float64 sq = 0.0f;
        float64 d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma loop_unroll(1)
        for (int v = 0; v < 96; ++v) {
            const int o0 = v << 7;
            const int o1 = o0 + 64;
            int5 xc = {o0, t, 0, 0, 0};
            const float64_pair_t xf = m5_bf16_to_f32_linear(v_bf16_ld_tnsr_b(xc, x, SW_L0CS));
            sq = v_f32_mac_b(xf.v1, xf.v1, sq);
            sq = v_f32_mac_b(xf.v2, xf.v2, sq);
            int5 f0 = {o0, 0, 0, 0, 0}, f1 = {o1, 0, 0, 0, 0};
            d0 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_b(f0, hc_fn, 0), d0);
            d0 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_b(f1, hc_fn, 0), d0);
            f0[1] = 1; f1[1] = 1;
            d1 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_b(f0, hc_fn, 0), d1);
            d1 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_b(f1, hc_fn, 0), d1);
            f0[1] = 2; f1[1] = 2;
            d2 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_b(f0, hc_fn, 0), d2);
            d2 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_b(f1, hc_fn, 0), d2);
            f0[1] = 3; f1[1] = 3;
            d3 = v_f32_mac_b(xf.v1, v_f32_ld_tnsr_b(f0, hc_fn, 0), d3);
            d3 = v_f32_mac_b(xf.v2, v_f32_ld_tnsr_b(f1, hc_fn, 0), d3);
        }
        M5_SUM64_X4(d0, d1, d2, d3, c4, c2, c1);
        const float64 inv_rms = m5_rsqrt64(m5_r_sum64(sq) * (1.0f / 12288.0f) + eps);
        const float64 pre0 = ink_sigmoid(d0 * inv_rms * h_scale + base[0]) + hc_eps;
        const float64 pre1 = ink_sigmoid(d1 * inv_rms * h_scale + base[1]) + hc_eps;
        const float64 pre2 = ink_sigmoid(d2 * inv_rms * h_scale + base[2]) + hc_eps;
        const float64 pre3 = ink_sigmoid(d3 * inv_rms * h_scale + base[3]) + hc_eps;

        float64 hsq = 0.0f;
        #pragma loop_unroll(1)
        for (int v = 0; v < 24; ++v) {
            const int d = v << 7;
            int5 c0 = {d,        t, 0, 0, 0};
            int5 c1c = {d + 3072, t, 0, 0, 0};
            int5 c2c = {d + 6144, t, 0, 0, 0};
            int5 c3c = {d + 9216, t, 0, 0, 0};
            const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0,  x, SW_L0CS));
            const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1c, x, SW_L0CS));
            const float64_pair_t x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c2c, x, SW_L0CS));
            const float64_pair_t x3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c3c, x, SW_L0CS));
            float64_pair_t s;
            s.v1 = x0.v1 * pre0 + x1.v1 * pre1 + x2.v1 * pre2 + x3.v1 * pre3;
            s.v2 = x0.v2 * pre0 + x1.v2 * pre1 + x2.v2 * pre2 + x3.v2 * pre3;
            const bfloat128 hb = v_convert_f32_to_bf16_all_b(s);
            hy4_hch_buf[v] = hb;
            const float64_pair_t hf = v_convert_bf16_to_f32_all_b(hb);
            hsq = v_f32_mac_b(hf.v1, hf.v1, hsq);
            hsq = v_f32_mac_b(hf.v2, hf.v2, hsq);
        }

        const float64 h_inv_v = m5_rsqrt64(m5_r_sum64(hsq) * (1.0f / 3072.0f) + eps);
        #pragma loop_unroll(1)
        for (int v = 0; v < 24; ++v) {
            const int d = v << 7;
            const float64_pair_t hf = v_convert_bf16_to_f32_all_b(hy4_hch_buf[v]);
            float64_pair_t np = {hf.v1 * h_inv_v, hf.v2 * h_inv_v};
            int5 wc = {d, 0, 0, 0, 0};
            int5 oc = {d, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, h_fin, v_convert_f32_to_bf16_all_b(np) * v_bf16_ld_tnsr_b(wc, norm_w, 0));
        }
    }
}
