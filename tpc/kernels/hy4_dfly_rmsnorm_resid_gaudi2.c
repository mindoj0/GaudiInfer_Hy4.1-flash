// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash ULTRA-FAST DFly2.1 Non-iHC Standard RMSNorm + Residual Add (D = 3072, T = 7):
//   - 2-way pipelined 1-cycle v_bf16_mac_acc32_b + precomputed butterfly masks + hoisted norm weights!
//   mode == 0: h_out[t] = rmsnorm(x[t], next_w, eps)
//   mode == 1: sub = has_post_norm ? rmsnorm(sub_in[t], post_w, eps) : sub_in[t]
//              x[t] = x[t] + sub
//              h_out[t] = rmsnorm(x[t], next_w, eps)
// Index space: [T].
#include "hy4_math_gaudi2.h"

__local__ bfloat128 hy4_drn_buf[24];
__local__ bfloat128 hy4_drn_nw[24];

void main(tensor x, tensor sub_in, tensor post_w, tensor next_w, tensor h_out,
          float eps, int mode, int has_post_norm)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);
    const float128 z128 = {0};

    int5 wc = {0, 0, 0, 0, 0};
    for (int v = 0; v < 24; ++v) { hy4_drn_nw[v] = v_bf16_ld_tnsr_b(wc, next_w, 0); wc[0] += 128; }

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        if (mode == 1) {
            float64 inv_p = 1.0f;
            if (has_post_norm) {
                float128 sq0 = z128, sq1 = z128;
                int5 c = {0, t, 0, 0, 0};
                #pragma loop_unroll(1)
                for (int v = 0; v < 24; v += 2) {
                    const bfloat128 s0 = v_bf16_ld_tnsr_b(c, sub_in, SW_L0CS); c[0] += 128;
                    const bfloat128 s1 = v_bf16_ld_tnsr_b(c, sub_in, SW_L0CS); c[0] += 128;
                    hy4_drn_buf[v + 0] = s0; hy4_drn_buf[v + 1] = s1;
                    sq0 = v_bf16_mac_acc32_b(s0, s0, sq0, 0);
                    sq1 = v_bf16_mac_acc32_b(s1, s1, sq1, 0);
                }
                inv_p = m5_rsqrt64(hy4_r_sum64((sq0.v1 + sq0.v2) + (sq1.v1 + sq1.v2), c4, c2, c1) * (1.0f / 3072.0f) + eps);
            }
            float128 sq2a = z128, sq2b = z128;
            int5 c = {0, t, 0, 0, 0}, pc = {0, 0, 0, 0, 0};
            #pragma loop_unroll(1)
            for (int v = 0; v < 24; v += 2) {
                bfloat128 sv0, sv1;
                if (has_post_norm) {
                    const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(hy4_drn_buf[v + 0]);
                    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(hy4_drn_buf[v + 1]);
                    sv0 = v_convert_f32_to_bf16_all_b((float64_pair_t){f0.v1 * inv_p, f0.v2 * inv_p}) * v_bf16_ld_tnsr_b(pc, post_w, 0); pc[0] += 128;
                    sv1 = v_convert_f32_to_bf16_all_b((float64_pair_t){f1.v1 * inv_p, f1.v2 * inv_p}) * v_bf16_ld_tnsr_b(pc, post_w, 0); pc[0] += 128;
                } else {
                    int5 cs0 = c, cs1 = c; cs1[0] += 128;
                    sv0 = v_bf16_ld_tnsr_b(cs0, sub_in, SW_L0CS);
                    sv1 = v_bf16_ld_tnsr_b(cs1, sub_in, SW_L0CS);
                }
                const float64_pair_t sf0 = v_convert_bf16_to_f32_all_b(sv0), sf1 = v_convert_bf16_to_f32_all_b(sv1);
                int5 c1c = c; c1c[0] += 128;
                const float64_pair_t xf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c,   x, SW_L0CS));
                const float64_pair_t xf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1c, x, SW_L0CS));
                const bfloat128 xn0 = v_convert_f32_to_bf16_all_b((float64_pair_t){xf0.v1 + sf0.v1, xf0.v2 + sf0.v2});
                const bfloat128 xn1 = v_convert_f32_to_bf16_all_b((float64_pair_t){xf1.v1 + sf1.v1, xf1.v2 + sf1.v2});
                v_bf16_st_tnsr(c,   x, xn0);
                v_bf16_st_tnsr(c1c, x, xn1);
                c[0] += 256;
                hy4_drn_buf[v + 0] = xn0; hy4_drn_buf[v + 1] = xn1;
                sq2a = v_bf16_mac_acc32_b(xn0, xn0, sq2a, 0);
                sq2b = v_bf16_mac_acc32_b(xn1, xn1, sq2b, 0);
            }
            const float64 inv_n = m5_rsqrt64(hy4_r_sum64((sq2a.v1 + sq2a.v2) + (sq2b.v1 + sq2b.v2), c4, c2, c1) * (1.0f / 3072.0f) + eps);
            c[0] = 0;
            #pragma loop_unroll(1)
            for (int v = 0; v < 24; v += 2) {
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(hy4_drn_buf[v + 0]);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(hy4_drn_buf[v + 1]);
                v_bf16_st_tnsr(c, h_out, v_convert_f32_to_bf16_all_b((float64_pair_t){f0.v1 * inv_n, f0.v2 * inv_n}) * hy4_drn_nw[v + 0]); c[0] += 128;
                v_bf16_st_tnsr(c, h_out, v_convert_f32_to_bf16_all_b((float64_pair_t){f1.v1 * inv_n, f1.v2 * inv_n}) * hy4_drn_nw[v + 1]); c[0] += 128;
            }
        } else {
            float128 sq0 = z128, sq1 = z128;
            int5 c = {0, t, 0, 0, 0};
            #pragma loop_unroll(1)
            for (int v = 0; v < 24; v += 2) {
                const bfloat128 x0 = v_bf16_ld_tnsr_b(c, x, SW_L0CS); c[0] += 128;
                const bfloat128 x1 = v_bf16_ld_tnsr_b(c, x, SW_L0CS); c[0] += 128;
                hy4_drn_buf[v + 0] = x0; hy4_drn_buf[v + 1] = x1;
                sq0 = v_bf16_mac_acc32_b(x0, x0, sq0, 0);
                sq1 = v_bf16_mac_acc32_b(x1, x1, sq1, 0);
            }
            const float64 inv = m5_rsqrt64(hy4_r_sum64((sq0.v1 + sq0.v2) + (sq1.v1 + sq1.v2), c4, c2, c1) * (1.0f / 3072.0f) + eps);
            c[0] = 0;
            #pragma loop_unroll(1)
            for (int v = 0; v < 24; v += 2) {
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(hy4_drn_buf[v + 0]);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(hy4_drn_buf[v + 1]);
                v_bf16_st_tnsr(c, h_out, v_convert_f32_to_bf16_all_b((float64_pair_t){f0.v1 * inv, f0.v2 * inv}) * hy4_drn_nw[v + 0]); c[0] += 128;
                v_bf16_st_tnsr(c, h_out, v_convert_f32_to_bf16_all_b((float64_pair_t){f1.v1 * inv, f1.v2 * inv}) * hy4_drn_nw[v + 1]); c[0] += 128;
            }
        }
    }
}
