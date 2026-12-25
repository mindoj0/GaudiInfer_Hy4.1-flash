// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash ULTRA-FAST Fused Post-Block RMSNorm + 4-Stream iHC Residual Update
// (+ optional FP8 rescale of y, optional add_b for MoE routed+shared, optional Group-256 INT8 pack for PP-2 boundary!).
// Optimized: 1-cycle v_bf16_mac_acc32_b for Pass 1 sq, 4-vector HBM-pipelined Pass 3, in-place coords (0 IRF spills!).
// Index space: [T].
#include "hy4_math_gaudi2.h"

__local__ bfloat128 hy4_hcpst_y[24];
__local__ bfloat128 hy4_hcpst_nw[24];
__local__ float64   hy4_hcpst_ws[48];

void main(tensor y_in, tensor add_b, tensor x_sc, tensor w_sc, tensor norm_w,
          tensor post, tensor x_in, tensor x_out, tensor pp_i8, tensor pp_sc,
          float eps, int is_fp8, int has_add, int write_i8)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    int5 wc = {0, 0, 0, 0, 0};
    for (int v = 0; v < 24; ++v) {
        hy4_hcpst_nw[v] = v_bf16_ld_tnsr_b(wc, norm_w, 0);
        wc[0] += 128;
    }
    if (is_fp8) {
        int5 wsc = {0, 0, 0, 0, 0};
        for (int v = 0; v < 48; ++v) {
            hy4_hcpst_ws[v] = v_f32_ld_tnsr_b(wsc, w_sc, 0);
            wsc[0] += 64;
        }
    }

    const uint64 ulanes = read_lane_id_4b_b();
    const float64 lane_f = v_convert_i32_to_f32_b((int64)ulanes, 0);
    const uint64 l8  = ulanes & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);
    const float128 z128 = {0};

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        float xs = 1.0f;
        if (is_fp8) {
            xs = s_f32_ld_g((__global__ float*)gen_addr((int5){0, t, 0, 0, 0}, x_sc));
        }
        const float64 xs_v = (float64)xs;

        // Pass 1: 2-way pipelined assemble y in VLM + 1-cycle v_bf16_mac_acc32_b sum-of-squares!
        float128 sq0 = z128, sq1 = z128;
        int5 yc = {0, t, 0, 0, 0};
        #pragma loop_unroll(1)
        for (int v = 0; v < 24; v += 2) {
            bfloat128 yb0 = v_bf16_ld_tnsr_b(yc, y_in, SW_L0CS);
            bfloat128 ab0 = has_add ? v_bf16_ld_tnsr_b(yc, add_b, SW_L0CS) : (bfloat128)(bf16)0.0f;
            yc[0] += 128;
            bfloat128 yb1 = v_bf16_ld_tnsr_b(yc, y_in, SW_L0CS);
            bfloat128 ab1 = has_add ? v_bf16_ld_tnsr_b(yc, add_b, SW_L0CS) : (bfloat128)(bf16)0.0f;
            yc[0] += 128;

            if (is_fp8) {
                const float64_pair_t yf0 = v_convert_bf16_to_f32_all_b(yb0);
                const float64_pair_t yf1 = v_convert_bf16_to_f32_all_b(yb1);
                yb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){
                    (yf0.v1 * xs_v) * hy4_hcpst_ws[v * 2 + 0], (yf0.v2 * xs_v) * hy4_hcpst_ws[v * 2 + 1]
                });
                yb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){
                    (yf1.v1 * xs_v) * hy4_hcpst_ws[v * 2 + 2], (yf1.v2 * xs_v) * hy4_hcpst_ws[v * 2 + 3]
                });
            }
            if (has_add) {
                const float64_pair_t yf0 = v_convert_bf16_to_f32_all_b(yb0);
                const float64_pair_t yf1 = v_convert_bf16_to_f32_all_b(yb1);
                const float64_pair_t af0 = v_convert_bf16_to_f32_all_b(ab0);
                const float64_pair_t af1 = v_convert_bf16_to_f32_all_b(ab1);
                yb0 = v_convert_f32_to_bf16_all_b((float64_pair_t){yf0.v1 + af0.v1, yf0.v2 + af0.v2});
                yb1 = v_convert_f32_to_bf16_all_b((float64_pair_t){yf1.v1 + af1.v1, yf1.v2 + af1.v2});
            }
            hy4_hcpst_y[v + 0] = yb0;
            hy4_hcpst_y[v + 1] = yb1;
            sq0 = v_bf16_mac_acc32_b(yb0, yb0, sq0, 0);
            sq1 = v_bf16_mac_acc32_b(yb1, yb1, sq1, 0);
        }

        const float64 inv_v = m5_rsqrt64(hy4_r_sum64((sq0.v1 + sq0.v2) + (sq1.v1 + sq1.v2), c4, c2, c1) * (1.0f / 3072.0f) + eps);

        int5 pc = {0, t, 0, 0, 0};
        const float p0 = s_f32_ld_g((__global__ float*)gen_addr(pc, post)); pc[0] = 1;
        const float p1 = s_f32_ld_g((__global__ float*)gen_addr(pc, post)); pc[0] = 2;
        const float p2 = s_f32_ld_g((__global__ float*)gen_addr(pc, post)); pc[0] = 3;
        const float p3 = s_f32_ld_g((__global__ float*)gen_addr(pc, post));
        const float64 pv[4] = {(float64)p0, (float64)p1, (float64)p2, (float64)p3};

        // Pass 2: compute normed y in VLM (2-way pipelined, hoisted hy4_hcpst_nw!)
        #pragma loop_unroll(1)
        for (int v = 0; v < 24; v += 2) {
            const float64_pair_t yf0 = v_convert_bf16_to_f32_all_b(hy4_hcpst_y[v + 0]);
            const float64_pair_t yf1 = v_convert_bf16_to_f32_all_b(hy4_hcpst_y[v + 1]);
            hy4_hcpst_y[v + 0] = v_convert_f32_to_bf16_all_b((float64_pair_t){yf0.v1 * inv_v, yf0.v2 * inv_v}) * hy4_hcpst_nw[v + 0];
            hy4_hcpst_y[v + 1] = v_convert_f32_to_bf16_all_b((float64_pair_t){yf1.v1 * inv_v, yf1.v2 * inv_v}) * hy4_hcpst_nw[v + 1];
        }

        // Pass 3: update 4 residual streams in F32 (4-vector HBM-pipelined fast path when !write_i8!)
        if (!write_i8) {
            int5 xc = {0, t, 0, 0, 0};
            int5 oc = {0, t, 0, 0, 0};
            #pragma loop_unroll(1)
            for (int s = 0; s < 4; ++s) {
                const float64 ps = pv[s];
                #pragma loop_unroll(1)
                for (int v = 0; v < 24; v += 4) {
                    const bfloat128 rb0 = v_bf16_ld_tnsr_b(xc, x_in, SW_L0CS); xc[0] += 128;
                    const bfloat128 rb1 = v_bf16_ld_tnsr_b(xc, x_in, SW_L0CS); xc[0] += 128;
                    const bfloat128 rb2 = v_bf16_ld_tnsr_b(xc, x_in, SW_L0CS); xc[0] += 128;
                    const bfloat128 rb3 = v_bf16_ld_tnsr_b(xc, x_in, SW_L0CS); xc[0] += 128;
                    const float64_pair_t r0 = v_convert_bf16_to_f32_all_b(rb0), y0 = v_convert_bf16_to_f32_all_b(hy4_hcpst_y[v + 0]);
                    const float64_pair_t r1 = v_convert_bf16_to_f32_all_b(rb1), y1 = v_convert_bf16_to_f32_all_b(hy4_hcpst_y[v + 1]);
                    const float64_pair_t r2 = v_convert_bf16_to_f32_all_b(rb2), y2 = v_convert_bf16_to_f32_all_b(hy4_hcpst_y[v + 2]);
                    const float64_pair_t r3 = v_convert_bf16_to_f32_all_b(rb3), y3 = v_convert_bf16_to_f32_all_b(hy4_hcpst_y[v + 3]);
                    v_bf16_st_tnsr(oc, x_out, v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(ps, y0.v1, r0.v1), v_f32_mac_b(ps, y0.v2, r0.v2)})); oc[0] += 128;
                    v_bf16_st_tnsr(oc, x_out, v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(ps, y1.v1, r1.v1), v_f32_mac_b(ps, y1.v2, r1.v2)})); oc[0] += 128;
                    v_bf16_st_tnsr(oc, x_out, v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(ps, y2.v1, r2.v1), v_f32_mac_b(ps, y2.v2, r2.v2)})); oc[0] += 128;
                    v_bf16_st_tnsr(oc, x_out, v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(ps, y3.v1, r3.v1), v_f32_mac_b(ps, y3.v2, r3.v2)})); oc[0] += 128;
                }
            }
        } else {
            float64 sc_pack = 0.0f;
            int5 xc = {0, t, 0, 0, 0};
            #pragma loop_unroll(1)
            for (int s = 0; s < 4; ++s) {
                const float64 ps = pv[s];
                #pragma loop_unroll(1)
                for (int g = 0; g < 12; ++g) {
                    const int5 xc0 = xc;
                    const float64_pair_t r0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x_in, SW_L0CS)); xc[0] += 128;
                    const float64_pair_t r1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(xc, x_in, SW_L0CS)); xc[0] += 128;
                    const float64_pair_t y0 = v_convert_bf16_to_f32_all_b(hy4_hcpst_y[g * 2]);
                    const float64_pair_t y1 = v_convert_bf16_to_f32_all_b(hy4_hcpst_y[g * 2 + 1]);
                    const bfloat128 ob0 = v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(ps, y0.v1, r0.v1), v_f32_mac_b(ps, y0.v2, r0.v2)});
                    const bfloat128 ob1 = v_convert_f32_to_bf16_all_b((float64_pair_t){v_f32_mac_b(ps, y1.v1, r1.v1), v_f32_mac_b(ps, y1.v2, r1.v2)});
                    int5 oc0 = xc0;
                    v_bf16_st_tnsr(oc0, x_out, ob0); oc0[0] += 128;
                    v_bf16_st_tnsr(oc0, x_out, ob1);

                    const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(v_bf16_abs_b(ob0), v_bf16_abs_b(ob1)));
                    const float64 sc_v = (hy4_r_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1) + 1.0e-8f) * (1.0f / 127.0f);
                    float64 inv_g = as_float64((int64)0x7ef311c3 - as_int64(sc_v));
                    inv_g = inv_g * (2.0f - sc_v * inv_g);
                    inv_g = inv_g * (2.0f - sc_v * inv_g);
                    const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_g, inv_g});
                    sc_pack = v_f32_sel_eq_f32_b(lane_f, (float)(s * 12 + g), sc_v, sc_pack);
                    bfloat128_pair_t qbf = {
                        v_bf16_min_b(v_bf16_max_b(ob0 * inv_b, (bfloat128)(bf16)-127.0f), (bfloat128)(bf16)127.0f),
                        v_bf16_min_b(v_bf16_max_b(ob1 * inv_b, (bfloat128)(bf16)-127.0f), (bfloat128)(bf16)127.0f),
                    };
                    v_i8_st_tnsr(xc0, pp_i8, v_convert_bf16_to_i8_all_b(qbf, SW_RHNE));
                }
            }
            v_f32_st_tnsr((int5){0, t, 0, 0, 0}, pp_sc, sc_pack);
        }
    }
}
