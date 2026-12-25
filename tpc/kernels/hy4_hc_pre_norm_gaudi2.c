// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash ULTRA-FAST Fused 4-Stream iHC Pre + RMSNorm + 1-Cycle HW FP8 Quant + Optional F32 Copy.
//   - 4-way pipelined 1-cycle v_bf16_mac_acc32_b for x^2 and h^2 (3x fewer VPU ops!)
//   - 1-cycle HW v_convert_bf16_to_f8_all_b(SW_LINEAR | SW_RHNE | SW_CLIP_FP) (12x fewer FP8 pack ops!)
//   - Single HBM read of x[12288, t] into 24 KiB VLM + hoisted norm_w!
// Index space: [T].
#include "hy4_math_gaudi2.h"

__local__ bfloat128 hy4_hcp_x[96];    // 24 KiB VLM
__local__ bfloat128 hy4_hcp_buf[24];  //  6 KiB VLM
__local__ bfloat128 hy4_hcp_nw[24];   //  6 KiB VLM

void main(tensor x, tensor hc_dots, tensor hc_base, tensor hc_sc, tensor norm_w,
          tensor post, tensor h_bf16, tensor h_f8, tensor h_xsc, tensor h_f32,
          float eps, float hc_eps, float hc_mag, int want_f8, int want_f32)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    int5 sc0 = {0, 0, 0, 0, 0}, sc1 = {1, 0, 0, 0, 0};
    const float pre_scale  = s_f32_ld_g((__global__ float*)gen_addr(sc0, hc_sc));
    const float post_scale = s_f32_ld_g((__global__ float*)gen_addr(sc1, hc_sc));
    float base[8];
    for (int r = 0; r < 8; ++r) {
        int5 bc = {r, 0, 0, 0, 0};
        base[r] = s_f32_ld_g((__global__ float*)gen_addr(bc, hc_base));
    }
    int5 wc = {0, 0, 0, 0, 0};
    for (int v = 0; v < 24; ++v) {
        hy4_hcp_nw[v] = v_bf16_ld_tnsr_b(wc, norm_w, 0);
        wc[0] += 128;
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
        // Pass 1: 4-way pipelined single HBM read of x[12288, t] + 1-cycle v_bf16_mac_acc32_b!
        float128 sq0 = z128, sq1 = z128;
        int5 xc = {0, t, 0, 0, 0};
        #pragma loop_unroll(1)
        for (int v = 0; v < 96; v += 4) {
            const bfloat128 xb0 = v_bf16_ld_tnsr_b(xc, x, SW_L0CS); xc[0] += 128;
            const bfloat128 xb1 = v_bf16_ld_tnsr_b(xc, x, SW_L0CS); xc[0] += 128;
            const bfloat128 xb2 = v_bf16_ld_tnsr_b(xc, x, SW_L0CS); xc[0] += 128;
            const bfloat128 xb3 = v_bf16_ld_tnsr_b(xc, x, SW_L0CS); xc[0] += 128;
            hy4_hcp_x[v + 0] = xb0; hy4_hcp_x[v + 1] = xb1;
            hy4_hcp_x[v + 2] = xb2; hy4_hcp_x[v + 3] = xb3;
            sq0 = v_bf16_mac_acc32_b(xb0, xb0, sq0, 0);
            sq1 = v_bf16_mac_acc32_b(xb1, xb1, sq1, 0);
            sq0 = v_bf16_mac_acc32_b(xb2, xb2, sq0, 0);
            sq1 = v_bf16_mac_acc32_b(xb3, xb3, sq1, 0);
        }

        const float64 inv_rms = m5_rsqrt64(hy4_r_sum64((sq0.v1 + sq0.v2) + (sq1.v1 + sq1.v2), c4, c2, c1) * (1.0f / 12288.0f) + eps);

        float d[8];
        for (int r = 0; r < 8; ++r) {
            int5 dc = {r, t, 0, 0, 0};
            d[r] = s_f32_ld_g((__global__ float*)gen_addr(dc, hc_dots));
        }

        float64 s_pre0, s_pre1, s_pre2, s_pre3, s_pst0, s_pst1, s_pst2, s_pst3;
        HY4_SIG4((float64)d[0] * inv_rms * pre_scale  + base[0],
                 (float64)d[1] * inv_rms * pre_scale  + base[1],
                 (float64)d[2] * inv_rms * pre_scale  + base[2],
                 (float64)d[3] * inv_rms * pre_scale  + base[3],
                 s_pre0, s_pre1, s_pre2, s_pre3);
        HY4_SIG4((float64)d[4] * inv_rms * post_scale + base[4],
                 (float64)d[5] * inv_rms * post_scale + base[5],
                 (float64)d[6] * inv_rms * post_scale + base[6],
                 (float64)d[7] * inv_rms * post_scale + base[7],
                 s_pst0, s_pst1, s_pst2, s_pst3);

        const float64 pre0 = s_pre0 + hc_eps, pre1 = s_pre1 + hc_eps;
        const float64 pre2 = s_pre2 + hc_eps, pre3 = s_pre3 + hc_eps;
        const float64 pst0 = hc_mag * s_pst0 + hc_eps, pst1 = hc_mag * s_pst1 + hc_eps;
        const float64 pst2 = hc_mag * s_pst2 + hc_eps, pst3 = hc_mag * s_pst3 + hc_eps;

        float64 pv = pst0;
        pv = v_f32_sel_eq_f32_b(lane_f, 1.0f, pst1, pv);
        pv = v_f32_sel_eq_f32_b(lane_f, 2.0f, pst2, pv);
        pv = v_f32_sel_eq_f32_b(lane_f, 3.0f, pst3, pv);
        v_f32_st_tnsr((int5){0, t, 0, 0, 0}, post, pv);

        // Pass 2: 2-way pipelined collapse 4 streams in exact F32 + 1-cycle v_bf16_mac_acc32_b for h^2!
        float128 hsq0 = z128, hsq1 = z128;
        #pragma loop_unroll(1)
        for (int v = 0; v < 24; v += 2) {
            const float64_pair_t x0a = v_convert_bf16_to_f32_all_b(hy4_hcp_x[v + 0]);
            const float64_pair_t x1a = v_convert_bf16_to_f32_all_b(hy4_hcp_x[v + 24]);
            const float64_pair_t x2a = v_convert_bf16_to_f32_all_b(hy4_hcp_x[v + 48]);
            const float64_pair_t x3a = v_convert_bf16_to_f32_all_b(hy4_hcp_x[v + 72]);
            const float64_pair_t x0b = v_convert_bf16_to_f32_all_b(hy4_hcp_x[v + 1]);
            const float64_pair_t x1b = v_convert_bf16_to_f32_all_b(hy4_hcp_x[v + 25]);
            const float64_pair_t x2b = v_convert_bf16_to_f32_all_b(hy4_hcp_x[v + 49]);
            const float64_pair_t x3b = v_convert_bf16_to_f32_all_b(hy4_hcp_x[v + 73]);

            const bfloat128 hba = v_convert_f32_to_bf16_all_b((float64_pair_t){
                v_f32_mac_b(x3a.v1, pre3, v_f32_mac_b(x2a.v1, pre2, v_f32_mac_b(x1a.v1, pre1, x0a.v1 * pre0))),
                v_f32_mac_b(x3a.v2, pre3, v_f32_mac_b(x2a.v2, pre2, v_f32_mac_b(x1a.v2, pre1, x0a.v2 * pre0)))
            });
            const bfloat128 hbb = v_convert_f32_to_bf16_all_b((float64_pair_t){
                v_f32_mac_b(x3b.v1, pre3, v_f32_mac_b(x2b.v1, pre2, v_f32_mac_b(x1b.v1, pre1, x0b.v1 * pre0))),
                v_f32_mac_b(x3b.v2, pre3, v_f32_mac_b(x2b.v2, pre2, v_f32_mac_b(x1b.v2, pre1, x0b.v2 * pre0)))
            });
            hy4_hcp_buf[v + 0] = hba;
            hy4_hcp_buf[v + 1] = hbb;
            hsq0 = v_bf16_mac_acc32_b(hba, hba, hsq0, 0);
            hsq1 = v_bf16_mac_acc32_b(hbb, hbb, hsq1, 0);
        }

        const float64 h_inv_v = m5_rsqrt64(hy4_r_sum64((hsq0.v1 + hsq0.v2) + (hsq1.v1 + hsq1.v2), c4, c2, c1) * (1.0f / 3072.0f) + eps);

        // Pass 3: apply RMSNorm -> store h_bf16 (+ optional h_f32) and track max(|h_norm|) for FP8 quant.
        bfloat128 mx0 = (bfloat128)(bf16)0.0f, mx1 = (bfloat128)(bf16)0.0f;
        int5 oc = {0, t, 0, 0, 0};
        int5 fc = {0, t, 0, 0, 0};
        #pragma loop_unroll(1)
        for (int v = 0; v < 24; v += 2) {
            const float64_pair_t hfa = v_convert_bf16_to_f32_all_b(hy4_hcp_buf[v + 0]);
            const float64_pair_t hfb = v_convert_bf16_to_f32_all_b(hy4_hcp_buf[v + 1]);
            const bfloat128 ya = v_convert_f32_to_bf16_all_b((float64_pair_t){hfa.v1 * h_inv_v, hfa.v2 * h_inv_v}) * hy4_hcp_nw[v + 0];
            const bfloat128 yb = v_convert_f32_to_bf16_all_b((float64_pair_t){hfb.v1 * h_inv_v, hfb.v2 * h_inv_v}) * hy4_hcp_nw[v + 1];
            v_bf16_st_tnsr(oc, h_bf16, ya); oc[0] += 128;
            v_bf16_st_tnsr(oc, h_bf16, yb); oc[0] += 128;
            hy4_hcp_buf[v + 0] = ya;
            hy4_hcp_buf[v + 1] = yb;
            if (want_f8) {
                mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(ya));
                mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(yb));
            }
            if (want_f32) {
                const float64_pair_t yfa = m5_bf16_to_f32_linear(ya);
                const float64_pair_t yfb = m5_bf16_to_f32_linear(yb);
                v_f32_st_tnsr(fc, h_f32, yfa.v1); fc[0] += 64;
                v_f32_st_tnsr(fc, h_f32, yfa.v2); fc[0] += 64;
                v_f32_st_tnsr(fc, h_f32, yfb.v1); fc[0] += 64;
                v_f32_st_tnsr(fc, h_f32, yfb.v2); fc[0] += 64;
            }
        }

        if (want_f8) {
            const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
            const float64 mx64 = hy4_r_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
            const float64 sc_v = (mx64 + 1.0e-8f) * (1.0f / 240.0f);
            float64 inv_v = as_float64((int64)0x7ef311c3 - as_int64(sc_v));
            inv_v = inv_v * (2.0f - sc_v * inv_v);
            inv_v = inv_v * (2.0f - sc_v * inv_v);
            const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_v, inv_v});
            v_f32_st_tnsr((int5){0, t, 0, 0, 0}, h_xsc, sc_v);
            int5 qc = {0, t, 0, 0, 0};
            #pragma loop_unroll(3)
            for (int p = 0; p < 12; ++p) {
                v_f8_st_tnsr(qc, h_f8, v_convert_bf16_to_f8_all_b((bfloat128_pair_t){
                    hy4_hcp_buf[p * 2] * inv_b, hy4_hcp_buf[p * 2 + 1] * inv_b}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
                qc[0] += 256;
            }
        }
    }
}
