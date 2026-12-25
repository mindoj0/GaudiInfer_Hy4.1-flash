// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash ULTRA-FAST Universal RMSNorm (+ 1-Cycle HW FP8 Quant) for D in {128, 512, 1024, 3072}.
//   - Hoisted norm weights w in 6 KiB VLM (1x load per TPC!)
//   - 2-way pipelined 1-cycle v_bf16_mac_acc32_b + precomputed butterfly masks!
//   - 1-cycle HW v_convert_bf16_to_f8_all_b(SW_LINEAR | SW_RHNE | SW_CLIP_FP)!
// Scalar params: eps (1e-5f), want_f8 (0=bf16 only, 1=bf16+f8, 2=f8 only [skip dead bf16 write]).
// Index space: [T].
#include "hy4_math_gaudi2.h"

__local__ bfloat128 hy4_nq_buf[24];  // up to D=3072
__local__ bfloat128 hy4_nq_w[24];    // hoisted w

void main(tensor x, tensor w, tensor y_bf16, tensor y_f8, tensor y_xsc, float eps, int want_f8)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;
    const int D = get_dim_size(x, 0);
    const int NV = D >> 7;
    const float inv_D = ink_srecip((float)D);
    const int write_bf16 = (want_f8 != 2);

    int5 wc = {0, 0, 0, 0, 0};
    for (int v = 0; v < NV; ++v) {
        hy4_nq_w[v] = v_bf16_ld_tnsr_b(wc, w, 0);
        wc[0] += 128;
    }

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);
    const float128 z128 = {0};

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        float128 sq0 = z128, sq1 = z128;
        int5 xc = {0, t, 0, 0, 0};
        if (NV >= 2) {
            #pragma loop_unroll(1)
            for (int v = 0; v < NV; v += 2) {
                const bfloat128 xb0 = v_bf16_ld_tnsr_b(xc, x, SW_L0CS); xc[0] += 128;
                const bfloat128 xb1 = v_bf16_ld_tnsr_b(xc, x, SW_L0CS); xc[0] += 128;
                hy4_nq_buf[v + 0] = xb0; hy4_nq_buf[v + 1] = xb1;
                sq0 = v_bf16_mac_acc32_b(xb0, xb0, sq0, 0);
                sq1 = v_bf16_mac_acc32_b(xb1, xb1, sq1, 0);
            }
        } else {
            const bfloat128 xb0 = v_bf16_ld_tnsr_b(xc, x, SW_L0CS);
            hy4_nq_buf[0] = xb0;
            sq0 = v_bf16_mac_acc32_b(xb0, xb0, sq0, 0);
        }
        const float64 inv_rms = m5_rsqrt64(hy4_r_sum64((sq0.v1 + sq0.v2) + (sq1.v1 + sq1.v2), c4, c2, c1) * inv_D + eps);
        bfloat128 mx0 = (bfloat128)(bf16)0.0f, mx1 = (bfloat128)(bf16)0.0f;
        int5 oc = {0, t, 0, 0, 0};
        if (NV >= 2) {
            #pragma loop_unroll(1)
            for (int v = 0; v < NV; v += 2) {
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(hy4_nq_buf[v + 0]);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(hy4_nq_buf[v + 1]);
                const bfloat128 y0 = v_convert_f32_to_bf16_all_b((float64_pair_t){f0.v1 * inv_rms, f0.v2 * inv_rms}) * hy4_nq_w[v + 0];
                const bfloat128 y1 = v_convert_f32_to_bf16_all_b((float64_pair_t){f1.v1 * inv_rms, f1.v2 * inv_rms}) * hy4_nq_w[v + 1];
                if (write_bf16) {
                    v_bf16_st_tnsr(oc, y_bf16, y0); oc[0] += 128;
                    v_bf16_st_tnsr(oc, y_bf16, y1); oc[0] += 128;
                }
                hy4_nq_buf[v + 0] = y0; hy4_nq_buf[v + 1] = y1;
                if (want_f8) {
                    mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(y0));
                    mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(y1));
                }
            }
        } else {
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(hy4_nq_buf[0]);
            const bfloat128 y0 = v_convert_f32_to_bf16_all_b((float64_pair_t){f0.v1 * inv_rms, f0.v2 * inv_rms}) * hy4_nq_w[0];
            if (write_bf16) v_bf16_st_tnsr(oc, y_bf16, y0);
            hy4_nq_buf[0] = y0;
            if (want_f8) mx0 = v_bf16_abs_b(y0);
        }
        if (want_f8) {
            const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
            const float64 mx64 = hy4_r_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
            const float64 sc_v = (mx64 + 1.0e-8f) * (1.0f / 240.0f);
            float64 inv_v = as_float64((int64)0x7ef311c3 - as_int64(sc_v));
            inv_v = inv_v * (2.0f - sc_v * inv_v);
            inv_v = inv_v * (2.0f - sc_v * inv_v);
            const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_v, inv_v});
            v_f32_st_tnsr((int5){0, t, 0, 0, 0}, y_xsc, sc_v);
            const int NP = NV >> 1;
            int5 qc = {0, t, 0, 0, 0};
            #pragma loop_unroll(1)
            for (int p = 0; p < NP; ++p) {
                v_f8_st_tnsr(qc, y_f8, v_convert_bf16_to_f8_all_b((bfloat128_pair_t){
                    hy4_nq_buf[p * 2] * inv_b, hy4_nq_buf[p * 2 + 1] * inv_b}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
                qc[0] += 256;
            }
        }
    }
}
