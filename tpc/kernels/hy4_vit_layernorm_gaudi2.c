// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Vision Tower LayerNorm over D=1152 (9 x 128 BF16, F32 mean/var).
// Tensors (dim 0 fastest): x [1152, N] BF16, w [1152] BF16, b [1152] BF16, y [1152, N] BF16.
// Scalar params: eps (float). Index space: [N].
#include "hy4_math_gaudi2.h"

void main(tensor x, tensor w, tensor b, tensor y, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    bfloat128 nw[9], nb[9];
    #pragma loop_unroll(9)
    for (int k = 0; k < 9; ++k) {
        int5 c = {k * 128, 0, 0, 0, 0};
        nw[k] = v_bf16_ld_tnsr_b(c, w, 0);
        nb[k] = v_bf16_ld_tnsr_b(c, b, 0);
    }

    const float inv_d = 1.0f / 1152.0f;

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        float64 sum_v = (float64)0.0f;
        float64 sq_v  = (float64)0.0f;
        #pragma loop_unroll(1)
        for (int k = 0; k < 9; ++k) {
            int5 rc = {k * 128, t, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc, x, SW_L0CS));
            sum_v = sum_v + xf.v1 + xf.v2;
            sq_v  = v_f32_mac_b(xf.v1, xf.v1, v_f32_mac_b(xf.v2, xf.v2, sq_v));
        }
        const float64 mean = m5_r_sum64(sum_v) * inv_d;
        // Two-pass variance for exact F32 numerical stability (no catastrophic cancellation!)
        float64 var_v = (float64)0.0f;
        #pragma loop_unroll(1)
        for (int k = 0; k < 9; ++k) {
            int5 rc = {k * 128, t, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc, x, SW_L0CS));
            const float64 d1 = xf.v1 - mean;
            const float64 d2 = xf.v2 - mean;
            var_v = v_f32_mac_b(d1, d1, v_f32_mac_b(d2, d2, var_v));
        }
        const float64 inv = m5_rsqrt64(m5_r_sum64(var_v) * inv_d + eps);
        #pragma loop_unroll(1)
        for (int k = 0; k < 9; ++k) {
            int5 rc = {k * 128, t, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc, x, SW_L0CS));
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(nw[k]);
            const float64_pair_t bf = v_convert_bf16_to_f32_all_b(nb[k]);
            float64_pair_t yf;
            yf.v1 = v_f32_mac_b((xf.v1 - mean) * inv, wf.v1, bf.v1);
            yf.v2 = v_f32_mac_b((xf.v2 - mean) * inv, wf.v2, bf.v2);
            v_bf16_st_tnsr(rc, y, v_convert_f32_to_bf16_all_b(yf));
        }
    }
}
