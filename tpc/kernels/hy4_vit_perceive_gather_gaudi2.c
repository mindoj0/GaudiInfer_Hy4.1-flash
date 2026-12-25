// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Vision Perceive Pre-RMSNorm (eps=1e-5) + 2x2 Spatial Merge Gather [H*W, 1152] -> [H/2*W/2, 4608] BF16.
// Output row m = r*(W/2) + c holds 4 RMS-normalized 1152-d tokens in (dy=0,dx=0), (dy=0,dx=1), (dy=1,dx=0), (dy=1,dx=1) order,
// matching transposed perceive.proj0.w [4608, 4608] = Conv2d(k=2, s=2) bit-for-bit!
// Tensors (dim 0 fastest): x [1152, H*W] BF16, norm_w [1152] BF16, out [4608, M_pad] BF16.
// Scalar params: grid_h (int), grid_w (int), eps (float). Index space: [(grid_h/2) * (grid_w/2)].
#include "hy4_math_gaudi2.h"

void main(tensor x, tensor norm_w, tensor out, int grid_h, int grid_w, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    const int mh = grid_h >> 1;
    const int mw = grid_w >> 1;
    const int m_tot = mh * mw;
    int m1 = end[0];
    if (m1 > m_tot) m1 = m_tot;

    bfloat128 nw[9];
    #pragma loop_unroll(9)
    for (int k = 0; k < 9; ++k) {
        int5 c = {k * 128, 0, 0, 0, 0};
        nw[k] = v_bf16_ld_tnsr_b(c, norm_w, 0);
    }

    const float inv_d = 1.0f / 1152.0f;

    #pragma loop_unroll(1)
    for (int m = start[0]; m < m1; ++m) {
        const int r = m / mw;
        const int c = m - r * mw;
        #pragma loop_unroll(1)
        for (int sub = 0; sub < 4; ++sub) {
            const int dy = sub >> 1;
            const int dx = sub & 1;
            const int src_t = (2 * r + dy) * grid_w + (2 * c + dx);
            float64 sq = (float64)0.0f;
            #pragma loop_unroll(1)
            for (int k = 0; k < 9; ++k) {
                int5 sc = {k * 128, src_t, 0, 0, 0};
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, x, SW_L0CS));
                sq = v_f32_mac_b(xf.v1, xf.v1, v_f32_mac_b(xf.v2, xf.v2, sq));
            }
            const float64 inv = m5_rsqrt64(m5_r_sum64(sq) * inv_d + eps);
            const int dst_base = sub * 1152;
            #pragma loop_unroll(1)
            for (int k = 0; k < 9; ++k) {
                int5 sc = {k * 128, src_t, 0, 0, 0};
                int5 dc = {dst_base + k * 128, m, 0, 0, 0};
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, x, SW_L0CS));
                const bfloat128 yn = v_convert_f32_to_bf16_all_b((float64_pair_t){xf.v1 * inv, xf.v2 * inv}) * nw[k];
                v_bf16_st_tnsr(dc, out, yn);
            }
        }
    }
}
