// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash DFly2.1 Concatenated Dual-RMSNorm:
//   out[0..3071]    = rmsnorm(a[0..3071], wa[0..3071], eps)
//   out[3072..6143] = rmsnorm(b[0..3071], wb[0..3071], eps)
// Used for BOTH mtp_fusion (a=anchor_emb, b=target_h) AND logit_correction (a=slot_hidden, b=prev_emb)!
// Tensors (dim 0 fastest): a bf16 [3072], b bf16 [3072], wa bf16 [3072], wb bf16 [3072], out bf16 [6144].
// Scalar param: eps (1e-5f). Index space: [2] (tid=0 does a->[0..3071], tid=1 does b->[3072..6143]!).
#include "hy4_math_gaudi2.h"

__local__ bfloat128 hy4_dcn_buf[24];

void main(tensor a, tensor b, tensor wa, tensor wb, tensor out, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    for (int side = start[0]; side < end[0]; ++side) {
        float64 sq = 0.0f;
        #pragma loop_unroll(1)
        for (int v = 0; v < 24; ++v) {
            int5 c = {v << 7, 0, 0, 0, 0};
            const bfloat128 xb = (side == 0) ? v_bf16_ld_tnsr_b(c, a, SW_L0CS) : v_bf16_ld_tnsr_b(c, b, SW_L0CS);
            hy4_dcn_buf[v] = xb;
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb);
            sq = v_f32_mac_b(xf.v1, xf.v1, v_f32_mac_b(xf.v2, xf.v2, sq));
        }
        const float64 inv = m5_rsqrt64(m5_r_sum64(sq) * (1.0f / 3072.0f) + eps);
        const int off = side * 3072;
        #pragma loop_unroll(1)
        for (int v = 0; v < 24; ++v) {
            int5 wc = {v << 7, 0, 0, 0, 0};
            int5 oc = {off + (v << 7), 0, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(hy4_dcn_buf[v]);
            const bfloat128 wv = (side == 0) ? v_bf16_ld_tnsr_b(wc, wa, 0) : v_bf16_ld_tnsr_b(wc, wb, 0);
            const bfloat128 y = v_convert_f32_to_bf16_all_b((float64_pair_t){xf.v1 * inv, xf.v2 * inv}) * wv;
            v_bf16_st_tnsr(oc, out, y);
        }
    }
}
