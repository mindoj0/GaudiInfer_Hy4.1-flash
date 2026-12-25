// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash DFly2.1 Logit-Correction Slot Scale + Confidence Head:
//   low[0..127] = bf16(low[0..127] * slot_scale[step])  (updated in-place!)
//   conf_out[0] = dot(cat(slot_hidden[0..3071], low[0..127]), conf_w[0..3199]) + conf_b[0]
// Tensors (dim 0 fastest):
//   low         bf16 [128]   (in-place!)
//   slot_scale  f32  [7]
//   slot_hidden bf16 [3072]
//   conf_w      bf16 [3200]
//   conf_b      bf16 [1]
//   conf_out    f32  [64]    (lane 0 = conf_logit)
// Scalar param: step (int: 0..6). Index space: [1].
#include "hy4_math_gaudi2.h"

void main(tensor low, tensor slot_scale, tensor slot_hidden, tensor conf_w, tensor conf_b, tensor conf_out, int step)
{
    if (get_index_space_offset()[0] != 0) return;

    int5 sc = {step, 0, 0, 0, 0};
    const float64 sv = (float64)s_f32_ld_g((__global__ float*)gen_addr(sc, slot_scale));
    int5 c0 = {0, 0, 0, 0, 0};
    const float64_pair_t lf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, low, SW_L0CS));
    const bfloat128 low_sc = v_convert_f32_to_bf16_all_b((float64_pair_t){lf.v1 * sv, lf.v2 * sv});
    v_bf16_st_tnsr(c0, low, low_sc);

    // Confidence head dot product over 3072 (slot_hidden) + 128 (low_sc) = 3200 BF16
    float64 acc = 0.0f;
    #pragma loop_unroll(1)
    for (int v = 0; v < 24; ++v) {
        int5 hc = {v << 7, 0, 0, 0, 0};
        const float64_pair_t hf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, slot_hidden, SW_L0CS));
        const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, conf_w, 0));
        acc = v_f32_mac_b(hf.v1, wf.v1, v_f32_mac_b(hf.v2, wf.v2, acc));
    }
    int5 lw = {3072, 0, 0, 0, 0};
    const float64_pair_t ls = v_convert_bf16_to_f32_all_b(low_sc);
    const float64_pair_t lwf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(lw, conf_w, 0));
    acc = v_f32_mac_b(ls.v1, lwf.v1, v_f32_mac_b(ls.v2, lwf.v2, acc));

    const float64_pair_t bf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_partial_b(c0, conf_b, 0, 0, 0));
    const float64 bias_v = v_f32_mov_dual_group_all_b(v_f32_shuffle_b(bf.v1, (uchar256)0x80, 0, bf.v1),
                                                      0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    v_f32_st_tnsr_partial((int5){step, 0, 0, 0, 0}, conf_out, m5_r_sum64(acc) + bias_v, 0, 0);
}
