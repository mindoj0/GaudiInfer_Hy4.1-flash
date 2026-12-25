// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Compressed Indexer Q RoPE (trailing 64 of 128) + Head Weight Scaling.
// Exact match to HYV4FlashIndexer:
//   iq[0..63] unchanged, iq[64..127] = interleaved GLM RoPE(iq[64..127], cos_hi, sin_hi)
//   iw_f32[h, t] = float32(iw_bf16[h, t]) * (16^-0.5 * 128^-0.5)
// Tensors (dim 0 fastest):
//   iq      bf16 [128, 16, T]  (updated in-place!)
//   iw_bf16 bf16 [16, T]
//   cos_hi  f32  [64, T]       (lanes 0..31 = 1.0f, lanes 32..63 = cos)
//   sin_hi  f32  [64, T]       (lanes 0..31 = 0.0f, lanes 32..63 = sin)
//   iw_f32  f32  [16, T]
// Index space: [T * 16] (16 TPCs at T=1, 24 TPCs at T>=2!).
#include "hy4_math_gaudi2.h"

void main(tensor iq, tensor iw_bf16, tensor cos_hi, tensor sin_hi, tensor iw_f32)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;
    const float iw_scale = 0.02209708691207961f;  // 16^-0.5 * 128^-0.5 = 1 / (4 * sqrt(128))

    int prev_t = -1;
    float64 cv = 0.0f, sv = 0.0f;
    #pragma loop_unroll(1)
    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int t = wi >> 4;
        const int h = wi & 15;
        if (t != prev_t) {
            prev_t = t;
            int5 cc = {0, t, 0, 0, 0};
            cv = v_f32_ld_tnsr_b(cc, cos_hi, 0);
            sv = v_f32_ld_tnsr_b(cc, sin_hi, 0);
        }
        int5 qc = {0, h, t, 0, 0};
        const float64_pair_t qf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(qc, iq, SW_L0CS));
        float64_pair_t rot = {qf.v1 * cv - qf.v2 * sv, qf.v2 * cv + qf.v1 * sv};
        v_bf16_st_tnsr(qc, iq, v_convert_f32_to_bf16_all_b(rot));

        if (h == 0) {
            int5 wc = {0, t, 0, 0, 0};
            const bfloat128 wb = v_bf16_ld_tnsr_partial_b(wc, iw_bf16, 15, 0, SW_L0CS);
            const float64_pair_t wf = m5_bf16_to_f32_linear(wb);
            v_f32_st_tnsr(wc, iw_f32, wf.v1 * (float64)iw_scale);
        }
    }
}
