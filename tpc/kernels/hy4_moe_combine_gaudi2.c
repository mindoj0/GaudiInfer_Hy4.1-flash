// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Decode MoE Combine: lat_out[d, t] = sum_{j=0..15} rw[j, t] * float32(ys[d, j, t]).
// Tensors (dim 0 fastest): ys bf16 [1536, 16, T], rw f32 [16, T], lat_out bf16 [1536, T].
// Index space: [T * 12] (12 vectors of 128 bf16 per token).
#include "hy4_math_gaudi2.h"

void main(tensor ys, tensor rw, tensor lat_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    int t = start[0] / 12;
    int v = start[0] - t * 12;
    #pragma loop_unroll(1)
    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int d = v << 7;
        float64 a0 = 0.0f, a1 = 0.0f;
        #pragma loop_unroll(1)
        for (int j = 0; j < 16; ++j) {
            int5 wc = {j, t, 0, 0, 0};
            const float64 w = (float64)s_f32_ld_g((__global__ float*)gen_addr(wc, rw));
            int5 yc = {d, j, t, 0, 0};
            const float64_pair_t yf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, ys, SW_L0CS));
            a0 = v_f32_mac_b(yf.v1, w, a0);
            a1 = v_f32_mac_b(yf.v2, w, a1);
        }
        int5 oc = {d, t, 0, 0, 0};
        v_bf16_st_tnsr(oc, lat_out, v_convert_f32_to_bf16_all_b((float64_pair_t){a0, a1}));
        if (++v == 12) { v = 0; ++t; }
    }
}
