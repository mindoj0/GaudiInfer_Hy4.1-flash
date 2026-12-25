// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash DFly2.1 MTP fuse012 update:
//   blocks[d, 0] += gates[d, 0] * fused[d]
//   blocks[d, 1] += gates[d, 1] * fused[d]
//   blocks[d, 2] += gates[d, 2] * fused[d]
// Tensors (dim 0 fastest): fused bf16 [3072], gates bf16 [3072, 3], blocks bf16 [3072, 7] (in-place!).
// Index space: [24] (24 vectors of 128 BF16).
#include "hy4_math_gaudi2.h"

void main(tensor fused, tensor gates, tensor blocks)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    #pragma loop_unroll(1)
    for (int v = start[0]; v < end[0]; ++v) {
        const int d = v << 7;
        int5 fc = {d, 0, 0, 0, 0};
        const float64_pair_t ff = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(fc, fused, SW_L0CS));
        for (int s = 0; s < 3; ++s) {
            int5 sc = {d, s, 0, 0, 0};
            const float64_pair_t gf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, gates, 0));
            const float64_pair_t bf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, blocks, SW_L0CS));
            float64_pair_t yf = {v_f32_mac_b(gf.v1, ff.v1, bf.v1), v_f32_mac_b(gf.v2, ff.v2, bf.v2)};
            v_bf16_st_tnsr(sc, blocks, v_convert_f32_to_bf16_all_b(yf));
        }
    }
}
