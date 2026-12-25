// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash On-Device Sparse Indexer Tail Rollback (eliminates 2x synchronous scatter PDMA round-trips!).
// Copies:
//   dst_tk[0..127, 0..new_rem-1] = src_v8[0..127, stream_off..stream_off+new_rem-1]
//   dst_cs[0..63,  0..1]         = cs_src[0..63,  0..1]
// Tensors (dim 0 fastest):
//   src_v8 bf16 [128, 12]
//   cs_src f32  [64, 2]
//   dst_tk bf16 [128, 4]
//   dst_cs f32  [64, 2]
// Scalar params: stream_off (int), new_rem (int: 1..3).
// Index space: [1].
#include "hy4_math_gaudi2.h"

void main(tensor src_v8, tensor cs_src, tensor dst_tk, tensor dst_cs, int stream_off, int new_rem)
{
    if (get_index_space_offset()[0] != 0) return;

    #pragma loop_unroll(1)
    for (int r = 0; r < new_rem; ++r) {
        const bfloat128 tk = v_bf16_ld_tnsr_b((int5){0, stream_off + r, 0, 0, 0}, src_v8, SW_L0CS);
        v_bf16_st_tnsr((int5){0, r, 0, 0, 0}, dst_tk, tk);
    }
    const float64 c0 = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, cs_src, SW_L0CS);
    const float64 c1 = v_f32_ld_tnsr_b((int5){0, 1, 0, 0, 0}, cs_src, SW_L0CS);
    v_f32_st_tnsr((int5){0, 0, 0, 0, 0}, dst_cs, c0);
    v_f32_st_tnsr((int5){0, 1, 0, 0, 0}, dst_cs, c1);
}
