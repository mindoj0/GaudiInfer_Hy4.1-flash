// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash On-Device DFly2.1 Embedding Lookup (Card 1 HBM -> SRAM dfly_prev, 0 host round-trip!).
// Copies embed_tbl[clamp(tok_buf[tok_idx], 0, vocab - 1), 0..3071] -> out_emb[0..3071] across 24 TPCs (1 vector/TPC!).
// Tensors (dim 0 fastest):
//   tok_buf   i32  [32]
//   embed_tbl bf16 [3072, vocab]
//   out_emb   bf16 [3072]
// Scalar params: tok_idx (int), vocab_size (int).
// Index space: [24] (1 vector of 128 BF16 per TPC!).
#include "hy4_math_gaudi2.h"

void main(tensor tok_buf, tensor embed_tbl, tensor out_emb, int tok_idx, int vocab_size)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    int tok = s_i32_ld_g((__global__ int*)gen_addr((int5){tok_idx, 0, 0, 0, 0}, tok_buf));
    if (tok < 0) tok = 0;
    if (tok >= vocab_size) tok = vocab_size - 1;

    #pragma loop_unroll(1)
    for (int v = start[0]; v < end[0]; ++v) {
        const int d = v << 7;
        const bfloat128 x = v_bf16_ld_tnsr_b((int5){d, tok, 0, 0, 0}, embed_tbl, SW_L0CS);
        v_bf16_st_tnsr((int5){d, 0, 0, 0, 0}, out_emb, x);
    }
}
