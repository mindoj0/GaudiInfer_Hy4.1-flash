// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash PP-2 Boundary Group-256 INT8 -> BF16 Dequantizer (Card 1 Stage Entry).
// Uses verified Gaudi2 SW_LINEAR i8->bf16 unpack.
// Tensors (dim 0 fastest):
//   pp_i8  i8   [12288, T]
//   pp_sc  f32  [48, T]
//   x_out  bf16 [12288, T]
// Index space: [48 * T].
#include "hy4_math_gaudi2.h"

void main(tensor pp_i8, tensor pp_sc, tensor x_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    int t = start[0] / 48;
    int g = start[0] - t * 48;

    #pragma loop_unroll(1)
    for (int wi = start[0]; wi < end[0]; ++wi) {
        int5 sc = {g, t, 0, 0, 0};
        const float64 sc_v = (float64)s_f32_ld_g((__global__ float*)gen_addr(sc, pp_sc));

        const int d0 = g << 8;
        int5 c0 = {d0,       t, 0, 0, 0};
        int5 c1 = {d0 + 128, t, 0, 0, 0};
        const char256 q = v_i8_ld_tnsr_b(c0, pp_i8, SW_L0CS);
        const bfloat128_pair_t bp = v_convert_i8_to_bf16_all_b(q, 0);
        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(bp.v1);
        const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(bp.v2);
        v_bf16_st_tnsr(c0, x_out, v_convert_f32_to_bf16_all_b((float64_pair_t){f0.v1 * sc_v, f0.v2 * sc_v}));
        v_bf16_st_tnsr(c1, x_out, v_convert_f32_to_bf16_all_b((float64_pair_t){f1.v1 * sc_v, f1.v2 * sc_v}));

        if (++g == 48) { g = 0; ++t; }
    }
}
