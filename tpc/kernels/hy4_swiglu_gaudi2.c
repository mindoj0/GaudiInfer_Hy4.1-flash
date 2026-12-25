// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Standard SwiGLU on stacked [2*N, T] ([gate; up]) -> [N, T] BF16.
// Used for Dense L0 (N=13824), Shared Experts (N=1536), DFly MLP (N=9216), DFly Logit Correction (N=3072).
// Tensors (dim 0 fastest): gu bf16 [2*N, T], out bf16 [N, T].
// Index space: [T * (N / 128)].
#include "hy4_math_gaudi2.h"

void main(tensor gu, tensor out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;
    const int N = get_dim_size(out, 0);
    const int NV = N >> 7;

    int t = start[0] / NV;
    int v = start[0] - t * NV;
    #pragma loop_unroll(1)
    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int d = v << 7;
        int5 gc = {d,     t, 0, 0, 0};
        int5 uc = {N + d, t, 0, 0, 0};
        const float64_pair_t gf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(gc, gu, SW_L0CS));
        const float64_pair_t uf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(uc, gu, SW_L0CS));
        float64_pair_t op = {hy4_swiglu64(gf.v1, uf.v1), hy4_swiglu64(gf.v2, uf.v2)};
        v_bf16_st_tnsr(gc, out, v_convert_f32_to_bf16_all_b(op));
        if (++v == NV) { v = 0; ++t; }
    }
}
