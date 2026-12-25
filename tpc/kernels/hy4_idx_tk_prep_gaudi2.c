// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Compressed Indexer Token-Key Prep + Rolling 4-Token Tail Update + Group Stream Build.
// Stage 1 of 4x Compressed Indexer key update:
//   - Normalizes tk_raw[128, T] with token_key_norm (eps=1e-5)
//   - Writes normalized tokens into flat stream tk_stream[128, (pos0&3) + T]:
//       slots 0..(pos0&3)-1 copied from persistent tail_tk[128, 4]
//       slots (pos0&3)..(pos0&3)+T-1 filled from incoming T tokens
//   - Builds per-complete-group cos_hi/sin_hi [64, n_new_groups] using each group's FIRST token (pos % 4 == 0)
//   - Updates persistent tail_tk[128, 4] and tail_cs[64, 2] with remaining ((pos0 + T) & 3) tokens!
// Tensors (dim 0 fastest):
//   tk_raw    bf16 [128, T]
//   tk_norm   bf16 [128]
//   cos_hi    f32  [64, T]
//   sin_hi    f32  [64, T]
//   tail_tk   bf16 [128, 4]      (persistent per-layer state, updated in-place!)
//   tail_cs   f32  [64, 2]       (persistent [0]=cos_hi, [1]=sin_hi of incomplete group start)
//   tk_stream bf16 [128, S_MAX]  (output normalized stream for hy4_idx_k_pool)
//   grp_cos   f32  [64, G_MAX]   (output group-start cos_hi for each newly completed group)
//   grp_sin   f32  [64, G_MAX]   (output group-start sin_hi for each newly completed group)
// Scalar params: pos0 (int: starting sequence position of token 0), n_tok (int: valid tokens <= T), eps (1e-5f).
// Index space: [T] (100% 24-TPC parallel when aligned to 4-token group boundary; race-free serial fallback for tiny unaligned decode!).
#include "hy4_math_gaudi2.h"

void main(tensor tk_raw, tensor tk_norm, tensor cos_hi, tensor sin_hi,
          tensor tail_tk, tensor tail_cs, tensor tk_stream, tensor grp_cos, tensor grp_sin,
          int pos0, int n_tok, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    const int rem_in = pos0 & 3;
    const int tot = rem_in + n_tok;
    const int n_grp = tot >> 2;
    const int rem_out = tot & 3;

    int5 nc = {0, 0, 0, 0, 0};
    const bfloat128 nw = v_bf16_ld_tnsr_b(nc, tk_norm, 0);

    // Fast 24-TPC parallel path: exact 4-token group alignment (all aligned prefill chunks: rem_in==0 && rem_out==0!)
    if (rem_in == 0 && rem_out == 0) {
        int t1 = end[0];
        if (t1 > n_tok) t1 = n_tok;
        #pragma loop_unroll(1)
        for (int t = start[0]; t < t1; ++t) {
            int5 rc = {0, t, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc, tk_raw, SW_L0CS));
            const float64 sq = v_f32_mac_b(xf.v1, xf.v1, xf.v2 * xf.v2);
            const float64 inv = m5_rsqrt64(m5_r_sum64(sq) * (1.0f / 128.0f) + eps);
            const bfloat128 kn = v_convert_f32_to_bf16_all_b((float64_pair_t){xf.v1 * inv, xf.v2 * inv}) * nw;
            v_bf16_st_tnsr(rc, tk_stream, kn);
            if ((t & 3) == 0) {
                int5 gc = {0, t >> 2, 0, 0, 0};
                v_f32_st_tnsr(gc, grp_cos, v_f32_ld_tnsr_b(rc, cos_hi, SW_L0CS));
                v_f32_st_tnsr(gc, grp_sin, v_f32_ld_tnsr_b(rc, sin_hi, SW_L0CS));
            }
        }
        return;
    }

    // Unaligned tail path (decode T<=8 or odd-offset chunk): single-TPC race-free rolling tail update
    if (start[0] != 0) return;

    for (int j = 0; j < rem_in; ++j) {
        int5 sc = {0, j, 0, 0, 0};
        v_bf16_st_tnsr(sc, tk_stream, v_bf16_ld_tnsr_b(sc, tail_tk, 0));
    }

    if (rem_in > 0 && n_grp > 0) {
        int5 c0 = {0, 0, 0, 0, 0}, c1 = {0, 1, 0, 0, 0};
        v_f32_st_tnsr(c0, grp_cos, v_f32_ld_tnsr_b(c0, tail_cs, 0));
        v_f32_st_tnsr(c0, grp_sin, v_f32_ld_tnsr_b(c1, tail_cs, 0));
    }

    #pragma loop_unroll(1)
    for (int t = 0; t < n_tok; ++t) {
        int5 rc = {0, t, 0, 0, 0};
        const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc, tk_raw, SW_L0CS));
        const float64 sq = v_f32_mac_b(xf.v1, xf.v1, xf.v2 * xf.v2);
        const float64 inv = m5_rsqrt64(m5_r_sum64(sq) * (1.0f / 128.0f) + eps);
        const bfloat128 kn = v_convert_f32_to_bf16_all_b((float64_pair_t){xf.v1 * inv, xf.v2 * inv}) * nw;
        const int s_idx = rem_in + t;
        int5 dc = {0, s_idx, 0, 0, 0};
        v_bf16_st_tnsr(dc, tk_stream, kn);

        if ((s_idx & 3) == 0) {
            const int g = s_idx >> 2;
            if (g < n_grp) {
                int5 gc = {0, g, 0, 0, 0};
                v_f32_st_tnsr(gc, grp_cos, v_f32_ld_tnsr_b(rc, cos_hi, SW_L0CS));
                v_f32_st_tnsr(gc, grp_sin, v_f32_ld_tnsr_b(rc, sin_hi, SW_L0CS));
            } else {
                int5 t0 = {0, 0, 0, 0, 0}, t1 = {0, 1, 0, 0, 0};
                v_f32_st_tnsr(t0, tail_cs, v_f32_ld_tnsr_b(rc, cos_hi, SW_L0CS));
                v_f32_st_tnsr(t1, tail_cs, v_f32_ld_tnsr_b(rc, sin_hi, SW_L0CS));
            }
        }
    }

    for (int j = 0; j < rem_out; ++j) {
        int5 sc = {0, (n_grp << 2) + j, 0, 0, 0};
        int5 dc = {0, j, 0, 0, 0};
        v_bf16_st_tnsr(dc, tail_tk, v_bf16_ld_tnsr_b(sc, tk_stream, 0));
    }
}
