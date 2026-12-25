// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash MLA KV Commit: kv_a_layernorm(kv_raw[0..511]) + F32 Interleaved GLM RoPE(kv_raw[512..575])
// -> write [576] BF16 directly into kv_cache (linear at pos[t] for Sparse, ring pos[t]&1023 for SWA).
// Paired 2 consecutive tokens per work item (2*1152B = 9*256B) -> 100% 256B cache-line exclusive!
// Scalar params: eps (1e-5f), is_swa (int: 1 => slot = pos & 1023, 0 => slot = pos), n_tok (int: valid tokens <= T).
// Index space: [(T + 1) / 2] (each work item processes t = 2*wi and 2*wi+1 if < n_tok).
#include "hy4_math_gaudi2.h"

void main(tensor kv_raw, tensor kv_norm, tensor cos_lo, tensor sin_lo,
          tensor pos, tensor kv_cache, tensor kv_c_fast, float eps, int is_swa, int n_tok)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    int5 w0 = {0, 0, 0, 0, 0}, w1 = {128, 0, 0, 0, 0}, w2 = {256, 0, 0, 0, 0}, w3 = {384, 0, 0, 0, 0};
    const bfloat128 nw0 = v_bf16_ld_tnsr_b(w0, kv_norm, 0);
    const bfloat128 nw1 = v_bf16_ld_tnsr_b(w1, kv_norm, 0);
    const bfloat128 nw2 = v_bf16_ld_tnsr_b(w2, kv_norm, 0);
    const bfloat128 nw3 = v_bf16_ld_tnsr_b(w3, kv_norm, 0);

    #pragma loop_unroll(1)
    for (int wi = start[0]; wi < end[0]; ++wi) {
        for (int sub = 0; sub < 2; ++sub) {
            const int t = (wi << 1) + sub;
            if (t >= n_tok) break;
            int5 pc = {t, 0, 0, 0, 0};
            const int p = s_i32_ld_g((__global__ int*)gen_addr(pc, pos));
            const int slot = is_swa ? (p & 2047) : p;

            int5 c0 = {0,   t, 0, 0, 0}, c1 = {128, t, 0, 0, 0};
            int5 c2 = {256, t, 0, 0, 0}, c3 = {384, t, 0, 0, 0};
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, kv_raw, SW_L0CS));
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, kv_raw, SW_L0CS));
            const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c2, kv_raw, SW_L0CS));
            const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c3, kv_raw, SW_L0CS));

            float64 sq = v_f32_mac_b(f0.v1, f0.v1, f0.v2 * f0.v2);
            sq = v_f32_mac_b(f1.v1, f1.v1, v_f32_mac_b(f1.v2, f1.v2, sq));
            sq = v_f32_mac_b(f2.v1, f2.v1, v_f32_mac_b(f2.v2, f2.v2, sq));
            sq = v_f32_mac_b(f3.v1, f3.v1, v_f32_mac_b(f3.v2, f3.v2, sq));
            const float64 inv = m5_rsqrt64(m5_r_sum64(sq) * (1.0f / 512.0f) + eps);

            int5 o0 = {0,   slot, 0, 0, 0}, o1 = {128, slot, 0, 0, 0};
            int5 o2 = {256, slot, 0, 0, 0}, o3 = {384, slot, 0, 0, 0};
            const bfloat128 y0 = v_convert_f32_to_bf16_all_b((float64_pair_t){f0.v1 * inv, f0.v2 * inv}) * nw0;
            const bfloat128 y1 = v_convert_f32_to_bf16_all_b((float64_pair_t){f1.v1 * inv, f1.v2 * inv}) * nw1;
            const bfloat128 y2 = v_convert_f32_to_bf16_all_b((float64_pair_t){f2.v1 * inv, f2.v2 * inv}) * nw2;
            const bfloat128 y3 = v_convert_f32_to_bf16_all_b((float64_pair_t){f3.v1 * inv, f3.v2 * inv}) * nw3;
            v_bf16_st_tnsr(o0, kv_cache, y0);
            v_bf16_st_tnsr(o1, kv_cache, y1);
            v_bf16_st_tnsr(o2, kv_cache, y2);
            v_bf16_st_tnsr(o3, kv_cache, y3);
            if (is_swa || p < 2048) {
                v_bf16_st_tnsr(o0, kv_c_fast, y0);
                v_bf16_st_tnsr(o1, kv_c_fast, y1);
                v_bf16_st_tnsr(o2, kv_c_fast, y2);
                v_bf16_st_tnsr(o3, kv_c_fast, y3);
            }

            int5 rc = {512, t, 0, 0, 0};
            int5 cc = {0,   t, 0, 0, 0};
            const float64_pair_t kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_partial_b(rc, kv_raw, 63, 0, SW_L0CS));
            const float64 cv = v_f32_ld_tnsr_b(cc, cos_lo, 0);
            const float64 sv = v_f32_ld_tnsr_b(cc, sin_lo, 0);
            float64_pair_t kr = {kf.v1 * cv - kf.v2 * sv, kf.v2 * cv + kf.v1 * sv};
            int5 okr = {512, slot, 0, 0, 0};
            v_bf16_st_tnsr_partial(okr, kv_cache, v_convert_f32_to_bf16_all_b(kr), 63, 0);
        }
    }
}
