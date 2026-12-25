// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Vision Tower QKV Bias Add + Block-Major Unpack for Contiguous Flash-Attention batch_gemm!
//   qkv  [3456, TB] BF16 (TB in {256, 1024})
//   bias [3456]     BF16
//   Q    [72, 256, 16, TB/256] BF16  (each dim3=qb is contiguous [16, 256, 72] for vit_qk_256x*)
//   K, V [72, TB,  16]         BF16  (contiguous [16, TB, 72] for vit_qk_256xTB / vit_pv_256xTB)
// Index space: [16] (1 TPC per head h -> 256*72*2 = 144*256B -> 100% cache-line exclusive!).
// Scalar params: n_valid (int: valid tokens inside this TB chunk, 0..TB; tail rows zeroed).
#include "hy4_math_gaudi2.h"

void main(tensor qkv, tensor bias, tensor Q, tensor K, tensor V, int n_valid)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    const int TB = get_dim_size(K, 1);
    const bfloat128 zb = (bfloat128)0.0bf;

    #pragma loop_unroll(1)
    for (int h = start[0]; h < end[0]; ++h) {
        const int off_q = h * 72;
        const int off_k = 1152 + h * 72;
        const int off_v = 2304 + h * 72;
        int5 bqc = {off_q, 0, 0, 0, 0};
        int5 bkc = {off_k, 0, 0, 0, 0};
        int5 bvc = {off_v, 0, 0, 0, 0};
        const float64_pair_t bq = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_partial_b(bqc, bias, 71, 0, 0));
        const float64_pair_t bk = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_partial_b(bkc, bias, 71, 0, 0));
        const float64_pair_t bv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_partial_b(bvc, bias, 71, 0, 0));

        #pragma loop_unroll(1)
        for (int n = 0; n < n_valid; ++n) {
            int5 sq = {off_q, n, 0, 0, 0};
            int5 sk = {off_k, n, 0, 0, 0};
            int5 sv = {off_v, n, 0, 0, 0};
            int5 dqc = {0, n & 255, h, n >> 8, 0};
            int5 dkvc = {0, n, h, 0, 0};
            const float64_pair_t qf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_partial_b(sq, qkv, 71, 0, SW_L0CS));
            const float64_pair_t kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_partial_b(sk, qkv, 71, 0, SW_L0CS));
            const float64_pair_t vf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_partial_b(sv, qkv, 71, 0, SW_L0CS));
            v_bf16_st_tnsr_partial(dqc,  Q, v_convert_f32_to_bf16_all_b((float64_pair_t){qf.v1 + bq.v1, qf.v2 + bq.v2}), 71, 0);
            v_bf16_st_tnsr_partial(dkvc, K, v_convert_f32_to_bf16_all_b((float64_pair_t){kf.v1 + bk.v1, kf.v2 + bk.v2}), 71, 0);
            v_bf16_st_tnsr_partial(dkvc, V, v_convert_f32_to_bf16_all_b((float64_pair_t){vf.v1 + bv.v1, vf.v2 + bv.v2}), 71, 0);
        }
        for (int n = n_valid; n < TB; ++n) {
            int5 dqc = {0, n & 255, h, n >> 8, 0};
            int5 dkvc = {0, n, h, 0, 0};
            v_bf16_st_tnsr_partial(dqc,  Q, zb, 71, 0);
            v_bf16_st_tnsr_partial(dkvc, K, zb, 71, 0);
            v_bf16_st_tnsr_partial(dkvc, V, zb, 71, 0);
        }
    }
}
