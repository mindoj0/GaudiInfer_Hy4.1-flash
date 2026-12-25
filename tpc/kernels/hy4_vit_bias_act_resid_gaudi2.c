// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Vision Tower Fused Bias + Optional Exact GELU (erf) + Optional Residual Add.
// Supports any D (1152, 4304, 4608, 3072) including non-128-multiple tails (e.g. 4304 = 33*128 + 80)!
// Tensors (dim 0 fastest): x [D, N] BF16, bias [D] BF16, resid [D, N] BF16, y [D, N] BF16.
// Scalar params: do_gelu (int: 1 => exact 0.5*v*(1+erf(v/sqrt(2)))), do_resid (int: 1 => + resid).
// Index space: [N] (100% cache-line exclusive per token when D is multiple of 16? Wait: for D=4304,
//   4304*2 = 8608B = 33*256B + 160B -> pair 8 tokens = 8*8608B = 269*256B for exact 256B alignment!).
// To guarantee 100% cache-line exclusivity even for D=4304, index space is [(N + 7) / 8], each WI owns 8 rows!
#include "hy4_math_gaudi2.h"

static inline float64 hy4_vit_gelu_exact(float64 x)
{
    const float64 z  = x * 0.7071067811865475f;
    const float64 az = v_f32_abs_b(z);
    const float64 t  = ink_recip(1.0f + 0.3275911f * az);
    float64 poly = 1.061405429f;
    poly = v_f32_mac_b(poly, t, -1.453152027f);
    poly = v_f32_mac_b(poly, t,  1.421413741f);
    poly = v_f32_mac_b(poly, t, -0.284496736f);
    poly = v_f32_mac_b(poly, t,  0.254829592f);
    const float64 erfc_az = (poly * t) * ink_exp(-(az * az));
    const float64 erf_z = v_f32_sel_less_f32_b(z, 0.0f, erfc_az - 1.0f, 1.0f - erfc_az);
    return (0.5f * x) * (1.0f + erf_z);
}

void main(tensor x, tensor bias, tensor resid, tensor y, int do_gelu, int do_resid)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    const int D = get_dim_size(x, 0);
    const int N = get_dim_size(x, 1);
    const int D_full = D & ~127;
    const int D_rem  = D - D_full;

    int t0 = start[0] << 3;
    int t1 = end[0] << 3;
    if (t1 > N) t1 = N;

    #pragma loop_unroll(1)
    for (int t = t0; t < t1; ++t) {
        #pragma loop_unroll(1)
        for (int d = 0; d < D_full; d += 128) {
            int5 rc = {d, t, 0, 0, 0};
            int5 bc = {d, 0, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc, x, SW_L0CS));
            const float64_pair_t bf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc, bias, 0));
            float64_pair_t vf = {xf.v1 + bf.v1, xf.v2 + bf.v2};
            if (do_gelu) {
                vf.v1 = hy4_vit_gelu_exact(vf.v1);
                vf.v2 = hy4_vit_gelu_exact(vf.v2);
            }
            if (do_resid) {
                const float64_pair_t rf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc, resid, SW_L0CS));
                vf.v1 = vf.v1 + rf.v1;
                vf.v2 = vf.v2 + rf.v2;
            }
            v_bf16_st_tnsr(rc, y, v_convert_f32_to_bf16_all_b(vf));
        }
        if (D_rem > 0) {
            int5 rc = {D_full, t, 0, 0, 0};
            int5 bc = {D_full, 0, 0, 0, 0};
            const int lim = D_rem - 1;
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_partial_b(rc, x, lim, 0, SW_L0CS));
            const float64_pair_t bf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_partial_b(bc, bias, lim, 0, 0));
            float64_pair_t vf = {xf.v1 + bf.v1, xf.v2 + bf.v2};
            if (do_gelu) {
                vf.v1 = hy4_vit_gelu_exact(vf.v1);
                vf.v2 = hy4_vit_gelu_exact(vf.v2);
            }
            if (do_resid) {
                const float64_pair_t rf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_partial_b(rc, resid, lim, 0, SW_L0CS));
                vf.v1 = vf.v1 + rf.v1;
                vf.v2 = vf.v2 + rf.v2;
            }
            v_bf16_st_tnsr_partial(rc, y, v_convert_f32_to_bf16_all_b(vf), lim, 0);
        }
    }
}
