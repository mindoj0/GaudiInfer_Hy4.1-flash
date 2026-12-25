// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash ULTRA-FAST Dynamic Row BF16 -> FP8_143 Quantizer (1-cycle HW FP8 pack, 2-way pipelined!).
// Tensors (dim 0 fastest): x bf16 [D, T], out_f8 f8 [D, T], out_sc f32 [1, T].
// Index space: [T].
#include "hy4_math_gaudi2.h"

__local__ bfloat128 hy4_qf8_buf[24];  // up to D=3072

void main(tensor x, tensor out_f8, tensor out_sc)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;
    const int D = get_dim_size(x, 0);
    const int NV = D >> 7;
    const int NP = NV >> 1;

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        bfloat128 mx0 = (bfloat128)(bf16)0.0f, mx1 = (bfloat128)(bf16)0.0f;
        int5 xc = {0, t, 0, 0, 0};
        #pragma loop_unroll(1)
        for (int v = 0; v < NV; v += 2) {
            const bfloat128 xb0 = v_bf16_ld_tnsr_b(xc, x, SW_L0CS); xc[0] += 128;
            const bfloat128 xb1 = v_bf16_ld_tnsr_b(xc, x, SW_L0CS); xc[0] += 128;
            hy4_qf8_buf[v + 0] = xb0; hy4_qf8_buf[v + 1] = xb1;
            mx0 = v_bf16_max_b(mx0, v_bf16_abs_b(xb0));
            mx1 = v_bf16_max_b(mx1, v_bf16_abs_b(xb1));
        }
        const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(v_bf16_max_b(mx0, mx1));
        const float64 mx64 = hy4_r_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1);
        const float64 sc_v = (mx64 + 1.0e-8f) * (1.0f / 240.0f);
        float64 inv_v = as_float64((int64)0x7ef311c3 - as_int64(sc_v));
        inv_v = inv_v * (2.0f - sc_v * inv_v);
        inv_v = inv_v * (2.0f - sc_v * inv_v);
        const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_v, inv_v});
        v_f32_st_tnsr((int5){0, t, 0, 0, 0}, out_sc, sc_v);
        int5 qc = {0, t, 0, 0, 0};
        #pragma loop_unroll(2)
        for (int p = 0; p < NP; ++p) {
            v_f8_st_tnsr(qc, out_f8, v_convert_bf16_to_f8_all_b((bfloat128_pair_t){
                hy4_qf8_buf[p * 2] * inv_b, hy4_qf8_buf[p * 2 + 1] * inv_b}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            qc[0] += 256;
        }
    }
}
