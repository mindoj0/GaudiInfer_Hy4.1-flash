// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Prefill MoE ZERO-SPILL 2-Expert Interleaved Contiguous-3KiB Weighted Combine!
//   lat_out[d, t] = sum_{j=0..15} (rw[j, t] * act_sc[0, r]) * (y_raw[d, r] * w2_sc_bf[d, e])
// Key design:
//   - For T >= 24, grid = [T]: each WI owns 1 FULL token (a0..a11 = 24 VRF regs).
//     Processes 2 experts at a time (j += 2), sweeping each expert's FULL 3 KiB row contiguously
//     (1 DRAM row open per expert!) in 4 chunks of 3 vectors (6 concurrent SW_L0CS loads + 3 scale loads = 33 <= 40 VRF regs -> 0 spills!).
//     Works with w2_sc_bf in SRAM (6 TB/s!) OR HBM.
//   - For T < 24 (decode T=1/4/8), grid = [T * 12]: 4-expert interleaved gather across 24 TPCs!
// Index space: [T] when T >= 24, or [T * 12] when T < 24.
#include "hy4_math_gaudi2.h"

void main(tensor y_raw, tensor act_sc, tensor w2_sc_bf, tensor tok_rows, tensor idx, tensor rw, tensor lat_out)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;
    const int T = get_dim_size(lat_out, 1);

    if (T >= 24) {
        const float128 z128 = {0};
        #pragma loop_unroll(1)
        for (int t = start[0]; t < end[0]; ++t) {
            float128 a0 = z128, a1 = z128, a2 = z128, a3 = z128, a4 = z128, a5 = z128;
            float128 a6 = z128, a7 = z128, a8 = z128, a9 = z128, a10 = z128, a11 = z128;

            #pragma loop_unroll(1)
            for (int j = 0; j < 16; j += 2) {
                const int5 t0 = {j + 0, t, 0, 0, 0}, t1 = {j + 1, t, 0, 0, 0};
                const int r0 = s_i32_ld_g((__global__ int*)gen_addr(t0, tok_rows));
                const int r1 = s_i32_ld_g((__global__ int*)gen_addr(t1, tok_rows));
                const int e0 = s_i32_ld_g((__global__ int*)gen_addr(t0, idx));
                const int e1 = s_i32_ld_g((__global__ int*)gen_addr(t1, idx));
                const float w0 = s_f32_ld_g((__global__ float*)gen_addr(t0, rw));
                const float w1 = s_f32_ld_g((__global__ float*)gen_addr(t1, rw));
                const float as0 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0, 0, 0, 0}, act_sc));
                const float as1 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r1, 0, 0, 0}, act_sc));
                const bf16 ws0 = (bf16)(w0 * as0);
                const bf16 ws1 = (bf16)(w1 * as1);

                int5 y0 = {0, r0, 0, 0, 0}, y1 = {0, r1, 0, 0, 0};
                int5 s0 = {0, e0, 0, 0, 0}, s1 = {0, e1, 0, 0, 0};

                #define SCAT3(AA, AB, AC) do { \
                    const bfloat128 _y0a = v_bf16_ld_tnsr_b(y0, y_raw, SW_L0CS); y0[0] += 128; \
                    const bfloat128 _y0b = v_bf16_ld_tnsr_b(y0, y_raw, SW_L0CS); y0[0] += 128; \
                    const bfloat128 _y0c = v_bf16_ld_tnsr_b(y0, y_raw, SW_L0CS); y0[0] += 128; \
                    const bfloat128 _y1a = v_bf16_ld_tnsr_b(y1, y_raw, SW_L0CS); y1[0] += 128; \
                    const bfloat128 _y1b = v_bf16_ld_tnsr_b(y1, y_raw, SW_L0CS); y1[0] += 128; \
                    const bfloat128 _y1c = v_bf16_ld_tnsr_b(y1, y_raw, SW_L0CS); y1[0] += 128; \
                    const bfloat128 _s0a = v_bf16_ld_tnsr_b(s0, w2_sc_bf, 0); s0[0] += 128; \
                    const bfloat128 _s0b = v_bf16_ld_tnsr_b(s0, w2_sc_bf, 0); s0[0] += 128; \
                    const bfloat128 _s0c = v_bf16_ld_tnsr_b(s0, w2_sc_bf, 0); s0[0] += 128; \
                    (AA) = v_bf16_mac_acc32_b(_y0a, _s0a * ws0, (AA), 0); \
                    (AB) = v_bf16_mac_acc32_b(_y0b, _s0b * ws0, (AB), 0); \
                    (AC) = v_bf16_mac_acc32_b(_y0c, _s0c * ws0, (AC), 0); \
                    const bfloat128 _s1a = v_bf16_ld_tnsr_b(s1, w2_sc_bf, 0); s1[0] += 128; \
                    const bfloat128 _s1b = v_bf16_ld_tnsr_b(s1, w2_sc_bf, 0); s1[0] += 128; \
                    const bfloat128 _s1c = v_bf16_ld_tnsr_b(s1, w2_sc_bf, 0); s1[0] += 128; \
                    (AA) = v_bf16_mac_acc32_b(_y1a, _s1a * ws1, (AA), 0); \
                    (AB) = v_bf16_mac_acc32_b(_y1b, _s1b * ws1, (AB), 0); \
                    (AC) = v_bf16_mac_acc32_b(_y1c, _s1c * ws1, (AC), 0); \
                } while (0)

                SCAT3(a0, a1, a2);
                SCAT3(a3, a4, a5);
                SCAT3(a6, a7, a8);
                SCAT3(a9, a10, a11);
                #undef SCAT3
            }

            int5 oc = {0, t, 0, 0, 0};
            v_bf16_st_tnsr(oc, lat_out, v_convert_f32_to_bf16_all_b((float64_pair_t){a0.v1,  a0.v2}));  oc[0] += 128;
            v_bf16_st_tnsr(oc, lat_out, v_convert_f32_to_bf16_all_b((float64_pair_t){a1.v1,  a1.v2}));  oc[0] += 128;
            v_bf16_st_tnsr(oc, lat_out, v_convert_f32_to_bf16_all_b((float64_pair_t){a2.v1,  a2.v2}));  oc[0] += 128;
            v_bf16_st_tnsr(oc, lat_out, v_convert_f32_to_bf16_all_b((float64_pair_t){a3.v1,  a3.v2}));  oc[0] += 128;
            v_bf16_st_tnsr(oc, lat_out, v_convert_f32_to_bf16_all_b((float64_pair_t){a4.v1,  a4.v2}));  oc[0] += 128;
            v_bf16_st_tnsr(oc, lat_out, v_convert_f32_to_bf16_all_b((float64_pair_t){a5.v1,  a5.v2}));  oc[0] += 128;
            v_bf16_st_tnsr(oc, lat_out, v_convert_f32_to_bf16_all_b((float64_pair_t){a6.v1,  a6.v2}));  oc[0] += 128;
            v_bf16_st_tnsr(oc, lat_out, v_convert_f32_to_bf16_all_b((float64_pair_t){a7.v1,  a7.v2}));  oc[0] += 128;
            v_bf16_st_tnsr(oc, lat_out, v_convert_f32_to_bf16_all_b((float64_pair_t){a8.v1,  a8.v2}));  oc[0] += 128;
            v_bf16_st_tnsr(oc, lat_out, v_convert_f32_to_bf16_all_b((float64_pair_t){a9.v1,  a9.v2}));  oc[0] += 128;
            v_bf16_st_tnsr(oc, lat_out, v_convert_f32_to_bf16_all_b((float64_pair_t){a10.v1, a10.v2})); oc[0] += 128;
            v_bf16_st_tnsr(oc, lat_out, v_convert_f32_to_bf16_all_b((float64_pair_t){a11.v1, a11.v2}));
        }
        return;
    }

    // Small T (decode T <= 8): grid = [T * 12], 4-expert interleaved gather across 24 TPCs!
    int t = start[0] / 12;
    int v = start[0] - t * 12;
    #pragma loop_unroll(1)
    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int d = v << 7;
        float128 acc = {0};

        #pragma loop_unroll(1)
        for (int j = 0; j < 16; j += 4) {
            int5 tc0 = {j + 0, t, 0, 0, 0}, tc1 = {j + 1, t, 0, 0, 0};
            int5 tc2 = {j + 2, t, 0, 0, 0}, tc3 = {j + 3, t, 0, 0, 0};
            const int r0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, tok_rows));
            const int r1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, tok_rows));
            const int r2 = s_i32_ld_g((__global__ int*)gen_addr(tc2, tok_rows));
            const int r3 = s_i32_ld_g((__global__ int*)gen_addr(tc3, tok_rows));
            const int e0 = s_i32_ld_g((__global__ int*)gen_addr(tc0, idx));
            const int e1 = s_i32_ld_g((__global__ int*)gen_addr(tc1, idx));
            const int e2 = s_i32_ld_g((__global__ int*)gen_addr(tc2, idx));
            const int e3 = s_i32_ld_g((__global__ int*)gen_addr(tc3, idx));
            const float rw0 = s_f32_ld_g((__global__ float*)gen_addr(tc0, rw));
            const float rw1 = s_f32_ld_g((__global__ float*)gen_addr(tc1, rw));
            const float rw2 = s_f32_ld_g((__global__ float*)gen_addr(tc2, rw));
            const float rw3 = s_f32_ld_g((__global__ float*)gen_addr(tc3, rw));
            const float as0 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r0, 0, 0, 0}, act_sc));
            const float as1 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r1, 0, 0, 0}, act_sc));
            const float as2 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r2, 0, 0, 0}, act_sc));
            const float as3 = s_f32_ld_g((__global__ float*)gen_addr((int5){0, r3, 0, 0, 0}, act_sc));

            const bfloat128 y0 = v_bf16_ld_tnsr_b((int5){d, r0, 0, 0, 0}, y_raw, SW_L0CS);
            const bfloat128 y1 = v_bf16_ld_tnsr_b((int5){d, r1, 0, 0, 0}, y_raw, SW_L0CS);
            const bfloat128 y2 = v_bf16_ld_tnsr_b((int5){d, r2, 0, 0, 0}, y_raw, SW_L0CS);
            const bfloat128 y3 = v_bf16_ld_tnsr_b((int5){d, r3, 0, 0, 0}, y_raw, SW_L0CS);
            const bfloat128 s0 = v_bf16_ld_tnsr_b((int5){d, e0, 0, 0, 0}, w2_sc_bf, 0);
            const bfloat128 s1 = v_bf16_ld_tnsr_b((int5){d, e1, 0, 0, 0}, w2_sc_bf, 0);
            const bfloat128 s2 = v_bf16_ld_tnsr_b((int5){d, e2, 0, 0, 0}, w2_sc_bf, 0);
            const bfloat128 s3 = v_bf16_ld_tnsr_b((int5){d, e3, 0, 0, 0}, w2_sc_bf, 0);

            acc = v_bf16_mac_acc32_b(y0, s0 * (bf16)(rw0 * as0), acc, 0);
            acc = v_bf16_mac_acc32_b(y1, s1 * (bf16)(rw1 * as1), acc, 0);
            acc = v_bf16_mac_acc32_b(y2, s2 * (bf16)(rw2 * as2), acc, 0);
            acc = v_bf16_mac_acc32_b(y3, s3 * (bf16)(rw3 * as3), acc, 0);
        }

        v_bf16_st_tnsr((int5){d, t, 0, 0, 0}, lat_out, v_convert_f32_to_bf16_all_b((float64_pair_t){acc.v1, acc.v2}));
        if (++v == 12) { v = 0; ++t; }
    }
}
