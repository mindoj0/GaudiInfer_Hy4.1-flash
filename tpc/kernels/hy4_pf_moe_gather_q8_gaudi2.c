// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Prefill MoE ULTRA-FAST Token-Outer FP8 Scatter-Gather (L=1536, 4-group expert pipelining!).
// Reads each token's lat_in_f8[1536, t] + lat_in_sc[t] EXACTLY ONCE (16x fewer HBM reads, ZERO random read stalls!),
// scatters the 6 FP8 vectors directly from registers to tok_rows[0..15, t] falling in [r_beg, r_end),
// and zeroes ONLY the ~5 experts/TPC MME-pad tail rows [eoff[e]+cnt[e] .. eoff[e+1])!
// Tensors (dim 0 fastest):
//   lat_in_f8 f8  [1536, T]
//   lat_in_sc f32 [64, T]
//   tok_rows  i32 [16, T]      (in SRAM!)
//   exp_off   i32 [1040]       (in SRAM: [0..512]=eoff, [513..517]=r_grp, [518..522]=e_grp, [528..1039]=hist[0..511])
//   lat_f8    f8  [1536, R]
//   lat_sc    f32 [64, R]      (in SRAM!)
// Scalar param: grp_id (int: < 0 => all 512 experts; 0..3 => group grp_id), T_valid (int: valid tokens <= T).
// Index space: [24] (24 persistent TPCs).
#include "hy4_math_gaudi2.h"

void main(tensor lat_in_f8, tensor lat_in_sc, tensor tok_rows, tensor exp_off,
          tensor lat_f8, tensor lat_sc, int grp_id)
{
    const int tid = get_index_space_offset()[0];
    const int T = get_dim_size(lat_in_f8, 1);

    int r_beg = 0, r_end = 0, e_beg = 0, e_end = 512;
    if (grp_id < 0) {
        int5 ec = {512, 0, 0, 0, 0};
        r_end = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_off));
    } else {
        int5 c0 = {513 + grp_id, 0, 0, 0, 0}, c1 = {514 + grp_id, 0, 0, 0, 0};
        int5 e0 = {518 + grp_id, 0, 0, 0, 0}, e1 = {519 + grp_id, 0, 0, 0, 0};
        r_beg = s_i32_ld_g((__global__ int*)gen_addr(c0, exp_off));
        r_end = s_i32_ld_g((__global__ int*)gen_addr(c1, exp_off));
        e_beg = s_i32_ld_g((__global__ int*)gen_addr(e0, exp_off));
        e_end = s_i32_ld_g((__global__ int*)gen_addr(e1, exp_off));
    }
    int5 tv_c = {524, 0, 0, 0, 0};
    const int T_valid = s_i32_ld_g((__global__ int*)gen_addr(tv_c, exp_off));
    const int N = (T_valid > 0 && T_valid < T) ? T_valid : T;
    if (r_end <= r_beg) return;

    // Step 1: Token-outer scatter (each TPC reads N/24 tokens ONCE sequentially!)
    const int per_t = (N + 23) / 24;
    const int t0 = tid * per_t;
    int t1 = t0 + per_t;
    if (t1 > N) t1 = N;

    int rows[16];
    #pragma loop_unroll(1)
    for (int t = t0; t < t1; ++t) {
        // Load all 16 destination row indices from SRAM upfront (1 cache line!)
        int n_loc = 0;
        #pragma loop_unroll(4)
        for (int j = 0; j < 16; ++j) {
            int5 tc = {j, t, 0, 0, 0};
            const int r = s_i32_ld_g((__global__ int*)gen_addr(tc, tok_rows));
            if (r >= r_beg && r < r_end) rows[n_loc++] = r;
        }
        if (n_loc == 0) continue;

        int5 isc = {0, t, 0, 0, 0};
        const float64 sc_v = (float64)s_f32_ld_g((__global__ float*)gen_addr(isc, lat_in_sc));

        int5 s0 = {0, t, 0, 0, 0}, s1 = {256, t, 0, 0, 0}, s2 = {512, t, 0, 0, 0};
        int5 s3 = {768, t, 0, 0, 0}, s4 = {1024, t, 0, 0, 0}, s5 = {1280, t, 0, 0, 0};
        const minifloat256 v0 = v_f8_ld_tnsr_b(s0, lat_in_f8, SW_L0CS);
        const minifloat256 v1 = v_f8_ld_tnsr_b(s1, lat_in_f8, SW_L0CS);
        const minifloat256 v2 = v_f8_ld_tnsr_b(s2, lat_in_f8, SW_L0CS);
        const minifloat256 v3 = v_f8_ld_tnsr_b(s3, lat_in_f8, SW_L0CS);
        const minifloat256 v4 = v_f8_ld_tnsr_b(s4, lat_in_f8, SW_L0CS);
        const minifloat256 v5 = v_f8_ld_tnsr_b(s5, lat_in_f8, SW_L0CS);

        #pragma loop_unroll(1)
        for (int li = 0; li < n_loc; ++li) {
            const int r = rows[li];
            int5 scc = {0, r, 0, 0, 0};
            v_f32_st_tnsr(scc, lat_sc, sc_v);
            int5 d0 = {0, r, 0, 0, 0}, d1 = {256, r, 0, 0, 0}, d2 = {512, r, 0, 0, 0};
            int5 d3 = {768, r, 0, 0, 0}, d4 = {1024, r, 0, 0, 0}, d5 = {1280, r, 0, 0, 0};
            v_f8_st_tnsr(d0, lat_f8, v0); v_f8_st_tnsr(d1, lat_f8, v1); v_f8_st_tnsr(d2, lat_f8, v2);
            v_f8_st_tnsr(d3, lat_f8, v3); v_f8_st_tnsr(d4, lat_f8, v4); v_f8_st_tnsr(d5, lat_f8, v5);
        }
    }

    // Step 2: Zero ONLY the MME-padded tail rows [eoff[e] + cnt[e] .. eoff[e+1]) for this TPC's experts!
    const int n_e = e_end - e_beg;
    const int per_e = (n_e + 23) / 24;
    const int ea = e_beg + tid * per_e;
    int eb = ea + per_e;
    if (eb > e_end) eb = e_end;
    const minifloat256 zf8 = (minifloat256)0;
    const float64 one_f = (float64)1.0f;
    #pragma loop_unroll(1)
    for (int e = ea; e < eb; ++e) {
        int5 hc = {528 + e, 0, 0, 0, 0};
        const int cnt = s_i32_ld_g((__global__ int*)gen_addr(hc, exp_off));
        if (cnt <= 0) continue;
        int5 oc0 = {e, 0, 0, 0, 0}, oc1 = {e + 1, 0, 0, 0, 0};
        const int b0 = s_i32_ld_g((__global__ int*)gen_addr(oc0, exp_off));
        const int b1 = s_i32_ld_g((__global__ int*)gen_addr(oc1, exp_off));
        #pragma loop_unroll(1)
        for (int r = b0 + cnt; r < b1; ++r) {
            int5 scc = {0, r, 0, 0, 0};
            v_f32_st_tnsr(scc, lat_sc, one_f);
            int5 d0 = {0, r, 0, 0, 0}, d1 = {256, r, 0, 0, 0}, d2 = {512, r, 0, 0, 0};
            int5 d3 = {768, r, 0, 0, 0}, d4 = {1024, r, 0, 0, 0}, d5 = {1280, r, 0, 0, 0};
            v_f8_st_tnsr(d0, lat_f8, zf8); v_f8_st_tnsr(d1, lat_f8, zf8); v_f8_st_tnsr(d2, lat_f8, zf8);
            v_f8_st_tnsr(d3, lat_f8, zf8); v_f8_st_tnsr(d4, lat_f8, zf8); v_f8_st_tnsr(d5, lat_f8, zf8);
        }
    }
}
