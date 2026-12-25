// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Prefill MoE Histogram + Scatter Map Builder (512 experts, top-16).
// Runs on 1 TPC (< 60 us for T=2048 -> 32768 slots):
//   - Counts tokens per expert into hist[512] and prefix-sums into exp_off[513] (total R = 16*T)
//   - Writes for each flat row r in [0..R-1]: flat_tok[r], row_exp[r]
//   - Writes for each (j, t): tok_rows[j, t] = flat row index r (for zero-atomic gather-reduce scatter!)
// Tensors (dim 0 fastest):
//   idx      i32 [16, T]
//   hist     i32 [512]
//   exp_off  i32 [513]
//   flat_tok i32 [R_MAX]
//   row_exp  i32 [R_MAX]
//   tok_rows i32 [16, T]
// Scalar param: T_valid (int).
// Index space: [1].
void main(tensor idx, tensor hist, tensor exp_off, tensor flat_tok, tensor row_exp, tensor tok_rows, int T_valid)
{
    if (get_index_space_offset()[0] != 0) return;

    int cnt[512];
    int cur[512];
    for (int e = 0; e < 512; ++e) cnt[e] = 0;

    #pragma loop_unroll(1)
    for (int t = 0; t < T_valid; ++t) {
        for (int j = 0; j < 16; ++j) {
            int5 ic = {j, t, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
            cnt[e] += 1;
        }
    }

    int acc = 0;
    for (int e = 0; e < 512; ++e) {
        int5 hc = {e, 0, 0, 0, 0};
        s_i32_st_g((__global__ int*)gen_addr(hc, hist), cnt[e]);
        s_i32_st_g((__global__ int*)gen_addr(hc, exp_off), acc);
        cur[e] = acc;
        const int pad_c = (cnt[e] == 0) ? 0 : ((cnt[e] + 15) & ~15);
        for (int r = acc + cnt[e]; r < acc + pad_c; ++r) {
            int5 rc = {r, 0, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(rc, flat_tok), -1);
            s_i32_st_g((__global__ int*)gen_addr(rc, row_exp), e);
        }
        acc += pad_c;
    }
    int5 he = {512, 0, 0, 0, 0};
    s_i32_st_g((__global__ int*)gen_addr(he, exp_off), acc);

    #pragma loop_unroll(1)
    for (int t = 0; t < T_valid; ++t) {
        for (int j = 0; j < 16; ++j) {
            int5 ic = {j, t, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
            const int r = cur[e]++;
            s_i32_st_g((__global__ int*)gen_addr(ic, tok_rows), r);
            int5 rc = {r, 0, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(rc, flat_tok), t);
            s_i32_st_g((__global__ int*)gen_addr(rc, row_exp), e);
        }
    }
    cache_flush();
}
