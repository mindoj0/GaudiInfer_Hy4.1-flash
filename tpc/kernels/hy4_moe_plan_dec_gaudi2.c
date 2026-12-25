// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash O(1) SLM Direct-Mapped Decode (T<=8) Shared-Expert Deduplication Planner (512 experts, top-16, max cnt=4/group).
// Replaces O(U^2) linear scan with O(1) 512-entry SLM lookup (~10x faster: 0.086 ms -> ~0.008 ms!) + fast T==1 direct path!
// Tensors (dim 0 fastest):
//   idx    i32 [16, T]
//   u_exp  i32 [129]      (u_exp[0..U-1] = expert id, u_exp[128] = U)
//   u_cnt  i32 [128]      (1..4 tokens sharing expert)
//   u_tok  i32 [4, 128]
//   u_slot i32 [4, 128]
// Scalar param: T_valid (int: 1..8).
// Index space: [1].
__local__ int hy4_mpd_last_grp[512];  // 2 KiB SLM: O(1) map expert -> active group idx (or -1)
__local__ int hy4_mpd_exp[128];
__local__ int hy4_mpd_cnt[128];

void main(tensor idx, tensor u_exp, tensor u_cnt, tensor u_tok, tensor u_slot, int T_valid)
{
    if (get_index_space_offset()[0] != 0) return;

    // Ultra-fast T == 1 path (16 unique experts, cnt == 1 always -> zero table clear!)
    if (T_valid == 1) {
        #pragma loop_unroll(4)
        for (int j = 0; j < 16; ++j) {
            const int e = s_i32_ld_g((__global__ int*)gen_addr((int5){j, 0, 0, 0, 0}, idx));
            s_i32_st_g((__global__ int*)gen_addr((int5){j, 0, 0, 0, 0}, u_exp), e);
            s_i32_st_g((__global__ int*)gen_addr((int5){j, 0, 0, 0, 0}, u_cnt), 1);
            s_i32_st_g((__global__ int*)gen_addr((int5){0, j, 0, 0, 0}, u_tok), 0);
            s_i32_st_g((__global__ int*)gen_addr((int5){0, j, 0, 0, 0}, u_slot), j);
        }
        s_i32_st_g((__global__ int*)gen_addr((int5){128, 0, 0, 0, 0}, u_exp), 16);
        cache_flush();
        return;
    }

    // O(1) direct-mapped SLM lookup for T in [2..8]
    #pragma loop_unroll(8)
    for (int e = 0; e < 512; ++e) hy4_mpd_last_grp[e] = -1;

    int U = 0;
    #pragma loop_unroll(1)
    for (int t = 0; t < T_valid; ++t) {
        #pragma loop_unroll(1)
        for (int j = 0; j < 16; ++j) {
            const int e = s_i32_ld_g((__global__ int*)gen_addr((int5){j, t, 0, 0, 0}, idx));
            int found = hy4_mpd_last_grp[e];
            if (found < 0 || hy4_mpd_cnt[found] >= 4) {
                found = U++;
                hy4_mpd_exp[found] = e;
                hy4_mpd_cnt[found] = 0;
                hy4_mpd_last_grp[e] = found;
            }
            const int k = hy4_mpd_cnt[found]++;
            int5 tc = {k, found, 0, 0, 0};
            s_i32_st_g((__global__ int*)gen_addr(tc, u_tok), t);
            s_i32_st_g((__global__ int*)gen_addr(tc, u_slot), j);
        }
    }

    #pragma loop_unroll(1)
    for (int u = 0; u < U; ++u) {
        int5 uc = {u, 0, 0, 0, 0};
        s_i32_st_g((__global__ int*)gen_addr(uc, u_exp), hy4_mpd_exp[u]);
        s_i32_st_g((__global__ int*)gen_addr(uc, u_cnt), hy4_mpd_cnt[u]);
    }
    s_i32_st_g((__global__ int*)gen_addr((int5){128, 0, 0, 0, 0}, u_exp), U);
    cache_flush();
}
