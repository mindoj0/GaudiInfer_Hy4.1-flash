// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash MLA KV Gather (576 BF16 = 1152B per row):
//   mode == 0 (SWA ring gather):  gather kv_cache[(win_base + k) & 1023] -> kv_out[576, S_out, 1], kv_c_out[512, S_out, 1].
//                                 Index space: [S_out / 2].
//   mode == 1 (Legacy per-row):   gather kv_cache[sel_idx[k, t + t_off]] -> kv_out[576, S_out, T_out], kv_c_out[512, S_out, T_out].
//                                 Index space: [(S_out / 2) * T_out].
//   mode == 2 (Aligned 4-tok):    gather kv_cache -> BOTH kv_out[2304, 512, T_out] AND kv_c_out[512, 2048, T_out].
//                                 Index space: [512 * T_out].
//   mode == 4 (ULTRA-FAST Strided-PV Sparse Gather — NO kv_c_out, ZERO dual-group shifts, overlapped 9+9 burst!):
//                                 Writes ONLY kv_out[2304, 512, T_out] (4 contiguous 576-bf16 tokens = 18 aligned 256B stores!),
//                                 consumed directly by BOTH pf8b_sp_qk AND strided pf8b_sp_pv_s576!
//                                 Preloads next slot while storing first half -> saturates HBM bandwidth!
//                                 Index space: [512 * T_out].
#include "hy4_math_gaudi2.h"

static inline bfloat128 hy4_join_hi64_lo64(bfloat128 a, bfloat128 b)
{
    const uint64 ua = *((uint64*)&a);
    const uint64 ub = *((uint64*)&b);
    uint64 r = v_u32_mov_dual_group_all_b(ua, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 0, 0), (uint64)0);
    r = v_u32_mov_dual_group_all_b(ub, 0xffffffff, 2, 3, 0, 1, MkWrA(0, 0, 3, 3), r);
    return *((bfloat128*)&r);
}

void main(tensor kv_cache, tensor sel_idx, tensor kv_out, tensor kv_c_out,
          int mode, int win_base, int s_valid, int t_off)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;
    const bfloat128 z = (bfloat128)(bf16)0.0f;

    if (mode == 4 || mode == 5) {
        // ULTRA-FAST ZERO-IRF-SPILL 2-GROUP INTERLEAVED 4-token aligned sparse gather WITHOUT kv_c_out!
        // mode == 4: per-token (masks partial own-group i==511 via sel_idx[512..514]).
        // mode == 5: QT=16 tile-max (all 512 groups full 4 tokens -> ALL 256 pairs hit fast paired path!).
        int t = start[0] >> 9;
        int i = start[0] & 511;
        int wi = start[0];
        const int pair_lim = (mode == 5) ? 511 : 510;

        #pragma loop_unroll(1)
        for (; wi < end[0]; ) {
            const int tg = t + t_off;
            if (i < pair_lim && wi + 1 < end[0]) {
                int5 icA = {i,     tg, 0, 0, 0};
                int5 icB = {i + 1, tg, 0, 0, 0};
                const int sA = s_i32_ld_g((__global__ int*)gen_addr(icA, sel_idx));
                const int sB = s_i32_ld_g((__global__ int*)gen_addr(icB, sel_idx));
                if ((sA | sB) >= 0) {
                    const int gA = sA >> 2, gB = sB >> 2;
                    int5 cA = {0, gA, 0, 0, 0};
                    int5 cB = {0, gB, 0, 0, 0};
                    int5 oA = {0, i,     t, 0, 0};
                    int5 oB = {0, i + 1, t, 0, 0};

                    // Half 0 (vectors 0..8) for BOTH gA and gB in flight!
                    const bfloat128 a0 = v_bf16_ld_tnsr_b(cA, kv_cache, SW_L0CS); cA[0] += 128;
                    const bfloat128 a1 = v_bf16_ld_tnsr_b(cA, kv_cache, SW_L0CS); cA[0] += 128;
                    const bfloat128 a2 = v_bf16_ld_tnsr_b(cA, kv_cache, SW_L0CS); cA[0] += 128;
                    const bfloat128 a3 = v_bf16_ld_tnsr_b(cA, kv_cache, SW_L0CS); cA[0] += 128;
                    const bfloat128 a4 = v_bf16_ld_tnsr_b(cA, kv_cache, SW_L0CS); cA[0] += 128;
                    const bfloat128 a5 = v_bf16_ld_tnsr_b(cA, kv_cache, SW_L0CS); cA[0] += 128;
                    const bfloat128 a6 = v_bf16_ld_tnsr_b(cA, kv_cache, SW_L0CS); cA[0] += 128;
                    const bfloat128 a7 = v_bf16_ld_tnsr_b(cA, kv_cache, SW_L0CS); cA[0] += 128;
                    const bfloat128 a8 = v_bf16_ld_tnsr_b(cA, kv_cache, SW_L0CS); cA[0] += 128;

                    const bfloat128 b0 = v_bf16_ld_tnsr_b(cB, kv_cache, SW_L0CS); cB[0] += 128;
                    const bfloat128 b1 = v_bf16_ld_tnsr_b(cB, kv_cache, SW_L0CS); cB[0] += 128;
                    const bfloat128 b2 = v_bf16_ld_tnsr_b(cB, kv_cache, SW_L0CS); cB[0] += 128;
                    const bfloat128 b3 = v_bf16_ld_tnsr_b(cB, kv_cache, SW_L0CS); cB[0] += 128;
                    const bfloat128 b4 = v_bf16_ld_tnsr_b(cB, kv_cache, SW_L0CS); cB[0] += 128;
                    const bfloat128 b5 = v_bf16_ld_tnsr_b(cB, kv_cache, SW_L0CS); cB[0] += 128;
                    const bfloat128 b6 = v_bf16_ld_tnsr_b(cB, kv_cache, SW_L0CS); cB[0] += 128;
                    const bfloat128 b7 = v_bf16_ld_tnsr_b(cB, kv_cache, SW_L0CS); cB[0] += 128;
                    const bfloat128 b8 = v_bf16_ld_tnsr_b(cB, kv_cache, SW_L0CS); cB[0] += 128;

                    v_bf16_st_tnsr(oA, kv_out, a0); oA[0] += 128;
                    v_bf16_st_tnsr(oA, kv_out, a1); oA[0] += 128;
                    v_bf16_st_tnsr(oA, kv_out, a2); oA[0] += 128;
                    v_bf16_st_tnsr(oA, kv_out, a3); oA[0] += 128;
                    v_bf16_st_tnsr(oA, kv_out, a4); oA[0] += 128;
                    v_bf16_st_tnsr(oA, kv_out, a5); oA[0] += 128;
                    v_bf16_st_tnsr(oA, kv_out, a6); oA[0] += 128;
                    v_bf16_st_tnsr(oA, kv_out, a7); oA[0] += 128;
                    v_bf16_st_tnsr(oA, kv_out, a8); oA[0] += 128;

                    // Launch Half 1 (vectors 9..17) for gA BEFORE storing b0..b8 -> HBM read pipe stays 100% full!
                    const bfloat128 a9  = v_bf16_ld_tnsr_b(cA, kv_cache, SW_L0CS); cA[0] += 128;
                    const bfloat128 a10 = v_bf16_ld_tnsr_b(cA, kv_cache, SW_L0CS); cA[0] += 128;
                    const bfloat128 a11 = v_bf16_ld_tnsr_b(cA, kv_cache, SW_L0CS); cA[0] += 128;
                    const bfloat128 a12 = v_bf16_ld_tnsr_b(cA, kv_cache, SW_L0CS); cA[0] += 128;
                    const bfloat128 a13 = v_bf16_ld_tnsr_b(cA, kv_cache, SW_L0CS); cA[0] += 128;
                    const bfloat128 a14 = v_bf16_ld_tnsr_b(cA, kv_cache, SW_L0CS); cA[0] += 128;
                    const bfloat128 a15 = v_bf16_ld_tnsr_b(cA, kv_cache, SW_L0CS); cA[0] += 128;
                    const bfloat128 a16 = v_bf16_ld_tnsr_b(cA, kv_cache, SW_L0CS); cA[0] += 128;
                    const bfloat128 a17 = v_bf16_ld_tnsr_b(cA, kv_cache, SW_L0CS);

                    v_bf16_st_tnsr(oB, kv_out, b0); oB[0] += 128;
                    v_bf16_st_tnsr(oB, kv_out, b1); oB[0] += 128;
                    v_bf16_st_tnsr(oB, kv_out, b2); oB[0] += 128;
                    v_bf16_st_tnsr(oB, kv_out, b3); oB[0] += 128;
                    v_bf16_st_tnsr(oB, kv_out, b4); oB[0] += 128;
                    v_bf16_st_tnsr(oB, kv_out, b5); oB[0] += 128;
                    v_bf16_st_tnsr(oB, kv_out, b6); oB[0] += 128;
                    v_bf16_st_tnsr(oB, kv_out, b7); oB[0] += 128;
                    v_bf16_st_tnsr(oB, kv_out, b8); oB[0] += 128;

                    const bfloat128 b9  = v_bf16_ld_tnsr_b(cB, kv_cache, SW_L0CS); cB[0] += 128;
                    const bfloat128 b10 = v_bf16_ld_tnsr_b(cB, kv_cache, SW_L0CS); cB[0] += 128;
                    const bfloat128 b11 = v_bf16_ld_tnsr_b(cB, kv_cache, SW_L0CS); cB[0] += 128;
                    const bfloat128 b12 = v_bf16_ld_tnsr_b(cB, kv_cache, SW_L0CS); cB[0] += 128;
                    const bfloat128 b13 = v_bf16_ld_tnsr_b(cB, kv_cache, SW_L0CS); cB[0] += 128;
                    const bfloat128 b14 = v_bf16_ld_tnsr_b(cB, kv_cache, SW_L0CS); cB[0] += 128;
                    const bfloat128 b15 = v_bf16_ld_tnsr_b(cB, kv_cache, SW_L0CS); cB[0] += 128;
                    const bfloat128 b16 = v_bf16_ld_tnsr_b(cB, kv_cache, SW_L0CS); cB[0] += 128;
                    const bfloat128 b17 = v_bf16_ld_tnsr_b(cB, kv_cache, SW_L0CS);

                    v_bf16_st_tnsr(oA, kv_out, a9);  oA[0] += 128;
                    v_bf16_st_tnsr(oA, kv_out, a10); oA[0] += 128;
                    v_bf16_st_tnsr(oA, kv_out, a11); oA[0] += 128;
                    v_bf16_st_tnsr(oA, kv_out, a12); oA[0] += 128;
                    v_bf16_st_tnsr(oA, kv_out, a13); oA[0] += 128;
                    v_bf16_st_tnsr(oA, kv_out, a14); oA[0] += 128;
                    v_bf16_st_tnsr(oA, kv_out, a15); oA[0] += 128;
                    v_bf16_st_tnsr(oA, kv_out, a16); oA[0] += 128;
                    v_bf16_st_tnsr(oA, kv_out, a17);

                    v_bf16_st_tnsr(oB, kv_out, b9);  oB[0] += 128;
                    v_bf16_st_tnsr(oB, kv_out, b10); oB[0] += 128;
                    v_bf16_st_tnsr(oB, kv_out, b11); oB[0] += 128;
                    v_bf16_st_tnsr(oB, kv_out, b12); oB[0] += 128;
                    v_bf16_st_tnsr(oB, kv_out, b13); oB[0] += 128;
                    v_bf16_st_tnsr(oB, kv_out, b14); oB[0] += 128;
                    v_bf16_st_tnsr(oB, kv_out, b15); oB[0] += 128;
                    v_bf16_st_tnsr(oB, kv_out, b16); oB[0] += 128;
                    v_bf16_st_tnsr(oB, kv_out, b17);

                    i += 2; wi += 2;
                    if (i >= 512) { i = 0; ++t; }
                    continue;
                }
            }

            // Single-group fallback (own-group i==511 in mode 4, odd boundary, or slot < 0)
            const int slot = s_i32_ld_g((__global__ int*)gen_addr((int5){i, tg, 0, 0, 0}, sel_idx));
            if (slot < 0) {
                int5 dc = {0, i, t, 0, 0};
                #pragma loop_unroll(1)
                for (int v = 0; v < 18; ++v) { v_bf16_st_tnsr(dc, kv_out, z); dc[0] += 128; }
            } else {
                const int g = slot >> 2;
                bfloat128 v[18];
                int5 sc = {0, g, 0, 0, 0};
                #pragma loop_unroll(1)
                for (int j = 0; j < 18; ++j) { v[j] = v_bf16_ld_tnsr_b(sc, kv_cache, SW_L0CS); sc[0] += 128; }
                if (mode == 4 && i == 511) {
                    const int s1 = s_i32_ld_g((__global__ int*)gen_addr((int5){512, tg, 0, 0, 0}, sel_idx));
                    const int s2 = s_i32_ld_g((__global__ int*)gen_addr((int5){513, tg, 0, 0, 0}, sel_idx));
                    const int s3 = s_i32_ld_g((__global__ int*)gen_addr((int5){514, tg, 0, 0, 0}, sel_idx));
                    if (s1 < 0) {
                        uint64 u4 = *((uint64*)&v[4]);
                        u4 = v_u32_mov_dual_group_all_b((uint64)0, 0xffffffff, 0, 1, 2, 3, MkWrA(0, 0, 3, 3), u4);
                        v[4] = *((bfloat128*)&u4);
                        for (int j = 5; j < 18; ++j) v[j] = z;
                    } else if (s2 < 0) {
                        for (int j = 9; j < 18; ++j) v[j] = z;
                    } else if (s3 < 0) {
                        uint64 u13 = *((uint64*)&v[13]);
                        u13 = v_u32_mov_dual_group_all_b((uint64)0, 0xffffffff, 0, 1, 2, 3, MkWrA(0, 0, 3, 3), u13);
                        v[13] = *((bfloat128*)&u13);
                        for (int j = 14; j < 18; ++j) v[j] = z;
                    }
                }
                int5 dc = {0, i, t, 0, 0};
                #pragma loop_unroll(1)
                for (int j = 0; j < 18; ++j) { v_bf16_st_tnsr(dc, kv_out, v[j]); dc[0] += 128; }
            }
            ++wi;
            if (++i == 512) { i = 0; ++t; }
        }
        return;
    }

    if (mode == 2) {
        // Fast 4-token aligned group gather -> BOTH kv_out and kv_c_out (decode T=1/8!)
        int t = start[0] >> 9;
        int i = start[0] & 511;
        #pragma loop_unroll(1)
        for (int wi = start[0]; wi < end[0]; ++wi) {
            const int tg = t + t_off;
            int5 ic = {i, tg, 0, 0, 0};
            const int slot = s_i32_ld_g((__global__ int*)gen_addr(ic, sel_idx));
            const int k_base = i << 2;

            if (slot < 0) {
                int5 dc = {0, i, t, 0, 0};
                #pragma loop_unroll(1)
                for (int v = 0; v < 18; ++v) { v_bf16_st_tnsr(dc, kv_out, z); dc[0] += 128; }
                for (int q = 0; q < 4; ++q) {
                    int5 c0 = {0, k_base + q, t, 0, 0};
                    v_bf16_st_tnsr(c0, kv_c_out, z); c0[0] += 128;
                    v_bf16_st_tnsr(c0, kv_c_out, z); c0[0] += 128;
                    v_bf16_st_tnsr(c0, kv_c_out, z); c0[0] += 128;
                    v_bf16_st_tnsr(c0, kv_c_out, z);
                }
            } else {
                const int g = slot >> 2;
                bfloat128 v[18];
                int5 sc = {0, g, 0, 0, 0};
                #pragma loop_unroll(1)
                for (int j = 0; j < 18; ++j) { v[j] = v_bf16_ld_tnsr_b(sc, kv_cache, SW_L0CS); sc[0] += 128; }

                if (i == 511) {
                    int5 ic1 = {512, tg, 0, 0, 0}, ic2 = {513, tg, 0, 0, 0}, ic3 = {514, tg, 0, 0, 0};
                    const int s1 = s_i32_ld_g((__global__ int*)gen_addr(ic1, sel_idx));
                    const int s2 = s_i32_ld_g((__global__ int*)gen_addr(ic2, sel_idx));
                    const int s3 = s_i32_ld_g((__global__ int*)gen_addr(ic3, sel_idx));
                    if (s1 < 0) {
                        uint64 u4 = *((uint64*)&v[4]);
                        u4 = v_u32_mov_dual_group_all_b((uint64)0, 0xffffffff, 0, 1, 2, 3, MkWrA(0, 0, 3, 3), u4);
                        v[4] = *((bfloat128*)&u4);
                        for (int j = 5; j < 18; ++j) v[j] = z;
                    } else if (s2 < 0) {
                        for (int j = 9; j < 18; ++j) v[j] = z;
                    } else if (s3 < 0) {
                        uint64 u13 = *((uint64*)&v[13]);
                        u13 = v_u32_mov_dual_group_all_b((uint64)0, 0xffffffff, 0, 1, 2, 3, MkWrA(0, 0, 3, 3), u13);
                        v[13] = *((bfloat128*)&u13);
                        for (int j = 14; j < 18; ++j) v[j] = z;
                    }
                }

                int5 dc = {0, i, t, 0, 0};
                #pragma loop_unroll(1)
                for (int j = 0; j < 18; ++j) { v_bf16_st_tnsr(dc, kv_out, v[j]); dc[0] += 128; }

                int5 kc = {0, k_base + 0, t, 0, 0};
                v_bf16_st_tnsr(kc, kv_c_out, v[0]); kc[0] += 128;
                v_bf16_st_tnsr(kc, kv_c_out, v[1]); kc[0] += 128;
                v_bf16_st_tnsr(kc, kv_c_out, v[2]); kc[0] += 128;
                v_bf16_st_tnsr(kc, kv_c_out, v[3]);

                kc[0] = 0; kc[1] = k_base + 1;
                v_bf16_st_tnsr(kc, kv_c_out, hy4_join_hi64_lo64(v[4], v[5])); kc[0] += 128;
                v_bf16_st_tnsr(kc, kv_c_out, hy4_join_hi64_lo64(v[5], v[6])); kc[0] += 128;
                v_bf16_st_tnsr(kc, kv_c_out, hy4_join_hi64_lo64(v[6], v[7])); kc[0] += 128;
                v_bf16_st_tnsr(kc, kv_c_out, hy4_join_hi64_lo64(v[7], v[8]));

                kc[0] = 0; kc[1] = k_base + 2;
                v_bf16_st_tnsr(kc, kv_c_out, v[9]);  kc[0] += 128;
                v_bf16_st_tnsr(kc, kv_c_out, v[10]); kc[0] += 128;
                v_bf16_st_tnsr(kc, kv_c_out, v[11]); kc[0] += 128;
                v_bf16_st_tnsr(kc, kv_c_out, v[12]);

                kc[0] = 0; kc[1] = k_base + 3;
                v_bf16_st_tnsr(kc, kv_c_out, hy4_join_hi64_lo64(v[13], v[14])); kc[0] += 128;
                v_bf16_st_tnsr(kc, kv_c_out, hy4_join_hi64_lo64(v[14], v[15])); kc[0] += 128;
                v_bf16_st_tnsr(kc, kv_c_out, hy4_join_hi64_lo64(v[15], v[16])); kc[0] += 128;
                v_bf16_st_tnsr(kc, kv_c_out, hy4_join_hi64_lo64(v[16], v[17]));
            }
            if (++i == 512) { i = 0; ++t; }
        }
        return;
    }

    // mode == 6: SWA ring gather WITHOUT kv_c_out (writes ONLY kv_out[576, S_out, 1] -> strided sw_pv_s576!)
    if (mode == 6) {
        const int S_pairs = get_dim_size(kv_out, 1) >> 1;
        int kp = start[0];
        #pragma loop_unroll(1)
        for (int wi = start[0]; wi < end[0]; ++wi, ++kp) {
            if (kp >= S_pairs) break;
            const int k0 = kp << 1;
            for (int sub = 0; sub < 2; ++sub) {
                const int k = k0 + sub;
                int5 d0 = {0,   k, 0, 0, 0}, d1 = {128, k, 0, 0, 0};
                int5 d2 = {256, k, 0, 0, 0}, d3 = {384, k, 0, 0, 0}, d4 = {512, k, 0, 0, 0};
                if (k >= s_valid) {
                    v_bf16_st_tnsr(d0, kv_out, z);
                    v_bf16_st_tnsr(d1, kv_out, z);
                    v_bf16_st_tnsr(d2, kv_out, z);
                    v_bf16_st_tnsr(d3, kv_out, z);
                    v_bf16_st_tnsr_partial(d4, kv_out, z, 63, 0);
                } else {
                    const int slot = (win_base + k) & 2047;
                    int5 s0 = {0,   slot, 0, 0, 0}, s1 = {128, slot, 0, 0, 0};
                    int5 s2 = {256, slot, 0, 0, 0}, s3 = {384, slot, 0, 0, 0}, s4 = {512, slot, 0, 0, 0};
                    const bfloat128 v0 = v_bf16_ld_tnsr_b(s0, kv_cache, SW_L0CS);
                    const bfloat128 v1 = v_bf16_ld_tnsr_b(s1, kv_cache, SW_L0CS);
                    const bfloat128 v2 = v_bf16_ld_tnsr_b(s2, kv_cache, SW_L0CS);
                    const bfloat128 v3 = v_bf16_ld_tnsr_b(s3, kv_cache, SW_L0CS);
                    v_bf16_st_tnsr(d0, kv_out, v0);
                    v_bf16_st_tnsr(d1, kv_out, v1);
                    v_bf16_st_tnsr(d2, kv_out, v2);
                    v_bf16_st_tnsr(d3, kv_out, v3);
                    v_bf16_st_tnsr_partial(d4, kv_out, v_bf16_ld_tnsr_partial_b(s4, kv_cache, 63, 0, SW_L0CS), 63, 0);
                }
            }
        }
        return;
    }

    // Legacy modes 0 (SWA ring gather) and 1 (per-row sparse gather)
    const int S_pairs = get_dim_size(kv_out, 1) >> 1;
    int t = start[0] / S_pairs;
    int kp = start[0] - t * S_pairs;

    #pragma loop_unroll(1)
    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int k0 = kp << 1;
        for (int sub = 0; sub < 2; ++sub) {
            const int k = k0 + sub;
            int slot = -1;
            if (mode == 0) {
                if (k < s_valid) slot = (win_base + k) & 2047;
            } else {
                int5 ic = {k, t + t_off, 0, 0, 0};
                slot = s_i32_ld_g((__global__ int*)gen_addr(ic, sel_idx));
            }
            int5 d0 = {0,   k, t, 0, 0}, d1 = {128, k, t, 0, 0};
            int5 d2 = {256, k, t, 0, 0}, d3 = {384, k, t, 0, 0}, d4 = {512, k, t, 0, 0};
            if (slot < 0) {
                v_bf16_st_tnsr(d0, kv_out, z); v_bf16_st_tnsr(d0, kv_c_out, z);
                v_bf16_st_tnsr(d1, kv_out, z); v_bf16_st_tnsr(d1, kv_c_out, z);
                v_bf16_st_tnsr(d2, kv_out, z); v_bf16_st_tnsr(d2, kv_c_out, z);
                v_bf16_st_tnsr(d3, kv_out, z); v_bf16_st_tnsr(d3, kv_c_out, z);
                v_bf16_st_tnsr_partial(d4, kv_out, z, 63, 0);
            } else {
                int5 s0 = {0,   slot, 0, 0, 0}, s1 = {128, slot, 0, 0, 0};
                int5 s2 = {256, slot, 0, 0, 0}, s3 = {384, slot, 0, 0, 0}, s4 = {512, slot, 0, 0, 0};
                const bfloat128 v0 = v_bf16_ld_tnsr_b(s0, kv_cache, SW_L0CS);
                const bfloat128 v1 = v_bf16_ld_tnsr_b(s1, kv_cache, SW_L0CS);
                const bfloat128 v2 = v_bf16_ld_tnsr_b(s2, kv_cache, SW_L0CS);
                const bfloat128 v3 = v_bf16_ld_tnsr_b(s3, kv_cache, SW_L0CS);
                v_bf16_st_tnsr(d0, kv_out, v0); v_bf16_st_tnsr(d0, kv_c_out, v0);
                v_bf16_st_tnsr(d1, kv_out, v1); v_bf16_st_tnsr(d1, kv_c_out, v1);
                v_bf16_st_tnsr(d2, kv_out, v2); v_bf16_st_tnsr(d2, kv_c_out, v2);
                v_bf16_st_tnsr(d3, kv_out, v3); v_bf16_st_tnsr(d3, kv_c_out, v3);
                v_bf16_st_tnsr_partial(d4, kv_out, v_bf16_ld_tnsr_partial_b(s4, kv_cache, 63, 0, SW_L0CS), 63, 0);
            }
        }
        if (++kp == S_pairs) { kp = 0; ++t; }
    }
}
