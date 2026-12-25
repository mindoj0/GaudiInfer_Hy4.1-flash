// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Fast 1-Pass VLM Monotonic-I16 Top-511 Prior Groups + Own-Group Causal Expansion -> sel_idx[2048, QT].
//   - Consumes linear monotonic i16 BF16 keys from hy4_idx_score_reduce (2x less HBM!).
//   - 272-vector (68 KiB) VLM cache covers up to 34,816 groups = 139,264 Hy4 tokens in ONE HBM read (~70x less BW!).
//   - Above 139K: 8-iter 4-way radix over HBM (8 passes x 2B = 16B/grp vs old 35 x 4B = 140B/grp -> 8.75x less BW!).
//   - Compact 1-counter hardware ST_TNSR_SQZ (rotating SQZ_CNTR 0..3 with coord[0]==0, 4x fewer stores!):
//       sel_idx[0..510, t] = 511 selected prior group base token IDs (g*4, or -1 if n_cand < 511)
//       sel_idx[511, t]    = own-group token 0 (o0)
//       sel_idx[512..514,t]= own-group tokens 1..3 (o1, o2, o3; single 256B aligned v_i32_st_tnsr!)
// Tensors (dim 0 fastest):
//   g_sc    i16 [G_tot, QT]
//   pos     i32 [QT]
//   sel_idx i32 [2048, QT]
// Scalar params: g_valid (int: committed complete groups <= G_tot), tile_qt (int: 0=per-token, 16=QT16 tile-max).
// Index space: [QT] (tile_qt==0) or [N_TILES] (tile_qt>0).
#include "hy4_math_gaudi2.h"

#define HY4_TK_K        511
#define HY4_TK_VLM_VECS 272  // 68.0 KiB VLM -> 34,816 groups = 139,264 tokens in 1 HBM read!
#define HY4_TK_ALL (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                    SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

__local__ short128 hy4_tk_vlm[HY4_TK_VLM_VECS];

static inline uchar256 hy4_tk_shuf(uint64 lane_ctl, uint64 grp_bit4)
{
    const uint64 m = lane_ctl | grp_bit4;
    return *((uchar256*)&m);
}

static inline int64 hy4_tk_sum64(int64 x, uchar256 c4, uchar256 c2, uchar256 c1)
{
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, HY4_TK_ALL, x);
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, HY4_TK_ALL, x);
    x = x + v_i32_mov_group_b(x, 0xffffffff, 63, x);
    x = x + v_i32_shuffle_b(x, c4, 0, x);
    x = x + v_i32_shuffle_b(x, c2, 0, x);
    x = x + v_i32_shuffle_b(x, c1, 0, x);
    return x;
}

static inline int64 hy4_tk_sum128_u16(short128 c, uchar256 c4, uchar256 c2, uchar256 c1)
{
    const uint64 u = as_uint64(c);
    return hy4_tk_sum64((int64)(u & (uint64)0xFFFFu) + (int64)(u >> 16), c4, c2, c1);
}

static inline short128 hy4_tk_bcast_i32_to_i16(int64 v)
{
    const uint64 u = as_uint64(v) & (uint64)0xFFFFu;
    return as_short128(u | (u << 16));
}

static inline int64 hy4_tk_bcast_lane63(int64 x)
{
    x = v_i32_shuffle_b(x, (uchar256)0xa7, 0, x);
    return v_i32_mov_dual_group_all_b(x, 0xffffffff, 3, 3, 3, 3, HY4_TK_ALL, x);
}

static inline int64 hy4_tk_ror16(int64 x)
{
    return v_i32_mov_dual_group_all_b(x, 0xffffffff, 3, 0, 1, 2, HY4_TK_ALL, x);
}

static inline int64 hy4_tk_rol32(int64 x)
{
    return v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, HY4_TK_ALL, x);
}

static inline int64 hy4_tk_prefix64(int64 a, int64 lanes, int64 l8, int64 l_bit3,
                                    uchar256 sh_r1, uchar256 sh_r2, uchar256 c4, uchar256 sh_g7)
{
    a = a + v_i32_sel_less_i32_b(l8, 1, 0, v_i32_shuffle_b(a, sh_r1, 0, a));
    a = a + v_i32_sel_less_i32_b(l8, 2, 0, v_i32_shuffle_b(a, sh_r2, 0, a));
    a = a + v_i32_sel_less_i32_b(l8, 4, 0, v_i32_shuffle_b(a, c4,    0, a));

    int64 t = v_i32_mov_group_b(v_i32_shuffle_b(a, sh_g7, 0, a), 0xffffffff, 63, a);
    t = v_i32_sel_eq_i32_b(l_bit3, 0, hy4_tk_ror16(t), t);
    t = v_i32_sel_less_i32_b(lanes, 8, 0, t);

    int64 g = v_i32_mov_group_b(t, 0xffffffff, 63, t);
    g = v_i32_sel_eq_i32_b(l_bit3, 0, hy4_tk_ror16(g), g);
    t = t + v_i32_sel_less_i32_b(lanes, 16, 0, g);
    t = t + v_i32_sel_less_i32_b(lanes, 16, 0, hy4_tk_ror16(t));
    t = t + v_i32_sel_less_i32_b(lanes, 32, 0, hy4_tk_rol32(t));
    return a + t;
}

void main(tensor g_sc, tensor pos, tensor sel_idx, int g_valid, int tile_qt)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    const uint64 ulanes = read_lane_id_4b_b();
    const int64  lanes  = (int64)ulanes;
    const int64  lane2  = lanes << 1;
    // Linear [0..127] layout: low 16 bits of lane i = 2*i, high 16 bits of lane i = 2*i + 1
    const ushort128 elem_off128 = as_ushort128((ulanes << 1) | (((ulanes << 1) + (uint64)1u) << 16));

    const uint64 u8       = ulanes & 7u;
    const int64  l8       = (int64)u8;
    const int64  l_bit3   = lanes & 8;
    const uint64 grp_bit4 = v_u32_sel_eq_u32_b(ulanes & 8u, 0u, 0u, 0x20202020u);

    const uchar256 c4    = hy4_tk_shuf((u8 ^ 4u) | 0x80u, grp_bit4);
    const uchar256 c2    = hy4_tk_shuf((u8 ^ 2u) | 0x80u, grp_bit4);
    const uchar256 c1    = hy4_tk_shuf((u8 ^ 1u) | 0x80u, grp_bit4);
    const uchar256 sh_r1 = hy4_tk_shuf(((u8 + 7u) & 7u) | 0x80u, grp_bit4);
    const uchar256 sh_r2 = hy4_tk_shuf(((u8 + 6u) & 7u) | 0x80u, grp_bit4);
    const uchar256 sh_g7 = hy4_tk_shuf((uint64)0x87u, grp_bit4);
    const bool256 pm_lane0 = from_bool64(v_i32_cmp_eq_b(lanes, 0));

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        int g_loc0 = 0, n_loc = 1, p_last = 0;
        if (tile_qt > 0) {
            const int t0 = t * tile_qt;
            const int p_first = s_i32_ld_g((__global__ int*)gen_addr((int5){t0, 0, 0, 0, 0}, pos));
            p_last = s_i32_ld_g((__global__ int*)gen_addr((int5){t0 + tile_qt - 1, 0, 0, 0, 0}, pos));
            g_loc0 = p_first >> 2;
            const int g_loc_end = (p_last >> 2) + 1;
            n_loc = g_loc_end - g_loc0;
            if (n_loc < 1) n_loc = 1;
            if (n_loc > 5) n_loc = 5;
        } else {
            p_last = s_i32_ld_g((__global__ int*)gen_addr((int5){t, 0, 0, 0, 0}, pos));
            g_loc0 = p_last >> 2;
            n_loc = 1;
        }
        const int K_prior = 512 - n_loc;
        const int64 target = (int64)K_prior;
        int n_cand = g_loc0;
        if (n_cand > g_valid) n_cand = g_valid;

        const int own_base = (p_last >> 2) << 2;
        const int o0 = (own_base + 0 <= p_last) ? (own_base + 0) : -1;
        const int o1 = (own_base + 1 <= p_last) ? (own_base + 1) : -1;
        const int o2 = (own_base + 2 <= p_last) ? (own_base + 2) : -1;
        const int o3 = (own_base + 3 <= p_last) ? (own_base + 3) : -1;

        int64 own_vec = (int64)(-1);
        own_vec = v_i32_mov_vb((int64)o1, 0, own_vec, v_i32_cmp_eq_b(lanes, 0), 0);
        own_vec = v_i32_mov_vb((int64)o2, 0, own_vec, v_i32_cmp_eq_b(lanes, 1), 0);
        own_vec = v_i32_mov_vb((int64)o3, 0, own_vec, v_i32_cmp_eq_b(lanes, 2), 0);

        // Fast 100%-vectorized path when all prior groups fit (n_cand <= K_prior): 9 vector stores, ZERO ST_TNSR_SQZ!
        if (n_cand <= K_prior) {
            #pragma loop_unroll(1)
            for (int v = 0; v < 8; ++v) {
                const int g0 = v << 6;
                const int64 gidx = lanes + g0;
                const int64 b4 = gidx << 2;
                const bool64 inb = v_i32_cmp_less_b(gidx, n_cand);
                int64 qv0 = v_i32_mov_vb(b4, 0, (int64)(-1), inb, 0);
                if (v == 7) {
                    if (tile_qt > 0) {
                        const int64 loc_v = (g_loc0 + (gidx - K_prior)) << 2;
                        qv0 = v_i32_mov_vb(loc_v, 0, qv0, v_i32_cmp_geq_b(gidx, K_prior), 0);
                    } else {
                        qv0 = v_i32_mov_vb((int64)o0, 0, qv0, v_i32_cmp_eq_b(lanes, 63), 0);
                    }
                }
                v_i32_st_tnsr((int5){g0, t, 0, 0, 0}, sel_idx, qv0);
            }
            v_i32_st_tnsr((int5){512, t, 0, 0, 0}, sel_idx, own_vec);
            continue;
        }

        // Rotate across 4 hardware SQZ_CNTRs (0..3) and reset BEFORE Stage 1 (thousands of cycles of drain margin!).
        const int cslot = (t - start[0]) & 3;
        if (cslot < 2) { if (cslot == 0) reset_sqz_cntr(0, 0); else reset_sqz_cntr(1, 0); }
        else           { if (cslot == 2) reset_sqz_cntr(2, 0); else reset_sqz_cntr(3, 0); }

        const int nv_act  = (n_cand + 127) >> 7;
        const int nv_full = n_cand >> 7;
        const int nv_quad = nv_full & ~3;
        const int nv_pair = nv_full & ~1;
        const int tail_n  = n_cand & 127;
        const int use_vlm = (nv_act <= HY4_TK_VLM_VECS);

        int64 lo   = (int64)(-32768);
        int64 n_ge = (int64)n_cand;
        int64 n_gt = (int64)0;

        if (use_vlm) {
            // Iter 0: single HBM read -> populate 68 KiB VLM + 4-way radix count at {-16384, 0, +16384}!
            const int64 m1_0 = (int64)(-16384), m2_0 = (int64)0, m3_0 = (int64)16384;
            const short128 f1_0 = (short128)(-16384), f2_0 = (short128)0, f3_0 = (short128)16384;
            short128 s1a = 0, s2a = 0, s3a = 0, s1b = 0, s2b = 0, s3b = 0;
            #pragma loop_unroll(1)
            for (int v = 0; v < nv_quad; v += 4) {
                const int off = v << 7;
                const short128 x0 = v_i16_ld_tnsr_b((int5){off,       t, 0, 0, 0}, g_sc, SW_L0CS);
                const short128 x1 = v_i16_ld_tnsr_b((int5){off + 128, t, 0, 0, 0}, g_sc, SW_L0CS);
                const short128 x2 = v_i16_ld_tnsr_b((int5){off + 256, t, 0, 0, 0}, g_sc, SW_L0CS);
                const short128 x3 = v_i16_ld_tnsr_b((int5){off + 384, t, 0, 0, 0}, g_sc, SW_L0CS);
                hy4_tk_vlm[v]     = x0; hy4_tk_vlm[v + 1] = x1;
                hy4_tk_vlm[v + 2] = x2; hy4_tk_vlm[v + 3] = x3;
                s1a = s1a + v_i16_sel_less_i16_b(x0, f1_0, (short128)0, (short128)1);
                s2a = s2a + v_i16_sel_less_i16_b(x0, f2_0, (short128)0, (short128)1);
                s3a = s3a + v_i16_sel_less_i16_b(x0, f3_0, (short128)0, (short128)1);
                s1b = s1b + v_i16_sel_less_i16_b(x1, f1_0, (short128)0, (short128)1);
                s2b = s2b + v_i16_sel_less_i16_b(x1, f2_0, (short128)0, (short128)1);
                s3b = s3b + v_i16_sel_less_i16_b(x1, f3_0, (short128)0, (short128)1);
                s1a = s1a + v_i16_sel_less_i16_b(x2, f1_0, (short128)0, (short128)1);
                s2a = s2a + v_i16_sel_less_i16_b(x2, f2_0, (short128)0, (short128)1);
                s3a = s3a + v_i16_sel_less_i16_b(x2, f3_0, (short128)0, (short128)1);
                s1b = s1b + v_i16_sel_less_i16_b(x3, f1_0, (short128)0, (short128)1);
                s2b = s2b + v_i16_sel_less_i16_b(x3, f2_0, (short128)0, (short128)1);
                s3b = s3b + v_i16_sel_less_i16_b(x3, f3_0, (short128)0, (short128)1);
            }
            #pragma loop_unroll(1)
            for (int v = nv_quad; v < nv_act; ++v) {
                short128 x = v_i16_ld_tnsr_b((int5){v << 7, t, 0, 0, 0}, g_sc, SW_L0CS);
                if (v == nv_full) {
                    x = v_i16_sel_less_u16_b(elem_off128, (unsigned short)tail_n, x, (short128)(-32768));
                }
                hy4_tk_vlm[v] = x;
                s1a = s1a + v_i16_sel_less_i16_b(x, f1_0, (short128)0, (short128)1);
                s2a = s2a + v_i16_sel_less_i16_b(x, f2_0, (short128)0, (short128)1);
                s3a = s3a + v_i16_sel_less_i16_b(x, f3_0, (short128)0, (short128)1);
            }
            const int64 n1_0 = hy4_tk_sum128_u16(s1a + s1b, c4, c2, c1);
            const int64 n2_0 = hy4_tk_sum128_u16(s2a + s2b, c4, c2, c1);
            const int64 n3_0 = hy4_tk_sum128_u16(s3a + s3b, c4, c2, c1);
            int64 nlo0 = lo, nge0 = n_ge, ngt0 = n1_0;
            nlo0 = v_i32_sel_geq_i32_b(n1_0, target, m1_0, nlo0); nge0 = v_i32_sel_geq_i32_b(n1_0, target, n1_0, nge0); ngt0 = v_i32_sel_geq_i32_b(n1_0, target, n2_0, ngt0);
            nlo0 = v_i32_sel_geq_i32_b(n2_0, target, m2_0, nlo0); nge0 = v_i32_sel_geq_i32_b(n2_0, target, n2_0, nge0); ngt0 = v_i32_sel_geq_i32_b(n2_0, target, n3_0, ngt0);
            nlo0 = v_i32_sel_geq_i32_b(n3_0, target, m3_0, nlo0); nge0 = v_i32_sel_geq_i32_b(n3_0, target, n3_0, nge0); ngt0 = v_i32_sel_geq_i32_b(n3_0, target, n_gt, ngt0);
            lo = nlo0; n_ge = nge0; n_gt = ngt0;

            // Iters 1..7: pure-VLM 4-way radix (ONLY 7 VLM passes instead of 15 -> nearly 2x faster!)
            #pragma loop_unroll(1)
            for (int iter = 1; iter < 8; ++iter) {
                const int step = 1 << (14 - (iter << 1));
                const int64 m1 = lo + step;
                const int64 m2 = lo + (step << 1);
                const int64 m3 = m2 + step;
                const short128 f1 = hy4_tk_bcast_i32_to_i16(m1);
                const short128 f2 = hy4_tk_bcast_i32_to_i16(m2);
                const short128 f3 = hy4_tk_bcast_i32_to_i16(m3);
                short128 r1a = 0, r2a = 0, r3a = 0, r1b = 0, r2b = 0, r3b = 0;
                #pragma loop_unroll(1)
                for (int v = 0; v < nv_quad; v += 4) {
                    const short128 x0 = hy4_tk_vlm[v];
                    const short128 x1 = hy4_tk_vlm[v + 1];
                    const short128 x2 = hy4_tk_vlm[v + 2];
                    const short128 x3 = hy4_tk_vlm[v + 3];
                    r1a = r1a + v_i16_sel_less_i16_b(x0, f1, (short128)0, (short128)1);
                    r2a = r2a + v_i16_sel_less_i16_b(x0, f2, (short128)0, (short128)1);
                    r3a = r3a + v_i16_sel_less_i16_b(x0, f3, (short128)0, (short128)1);
                    r1b = r1b + v_i16_sel_less_i16_b(x1, f1, (short128)0, (short128)1);
                    r2b = r2b + v_i16_sel_less_i16_b(x1, f2, (short128)0, (short128)1);
                    r3b = r3b + v_i16_sel_less_i16_b(x1, f3, (short128)0, (short128)1);
                    r1a = r1a + v_i16_sel_less_i16_b(x2, f1, (short128)0, (short128)1);
                    r2a = r2a + v_i16_sel_less_i16_b(x2, f2, (short128)0, (short128)1);
                    r3a = r3a + v_i16_sel_less_i16_b(x2, f3, (short128)0, (short128)1);
                    r1b = r1b + v_i16_sel_less_i16_b(x3, f1, (short128)0, (short128)1);
                    r2b = r2b + v_i16_sel_less_i16_b(x3, f2, (short128)0, (short128)1);
                    r3b = r3b + v_i16_sel_less_i16_b(x3, f3, (short128)0, (short128)1);
                }
                for (int v = nv_quad; v < nv_act; ++v) {
                    const short128 x = hy4_tk_vlm[v];
                    r1a = r1a + v_i16_sel_less_i16_b(x, f1, (short128)0, (short128)1);
                    r2a = r2a + v_i16_sel_less_i16_b(x, f2, (short128)0, (short128)1);
                    r3a = r3a + v_i16_sel_less_i16_b(x, f3, (short128)0, (short128)1);
                }
                const int64 n1 = hy4_tk_sum128_u16(r1a + r1b, c4, c2, c1);
                const int64 n2 = hy4_tk_sum128_u16(r2a + r2b, c4, c2, c1);
                const int64 n3 = hy4_tk_sum128_u16(r3a + r3b, c4, c2, c1);
                int64 new_lo = lo, new_ge = n_ge, new_gt = n1;
                new_lo = v_i32_sel_geq_i32_b(n1, target, m1, new_lo); new_ge = v_i32_sel_geq_i32_b(n1, target, n1, new_ge); new_gt = v_i32_sel_geq_i32_b(n1, target, n2, new_gt);
                new_lo = v_i32_sel_geq_i32_b(n2, target, m2, new_lo); new_ge = v_i32_sel_geq_i32_b(n2, target, n2, new_ge); new_gt = v_i32_sel_geq_i32_b(n2, target, n3, new_gt);
                new_lo = v_i32_sel_geq_i32_b(n3, target, m3, new_lo); new_ge = v_i32_sel_geq_i32_b(n3, target, n3, new_ge); new_gt = v_i32_sel_geq_i32_b(n3, target, n_gt, new_gt);
                lo = new_lo; n_ge = new_ge; n_gt = new_gt;
            }
        } else {
            // > 139K ctx: 8-iter 4-way radix over HBM i16 keys
            #pragma loop_unroll(1)
            for (int iter = 0; iter < 8; ++iter) {
                const int step = 1 << (14 - (iter << 1));
                const int64 m1 = lo + step;
                const int64 m2 = lo + (step << 1);
                const int64 m3 = m2 + step;
                const short128 f1 = hy4_tk_bcast_i32_to_i16(m1);
                const short128 f2 = hy4_tk_bcast_i32_to_i16(m2);
                const short128 f3 = hy4_tk_bcast_i32_to_i16(m3);
                short128 s1a = 0, s2a = 0, s3a = 0;
                short128 s1b = 0, s2b = 0, s3b = 0;

                #pragma loop_unroll(1)
                for (int v = 0; v < nv_quad; v += 4) {
                    const int off = v << 7;
                    int5 k0 = {off,       t, 0, 0, 0};
                    int5 k1 = {off + 128, t, 0, 0, 0};
                    int5 k2 = {off + 256, t, 0, 0, 0};
                    int5 k3 = {off + 384, t, 0, 0, 0};
                    const short128 x0 = v_i16_ld_tnsr_b(k0, g_sc, SW_L0CS);
                    const short128 x1 = v_i16_ld_tnsr_b(k1, g_sc, SW_L0CS);
                    const short128 x2 = v_i16_ld_tnsr_b(k2, g_sc, SW_L0CS);
                    const short128 x3 = v_i16_ld_tnsr_b(k3, g_sc, SW_L0CS);
                    s1a = s1a + v_i16_sel_less_i16_b(x0, f1, (short128)0, (short128)1);
                    s2a = s2a + v_i16_sel_less_i16_b(x0, f2, (short128)0, (short128)1);
                    s3a = s3a + v_i16_sel_less_i16_b(x0, f3, (short128)0, (short128)1);
                    s1b = s1b + v_i16_sel_less_i16_b(x1, f1, (short128)0, (short128)1);
                    s2b = s2b + v_i16_sel_less_i16_b(x1, f2, (short128)0, (short128)1);
                    s3b = s3b + v_i16_sel_less_i16_b(x1, f3, (short128)0, (short128)1);
                    s1a = s1a + v_i16_sel_less_i16_b(x2, f1, (short128)0, (short128)1);
                    s2a = s2a + v_i16_sel_less_i16_b(x2, f2, (short128)0, (short128)1);
                    s3a = s3a + v_i16_sel_less_i16_b(x2, f3, (short128)0, (short128)1);
                    s1b = s1b + v_i16_sel_less_i16_b(x3, f1, (short128)0, (short128)1);
                    s2b = s2b + v_i16_sel_less_i16_b(x3, f2, (short128)0, (short128)1);
                    s3b = s3b + v_i16_sel_less_i16_b(x3, f3, (short128)0, (short128)1);
                }
                #pragma loop_unroll(1)
                for (int v = nv_quad; v < nv_act; ++v) {
                    int5 k0 = {v << 7, t, 0, 0, 0};
                    short128 x = v_i16_ld_tnsr_b(k0, g_sc, SW_L0CS);
                    if (v == nv_full) {
                        x = v_i16_sel_less_u16_b(elem_off128, (unsigned short)tail_n, x, (short128)(-32768));
                    }
                    s1a = s1a + v_i16_sel_less_i16_b(x, f1, (short128)0, (short128)1);
                    s2a = s2a + v_i16_sel_less_i16_b(x, f2, (short128)0, (short128)1);
                    s3a = s3a + v_i16_sel_less_i16_b(x, f3, (short128)0, (short128)1);
                }
                const int64 n1 = hy4_tk_sum128_u16(s1a + s1b, c4, c2, c1);
                const int64 n2 = hy4_tk_sum128_u16(s2a + s2b, c4, c2, c1);
                const int64 n3 = hy4_tk_sum128_u16(s3a + s3b, c4, c2, c1);

                int64 new_lo = lo;
                int64 new_ge = n_ge;
                int64 new_gt = n1;
                new_lo = v_i32_sel_geq_i32_b(n1, target, m1, new_lo);
                new_ge = v_i32_sel_geq_i32_b(n1, target, n1, new_ge);
                new_gt = v_i32_sel_geq_i32_b(n1, target, n2, new_gt);
                new_lo = v_i32_sel_geq_i32_b(n2, target, m2, new_lo);
                new_ge = v_i32_sel_geq_i32_b(n2, target, n2, new_ge);
                new_gt = v_i32_sel_geq_i32_b(n2, target, n3, new_gt);
                new_lo = v_i32_sel_geq_i32_b(n3, target, m3, new_lo);
                new_ge = v_i32_sel_geq_i32_b(n3, target, n3, new_ge);
                new_gt = v_i32_sel_geq_i32_b(n3, target, n_gt, new_gt);
                lo   = new_lo;
                n_ge = new_ge;
                n_gt = new_gt;
            }
        }

        const short128 thr_s16 = hy4_tk_bcast_i32_to_i16(lo);
        int64 rem_eq = target - n_gt;

        // Stage 2: 2-Vector Byte-Packed Prefix Scan + 1-Counter Rotating Hardware ST_TNSR_SQZ (coord[0]==0!)
        const int5 q0 = {0, t, 0, 0, 0};

        #define HY4_SQZ2(B0, PM0, B1, PM1) do { \
            if (cslot < 2) { \
                if (cslot == 0) { \
                    v_i32_st_tnsr_sqz(q0, sel_idx, 0, (B0), 0, (PM0)); \
                    v_i32_st_tnsr_sqz(q0, sel_idx, 0, (B1), 0, (PM1)); \
                } else { \
                    v_i32_st_tnsr_sqz(q0, sel_idx, 1, (B0), 0, (PM0)); \
                    v_i32_st_tnsr_sqz(q0, sel_idx, 1, (B1), 0, (PM1)); \
                } \
            } else { \
                if (cslot == 2) { \
                    v_i32_st_tnsr_sqz(q0, sel_idx, 2, (B0), 0, (PM0)); \
                    v_i32_st_tnsr_sqz(q0, sel_idx, 2, (B1), 0, (PM1)); \
                } else { \
                    v_i32_st_tnsr_sqz(q0, sel_idx, 3, (B0), 0, (PM0)); \
                    v_i32_st_tnsr_sqz(q0, sel_idx, 3, (B1), 0, (PM1)); \
                } \
            } \
        } while (0)

        #pragma loop_unroll(1)
        for (int v = 0; v < nv_pair; v += 2) {
            const int b0 = v << 7;
            short128 xA, xB;
            if (use_vlm) {
                xA = hy4_tk_vlm[v];
                xB = hy4_tk_vlm[v + 1];
            } else {
                int5 kA = {b0,       t, 0, 0, 0};
                int5 kB = {b0 + 128, t, 0, 0, 0};
                xA = v_i16_ld_tnsr_b(kA, g_sc, SW_L0CS);
                xB = v_i16_ld_tnsr_b(kB, g_sc, SW_L0CS);
            }
            const short128 gtA = v_i16_sel_grt_i16_b(xA, thr_s16, (short128)1, (short128)0);
            const short128 eqA = v_i16_sel_eq_i16_b (xA, thr_s16, (short128)1, (short128)0);
            const short128 gtB = v_i16_sel_grt_i16_b(xB, thr_s16, (short128)1, (short128)0);
            const short128 eqB = v_i16_sel_eq_i16_b (xB, thr_s16, (short128)1, (short128)0);
            const uint64 geAu = as_uint64(gtA | eqA);
            const uint64 gtAu = as_uint64(gtA);
            const uint64 geBu = as_uint64(gtB | eqB);
            const uint64 gtBu = as_uint64(gtB);

            const int64 pk   = (int64)(as_uint64(eqA) | (as_uint64(eqB) << 8));
            const int64 ep   = hy4_tk_prefix64(pk, lanes, l8, l_bit3, sh_r1, sh_r2, c4, sh_g7);
            const uint64 epu = as_uint64(ep);
            const uint64 tu  = as_uint64(hy4_tk_bcast_lane63(ep));

            const int64 epA0 = (int64)(epu & (uint64)0xFFu);
            const int64 epA1 = (int64)((epu >> 16) & (uint64)0xFFu);
            const int64 epB0 = (int64)((epu >> 8)  & (uint64)0xFFu);
            const int64 epB1 = (int64)(epu >> 24);

            const int64 rA0 = rem_eq;
            const int64 rA1 = rA0 - (int64)(tu & (uint64)0xFFu);
            const int64 rB0 = rA1 - (int64)((tu >> 16) & (uint64)0xFFu);
            const int64 rB1 = rB0 - (int64)((tu >> 8)  & (uint64)0xFFu);
            rem_eq          = rB1 - (int64)(tu >> 24);

            const int64 tkA0 = v_i32_sel_geq_i32_b(rA0, epA0, (int64)(geAu & (uint64)0xFFFFu), (int64)(gtAu & (uint64)0xFFFFu));
            const int64 tkA1 = v_i32_sel_geq_i32_b(rA1, epA1, (int64)(geAu >> 16),             (int64)(gtAu >> 16));
            const int64 tkB0 = v_i32_sel_geq_i32_b(rB0, epB0, (int64)(geBu & (uint64)0xFFFFu), (int64)(gtBu & (uint64)0xFFFFu));
            const int64 tkB1 = v_i32_sel_geq_i32_b(rB1, epB1, (int64)(geBu >> 16),             (int64)(gtBu >> 16));

            const bool256 pmA0 = from_bool64(v_i32_cmp_neq_b(tkA0, 0, 0, (bool64)0));
            const bool256 pmA1 = from_bool64(v_i32_cmp_neq_b(tkA1, 0, 0, (bool64)0));
            const bool256 pmB0 = from_bool64(v_i32_cmp_neq_b(tkB0, 0, 0, (bool64)0));
            const bool256 pmB1 = from_bool64(v_i32_cmp_neq_b(tkB1, 0, 0, (bool64)0));

            const int64 gA_ev = (lane2 + b0) << 2;
            const int64 gB_ev = (lane2 + (b0 + 128)) << 2;
            HY4_SQZ2(gA_ev, pmA0, gA_ev + 4, pmA1);
            HY4_SQZ2(gB_ev, pmB0, gB_ev + 4, pmB1);
        }

        // Tail vectors (at most 1 full + 1 partial)
        #pragma loop_unroll(1)
        for (int v = nv_pair; v < nv_act; ++v) {
            const int b0 = v << 7;
            short128 x;
            if (use_vlm) {
                x = hy4_tk_vlm[v];
            } else {
                int5 k0 = {b0, t, 0, 0, 0};
                x = v_i16_ld_tnsr_b(k0, g_sc, SW_L0CS);
            }
            short128 gt = v_i16_sel_grt_i16_b(x, thr_s16, (short128)1, (short128)0);
            short128 eq = v_i16_sel_eq_i16_b (x, thr_s16, (short128)1, (short128)0);
            if (v == nv_full) {
                gt = v_i16_sel_less_u16_b(elem_off128, (unsigned short)tail_n, gt, (short128)0);
                eq = v_i16_sel_less_u16_b(elem_off128, (unsigned short)tail_n, eq, (short128)0);
            }
            const uint64 geu = as_uint64(gt | eq);
            const uint64 gtu = as_uint64(gt);
            const int64  ep  = hy4_tk_prefix64(as_int64(eq), lanes, l8, l_bit3, sh_r1, sh_r2, c4, sh_g7);
            const uint64 epu = as_uint64(ep);
            const uint64 tu  = as_uint64(hy4_tk_bcast_lane63(ep));

            const int64 r0 = rem_eq;
            const int64 r1 = r0 - (int64)(tu & (uint64)0xFFFFu);
            rem_eq         = r1 - (int64)(tu >> 16);

            const int64 tk0 = v_i32_sel_geq_i32_b(r0, (int64)(epu & (uint64)0xFFFFu), (int64)(geu & (uint64)0xFFFFu), (int64)(gtu & (uint64)0xFFFFu));
            const int64 tk1 = v_i32_sel_geq_i32_b(r1, (int64)(epu >> 16),             (int64)(geu >> 16),             (int64)(gtu >> 16));
            const bool256 pm0 = from_bool64(v_i32_cmp_neq_b(tk0, 0, 0, (bool64)0));
            const bool256 pm1 = from_bool64(v_i32_cmp_neq_b(tk1, 0, 0, (bool64)0));

            const int64 g_ev = (lane2 + b0) << 2;
            HY4_SQZ2(g_ev, pm0, g_ev + 4, pm1);
        }
        #undef HY4_SQZ2

        // Append local groups (exact 512 total squeezed elements = 8x256B!) + write o1..o3 at {512, t}
        const int64 tail_vals = (tile_qt > 0) ? ((lanes + g_loc0) << 2) : (int64)o0;
        const bool256 pm_tail = (tile_qt > 0) ? from_bool64(v_i32_cmp_less_b(lanes, n_loc)) : pm_lane0;
        if (cslot < 2) {
            if (cslot == 0) v_i32_st_tnsr_sqz(q0, sel_idx, 0, tail_vals, 0, pm_tail);
            else            v_i32_st_tnsr_sqz(q0, sel_idx, 1, tail_vals, 0, pm_tail);
        } else {
            if (cslot == 2) v_i32_st_tnsr_sqz(q0, sel_idx, 2, tail_vals, 0, pm_tail);
            else            v_i32_st_tnsr_sqz(q0, sel_idx, 3, tail_vals, 0, pm_tail);
        }
        v_i32_st_tnsr((int5){512, t, 0, 0, 0}, sel_idx, own_vec);
    }
}
