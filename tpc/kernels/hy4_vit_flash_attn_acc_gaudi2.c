// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Vision Tower Online Flash-Attention Tile Softmax + Running Accumulator + Output Pack.
// Handles arbitrary image patch count N up to 16384 in exact F32 online softmax using Q_blk=256, KV_blk in {256,1024}!
//   st tensor layout: F32 [64, 3, Q_blk, 16] (dim1=0: m, dim1=1: l, dim1=2: alpha; broadcast across all 64 lanes!)
//   mode == 0 (grid = [Q_blk * 16]):
//     Reads S[KV_blk, Q_blk, 16] F32 + running state st[64, 3, Q_blk, 16] F32.
//     Masks k_base + k >= n_valid to -1e30f; updates m, l, alpha; writes P[KV_blk, Q_blk, 16] BF16!
//   mode == 1 (grid = [Q_blk * 16]):
//     Reads O_tile[72, Q_blk, 16] BF16 + st[64, 3, Q_blk, 16] F32; accumulates O_acc[128, Q_blk, 16] F32:
//       if kv_base == 0: O_acc = O_tile; else: O_acc = O_acc * alpha + O_tile.
//   mode == 2 (grid = [Q_blk]):
//     Normalizes O_acc[0..71, q, 0..15] / l[q, 0..15] and writes contiguous attn_out[1152, q_base + q] BF16!
// Scalar params: mode (int), kv_base (int), n_valid (int), q_base (int), scale (float: 1/sqrt(72)).
#include "hy4_math_gaudi2.h"

void main(tensor S, tensor P, tensor st, tensor O_tile, tensor O_acc, tensor attn_out,
          int mode, int kv_base, int n_valid, int q_base, float scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    if (mode == 0) {
        const int KV = get_dim_size(S, 0);
        const int Q  = get_dim_size(S, 1);
        const uint64 ul = read_lane_id_4b_b();
        const float64 lanes = v_convert_i32_to_f32_b((int64)ul, 0);
        const uint64 l8 = ul & 7u;
        const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
        const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
        const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
        const uchar256 c4 = *((uchar256*)&c4u);
        const uchar256 c2 = *((uchar256*)&c2u);
        const uchar256 c1 = *((uchar256*)&c1u);
        const float64 neg_inf = (float64)(-1e30f);
        const float scale_l2 = scale * 1.4426950408889634f;

        int h = start[0] / Q;
        int q = start[0] - h * Q;
        #pragma loop_unroll(1)
        for (int wi = start[0]; wi < end[0]; ++wi) {
            int k_lim = n_valid - kv_base;
            if (k_lim > KV) k_lim = KV;
            if (k_lim < 0) k_lim = 0;

            float64 mv0 = neg_inf, mv1 = neg_inf;
            #pragma loop_unroll(1)
            for (int k = 0; k < KV; k += 128) {
                if (k >= k_lim) break;
                int5 sc0 = {k, q, h, 0, 0};
                float64 v0 = v_f32_ld_tnsr_b(sc0, S, SW_L0CS) * scale_l2;
                if (k + 64 > k_lim) {
                    v0 = v_f32_sel_less_f32_b(lanes, (float64)((float)(k_lim - k)), v0, neg_inf);
                }
                mv0 = v_f32_max_b(mv0, v0);
                if (k + 64 < k_lim) {
                    int5 sc1 = {k + 64, q, h, 0, 0};
                    float64 v1 = v_f32_ld_tnsr_b(sc1, S, SW_L0CS) * scale_l2;
                    if (k + 128 > k_lim) {
                        v1 = v_f32_sel_less_f32_b(lanes, (float64)((float)(k_lim - (k + 64))), v1, neg_inf);
                    }
                    mv1 = v_f32_max_b(mv1, v1);
                }
            }
            const float64 m_tile = hy4_r_max64(v_f32_max_b(mv0, mv1), c4, c2, c1);

            int5 cm = {0, 0, q, h, 0};
            int5 cl = {0, 1, q, h, 0};
            int5 ca = {0, 2, q, h, 0};
            float64 m_old = neg_inf;
            float64 l_old = (float64)0.0f;
            if (kv_base > 0) {
                m_old = v_f32_ld_tnsr_b(cm, st, 0);
                l_old = v_f32_ld_tnsr_b(cl, st, 0);
            }
            const float64 m_new = v_f32_max_b(m_old, m_tile);
            const float64 alpha = (kv_base > 0) ? hy4_exp2_le0_64(m_old - m_new) : (float64)0.0f;

            float64 lv0 = (float64)0.0f, lv1 = (float64)0.0f;
            const bfloat128 zb = (bfloat128)0.0bf;
            #pragma loop_unroll(1)
            for (int k = 0; k < KV; k += 256) {
                int5 pc0 = {k, q, h, 0, 0};
                int5 pc1 = {k + 128, q, h, 0, 0};
                if (k >= k_lim) {
                    v_bf16_st_tnsr(pc0, P, zb);
                    v_bf16_st_tnsr(pc1, P, zb);
                    continue;
                }
                int5 sc0 = {k,       q, h, 0, 0};
                int5 sc1 = {k + 64,  q, h, 0, 0};
                int5 sc2 = {k + 128, q, h, 0, 0};
                int5 sc3 = {k + 192, q, h, 0, 0};
                float64 v0 = v_f32_ld_tnsr_b(sc0, S, SW_L0CS) * scale_l2;
                float64 v1 = (k + 64  < k_lim) ? (v_f32_ld_tnsr_b(sc1, S, SW_L0CS) * scale_l2) : neg_inf;
                float64 v2 = (k + 128 < k_lim) ? (v_f32_ld_tnsr_b(sc2, S, SW_L0CS) * scale_l2) : neg_inf;
                float64 v3 = (k + 192 < k_lim) ? (v_f32_ld_tnsr_b(sc3, S, SW_L0CS) * scale_l2) : neg_inf;
                if (k + 256 > k_lim) {
                    if (k + 64 > k_lim)  v0 = v_f32_sel_less_f32_b(lanes, (float64)((float)(k_lim - k)), v0, neg_inf);
                    if (k + 64 < k_lim && k + 128 > k_lim) v1 = v_f32_sel_less_f32_b(lanes, (float64)((float)(k_lim - (k + 64))), v1, neg_inf);
                    if (k + 128 < k_lim && k + 192 > k_lim) v2 = v_f32_sel_less_f32_b(lanes, (float64)((float)(k_lim - (k + 128))), v2, neg_inf);
                    if (k + 192 < k_lim) v3 = v_f32_sel_less_f32_b(lanes, (float64)((float)(k_lim - (k + 192))), v3, neg_inf);
                }
                float64 p0, p1, p2, p3;
                HY4_EXP2_LE0_X4(v0 - m_new, v1 - m_new, v2 - m_new, v3 - m_new, p0, p1, p2, p3);
                if (k + 64  >= k_lim) p1 = (float64)0.0f;
                if (k + 128 >= k_lim) p2 = (float64)0.0f;
                if (k + 192 >= k_lim) p3 = (float64)0.0f;
                lv0 = lv0 + p0 + p1;
                lv1 = lv1 + p2 + p3;
                v_bf16_st_tnsr(pc0, P, m5_f32_pair_to_bf16_linear(p0, p1));
                v_bf16_st_tnsr(pc1, P, m5_f32_pair_to_bf16_linear(p2, p3));
            }
            const float64 l_tile = hy4_r_sum64(lv0 + lv1, c4, c2, c1);
            const float64 l_new  = v_f32_mac_b(l_old, alpha, l_tile);

            v_f32_st_tnsr(cm, st, m_new);
            v_f32_st_tnsr(cl, st, l_new);
            v_f32_st_tnsr(ca, st, alpha);

            if (++q == Q) { q = 0; ++h; }
        }
        return;
    }

    if (mode == 1) {
        const int Q = get_dim_size(O_tile, 1);
        int h = start[0] / Q;
        int q = start[0] - h * Q;
        #pragma loop_unroll(1)
        for (int wi = start[0]; wi < end[0]; ++wi) {
            int5 otc = {0, q, h, 0, 0};
            const float64_pair_t ot = m5_bf16_to_f32_linear(v_bf16_ld_tnsr_partial_b(otc, O_tile, 71, 0, SW_L0CS));
            int5 ac0 = {0, q, h, 0, 0};
            int5 ac1 = {64, q, h, 0, 0};
            if (kv_base == 0) {
                v_f32_st_tnsr(ac0, O_acc, ot.v1);
                v_f32_st_tnsr(ac1, O_acc, ot.v2);
            } else {
                int5 ca = {0, 2, q, h, 0};
                const float64 av   = v_f32_ld_tnsr_b(ca, st, 0);
                const float64 cur0 = v_f32_ld_tnsr_b(ac0, O_acc, 0);
                const float64 cur1 = v_f32_ld_tnsr_b(ac1, O_acc, 0);
                v_f32_st_tnsr(ac0, O_acc, v_f32_mac_b(cur0, av, ot.v1));
                v_f32_st_tnsr(ac1, O_acc, v_f32_mac_b(cur1, av, ot.v2));
            }
            if (++q == Q) { q = 0; ++h; }
        }
        return;
    }

    // mode == 2: normalize O_acc[0..71, q, 0..15] / l[q, 0..15] -> attn_out[1152, q_base + q] BF16!
    const int N_out = get_dim_size(attn_out, 1);
    #pragma loop_unroll(1)
    for (int q = start[0]; q < end[0]; ++q) {
        const int gq = q_base + q;
        if (gq >= N_out) break;
        #pragma loop_unroll(1)
        for (int h = 0; h < 16; ++h) {
            int5 cl = {0, 1, q, h, 0};
            const float64 l_val = v_f32_ld_tnsr_b(cl, st, 0);
            const float64 inv_l = v_f32_sel_grt_f32_b(l_val, (float64)1e-12f, ink_recip(l_val), (float64)0.0f);
            int5 ac0 = {0, q, h, 0, 0};
            int5 ac1 = {64, q, h, 0, 0};
            const float64 o0 = v_f32_ld_tnsr_b(ac0, O_acc, SW_L0CS) * inv_l;
            const float64 o1 = v_f32_ld_tnsr_b(ac1, O_acc, SW_L0CS) * inv_l;
            const bfloat128 ob = m5_f32_pair_to_bf16_linear(o0, o1);
            int5 dc = {h * 72, gq, 0, 0, 0};
            v_bf16_st_tnsr_partial(dc, attn_out, ob, 71, 0);
        }
    }
}
