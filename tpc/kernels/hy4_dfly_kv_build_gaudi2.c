// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash ULTRA-FAST DFly2.1 Shared-KV + Query-Block KV Builder!
//   - Sparse (is_sparse==1, k0<2048): 4-token aligned 18x256B group gather (ZERO partial stores -> ~4x faster!)
//     places group i's 4 tokens contiguously at 4*i + 0..3 (attention is 100% permutation-invariant!).
//   - Dense (is_sparse==0) & local 7 draft tokens (k>=hist_len): exact RMSNorm + RoPE + zero pad!
// Tensors (dim 0 fastest):
//   target_kv    bf16 [576, CAP]
//   target_kv_g4 bf16 [2304, CAP/4]   (aliased view of target_kv for 18-vector aligned group gather!)
//   target_sel   i32  [2048, 8]
//   q_kv_raw     bf16 [576, 7]
//   kv_norm      bf16 [512]
//   cos_lo       f32  [64, 7]
//   sin_lo       f32  [64, 7]
//   kv_out       bf16 [576, S_bkt]
//   kv_out_g4    bf16 [2304, S_bkt/4] (aliased view of kv_out!)
//   kv_c_out     bf16 [512, S_bkt]
//   df_sel       i32  [S_bkt, 7]
// Scalar params: anchor (int), source_row (int), is_sparse (int), eps (1e-5f).
// Index space: [S_bkt / 64].
#include "hy4_math_gaudi2.h"

void main(tensor target_kv, tensor target_kv_g4, tensor target_sel, tensor q_kv_raw, tensor kv_norm,
          tensor cos_lo, tensor sin_lo, tensor kv_out, tensor kv_out_g4, tensor kv_c_out, tensor df_sel,
          int anchor, int source_row, int is_sparse, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    const int hist_len = is_sparse ? 2048 : anchor;
    const uint64 ulanes = read_lane_id_4b_b();
    const int64 lanes = (int64)ulanes;
    const bfloat128 z = (bfloat128)(bf16)0.0f;

    // 4x lane-repeat shuffle control for expanding 16 group base indices -> 64 token indices
    const uint64 grp_bit = v_u32_sel_eq_u32_b(ulanes & 8u, 0u, 0u, 0x20u);
    const uint64 exp4_u  = ((((ulanes >> 2u) & 7u) | 0x80u) | grp_bit) * 0x01010101u;
    const uchar256 exp4  = *((uchar256*)&exp4_u);

    const bfloat128 nw0 = v_bf16_ld_tnsr_b((int5){0,   0, 0, 0, 0}, kv_norm, 0);
    const bfloat128 nw1 = v_bf16_ld_tnsr_b((int5){128, 0, 0, 0, 0}, kv_norm, 0);
    const bfloat128 nw2 = v_bf16_ld_tnsr_b((int5){256, 0, 0, 0, 0}, kv_norm, 0);
    const bfloat128 nw3 = v_bf16_ld_tnsr_b((int5){384, 0, 0, 0, 0}, kv_norm, 0);

    #pragma loop_unroll(1)
    for (int blk = start[0]; blk < end[0]; ++blk) {
        const int k0 = blk << 6;
        const int64 kv = lanes + k0;

        // FAST 4-TOKEN ALIGNED SPARSE HISTORY BLOCK (k0 < 2048 -> 16 groups of 4 tokens, ZERO partial stores!)
        if (is_sparse && k0 < 2048) {
            const int g_base = k0 >> 2;  // 0, 16, 32, ..., 496
            // 1. Expand target_sel[g_base..g_base+15] -> 64 lanes of df_sel[k0..k0+63, 0..6]
            const int64 raw_b = v_i32_ld_tnsr_b((int5){g_base, source_row, 0, 0, 0}, target_sel, SW_L0CS);
            const int64 bsw   = v_i32_mov_group_b(raw_b, 0xffffffff, 63, 0);
            int64 t_exp = v_i32_mov_dual_group_all_b(raw_b, 0xffffffff, 0, 0, 0, 0, MkWrA(1, 1, 2, 2), 0);
            t_exp = v_i32_mov_dual_group_all_b(bsw, 0xffffffff, 0, 0, 0, 0, MkWrA(2, 2, 1, 1), t_exp);
            const int64 base_rep = v_i32_shuffle_b(t_exp, exp4, 0, t_exp);
            int64 hist_idx = v_i32_sel_less_i32_b(base_rep, 0, (int64)(-1), base_rep + (lanes & 3));
            if (g_base == 496) {
                const int o1 = s_i32_ld_g((__global__ int*)gen_addr((int5){512, source_row, 0, 0, 0}, target_sel));
                const int o2 = s_i32_ld_g((__global__ int*)gen_addr((int5){513, source_row, 0, 0, 0}, target_sel));
                const int o3 = s_i32_ld_g((__global__ int*)gen_addr((int5){514, source_row, 0, 0, 0}, target_sel));
                hist_idx = v_i32_mov_vb((int64)o1, 0, hist_idx, v_i32_cmp_eq_b(lanes, 61), 0);
                hist_idx = v_i32_mov_vb((int64)o2, 0, hist_idx, v_i32_cmp_eq_b(lanes, 62), 0);
                hist_idx = v_i32_mov_vb((int64)o3, 0, hist_idx, v_i32_cmp_eq_b(lanes, 63), 0);
            }
            for (int j = 0; j < 7; ++j) {
                v_i32_st_tnsr((int5){k0, j, 0, 0, 0}, df_sel, hist_idx);
            }

            // 2. Gather 16 aligned 4-token groups (18x256B loads/stores, ZERO kv_c_out writes -> strided PV!)
            #pragma loop_unroll(1)
            for (int gi = 0; gi < 16; ++gi) {
                const int i = g_base + gi;
                const int slot = s_i32_ld_g((__global__ int*)gen_addr((int5){i, source_row, 0, 0, 0}, target_sel));
                if (slot < 0) {
                    int5 dc = {0, i, 0, 0, 0};
                    #pragma loop_unroll(1)
                    for (int v = 0; v < 18; ++v) { v_bf16_st_tnsr(dc, kv_out_g4, z); dc[0] += 128; }
                } else {
                    const int g = slot >> 2;
                    int5 sc = {0, g, 0, 0, 0};
                    int5 dc = {0, i, 0, 0, 0};
                    const bfloat128 v0 = v_bf16_ld_tnsr_b(sc, target_kv_g4, SW_L0CS); sc[0] += 128;
                    const bfloat128 v1 = v_bf16_ld_tnsr_b(sc, target_kv_g4, SW_L0CS); sc[0] += 128;
                    const bfloat128 v2 = v_bf16_ld_tnsr_b(sc, target_kv_g4, SW_L0CS); sc[0] += 128;
                    const bfloat128 v3 = v_bf16_ld_tnsr_b(sc, target_kv_g4, SW_L0CS); sc[0] += 128;
                    const bfloat128 v4 = v_bf16_ld_tnsr_b(sc, target_kv_g4, SW_L0CS); sc[0] += 128;
                    const bfloat128 v5 = v_bf16_ld_tnsr_b(sc, target_kv_g4, SW_L0CS); sc[0] += 128;
                    const bfloat128 v6 = v_bf16_ld_tnsr_b(sc, target_kv_g4, SW_L0CS); sc[0] += 128;
                    const bfloat128 v7 = v_bf16_ld_tnsr_b(sc, target_kv_g4, SW_L0CS); sc[0] += 128;
                    const bfloat128 v8 = v_bf16_ld_tnsr_b(sc, target_kv_g4, SW_L0CS); sc[0] += 128;
                    v_bf16_st_tnsr(dc, kv_out_g4, v0); dc[0] += 128;
                    v_bf16_st_tnsr(dc, kv_out_g4, v1); dc[0] += 128;
                    v_bf16_st_tnsr(dc, kv_out_g4, v2); dc[0] += 128;
                    v_bf16_st_tnsr(dc, kv_out_g4, v3); dc[0] += 128;
                    v_bf16_st_tnsr(dc, kv_out_g4, v4); dc[0] += 128;
                    v_bf16_st_tnsr(dc, kv_out_g4, v5); dc[0] += 128;
                    v_bf16_st_tnsr(dc, kv_out_g4, v6); dc[0] += 128;
                    v_bf16_st_tnsr(dc, kv_out_g4, v7); dc[0] += 128;
                    v_bf16_st_tnsr(dc, kv_out_g4, v8); dc[0] += 128;
                    const bfloat128 v9  = v_bf16_ld_tnsr_b(sc, target_kv_g4, SW_L0CS); sc[0] += 128;
                    const bfloat128 v10 = v_bf16_ld_tnsr_b(sc, target_kv_g4, SW_L0CS); sc[0] += 128;
                    const bfloat128 v11 = v_bf16_ld_tnsr_b(sc, target_kv_g4, SW_L0CS); sc[0] += 128;
                    const bfloat128 v12 = v_bf16_ld_tnsr_b(sc, target_kv_g4, SW_L0CS); sc[0] += 128;
                    const bfloat128 v13 = v_bf16_ld_tnsr_b(sc, target_kv_g4, SW_L0CS); sc[0] += 128;
                    const bfloat128 v14 = v_bf16_ld_tnsr_b(sc, target_kv_g4, SW_L0CS); sc[0] += 128;
                    const bfloat128 v15 = v_bf16_ld_tnsr_b(sc, target_kv_g4, SW_L0CS); sc[0] += 128;
                    const bfloat128 v16 = v_bf16_ld_tnsr_b(sc, target_kv_g4, SW_L0CS); sc[0] += 128;
                    const bfloat128 v17 = v_bf16_ld_tnsr_b(sc, target_kv_g4, SW_L0CS);
                    v_bf16_st_tnsr(dc, kv_out_g4, v9);  dc[0] += 128;
                    v_bf16_st_tnsr(dc, kv_out_g4, v10); dc[0] += 128;
                    v_bf16_st_tnsr(dc, kv_out_g4, v11); dc[0] += 128;
                    v_bf16_st_tnsr(dc, kv_out_g4, v12); dc[0] += 128;
                    v_bf16_st_tnsr(dc, kv_out_g4, v13); dc[0] += 128;
                    v_bf16_st_tnsr(dc, kv_out_g4, v14); dc[0] += 128;
                    v_bf16_st_tnsr(dc, kv_out_g4, v15); dc[0] += 128;
                    v_bf16_st_tnsr(dc, kv_out_g4, v16); dc[0] += 128;
                    v_bf16_st_tnsr(dc, kv_out_g4, v17);
                }
            }
            continue;
        }

        // Dense history (anchor <= 2048) OR local 7 draft tokens + zero tail (k0 >= 2048)
        const bool64 is_hist = v_i32_cmp_less_b(kv, hist_len);
        const int64 qoff = kv - hist_len;
        const int64 qpos = qoff + anchor;
        for (int j = 0; j < 7; ++j) {
            const bool64 is_q = v_i32_cmp_geq_b(qoff, 0) & v_i32_cmp_leq_b(qoff, j);
            int64 val = v_i32_mov_vb(qpos, 0, (int64)(-1), is_q, 0);
            val = v_i32_mov_vb(kv, 0, val, is_hist, 0);
            v_i32_st_tnsr((int5){k0, j, 0, 0, 0}, df_sel, val);
        }

        #pragma loop_unroll(1)
        for (int s = 0; s < 64; ++s) {
            const int k = k0 + s;
            int5 d0 = {0, k, 0, 0, 0}, d1 = {128, k, 0, 0, 0};
            int5 d2 = {256, k, 0, 0, 0}, d3 = {384, k, 0, 0, 0}, d4 = {512, k, 0, 0, 0};
            if (k < hist_len) {
                int5 s0 = {0, k, 0, 0, 0}, s1 = {128, k, 0, 0, 0};
                int5 s2 = {256, k, 0, 0, 0}, s3 = {384, k, 0, 0, 0}, s4 = {512, k, 0, 0, 0};
                const bfloat128 v0 = v_bf16_ld_tnsr_b(s0, target_kv, SW_L0CS);
                const bfloat128 v1 = v_bf16_ld_tnsr_b(s1, target_kv, SW_L0CS);
                const bfloat128 v2 = v_bf16_ld_tnsr_b(s2, target_kv, SW_L0CS);
                const bfloat128 v3 = v_bf16_ld_tnsr_b(s3, target_kv, SW_L0CS);
                v_bf16_st_tnsr(d0, kv_out, v0);
                v_bf16_st_tnsr(d1, kv_out, v1);
                v_bf16_st_tnsr(d2, kv_out, v2);
                v_bf16_st_tnsr(d3, kv_out, v3);
                v_bf16_st_tnsr_partial(d4, kv_out, v_bf16_ld_tnsr_partial_b(s4, target_kv, 63, 0, SW_L0CS), 63, 0);
            } else if (k < hist_len + 7) {
                const int t = k - hist_len;
                int5 c0 = {0, t, 0, 0, 0}, c1 = {128, t, 0, 0, 0};
                int5 c2 = {256, t, 0, 0, 0}, c3 = {384, t, 0, 0, 0};
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, q_kv_raw, SW_L0CS));
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, q_kv_raw, SW_L0CS));
                const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c2, q_kv_raw, SW_L0CS));
                const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c3, q_kv_raw, SW_L0CS));
                float64 sq = v_f32_mac_b(f0.v1, f0.v1, f0.v2 * f0.v2);
                sq = v_f32_mac_b(f1.v1, f1.v1, v_f32_mac_b(f1.v2, f1.v2, sq));
                sq = v_f32_mac_b(f2.v1, f2.v1, v_f32_mac_b(f2.v2, f2.v2, sq));
                sq = v_f32_mac_b(f3.v1, f3.v1, v_f32_mac_b(f3.v2, f3.v2, sq));
                const float64 inv = m5_rsqrt64(m5_r_sum64(sq) * (1.0f / 512.0f) + eps);

                const bfloat128 y0 = v_convert_f32_to_bf16_all_b((float64_pair_t){f0.v1 * inv, f0.v2 * inv}) * nw0;
                const bfloat128 y1 = v_convert_f32_to_bf16_all_b((float64_pair_t){f1.v1 * inv, f1.v2 * inv}) * nw1;
                const bfloat128 y2 = v_convert_f32_to_bf16_all_b((float64_pair_t){f2.v1 * inv, f2.v2 * inv}) * nw2;
                const bfloat128 y3 = v_convert_f32_to_bf16_all_b((float64_pair_t){f3.v1 * inv, f3.v2 * inv}) * nw3;
                v_bf16_st_tnsr(d0, kv_out, y0);
                v_bf16_st_tnsr(d1, kv_out, y1);
                v_bf16_st_tnsr(d2, kv_out, y2);
                v_bf16_st_tnsr(d3, kv_out, y3);

                int5 rc = {512, t, 0, 0, 0}, cc = {0, t, 0, 0, 0};
                const float64_pair_t kf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_partial_b(rc, q_kv_raw, 63, 0, SW_L0CS));
                const float64 cv = v_f32_ld_tnsr_b(cc, cos_lo, 0);
                const float64 sv = v_f32_ld_tnsr_b(cc, sin_lo, 0);
                float64_pair_t kr = {kf.v1 * cv - kf.v2 * sv, kf.v2 * cv + kf.v1 * sv};
                v_bf16_st_tnsr_partial(d4, kv_out, v_convert_f32_to_bf16_all_b(kr), 63, 0);
            } else {
                v_bf16_st_tnsr(d0, kv_out, z);
                v_bf16_st_tnsr(d1, kv_out, z);
                v_bf16_st_tnsr(d2, kv_out, z);
                v_bf16_st_tnsr(d3, kv_out, z);
                v_bf16_st_tnsr_partial(d4, kv_out, z, 63, 0);
            }
        }
    }
}
