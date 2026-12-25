// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash 24-TPC 2-Stage Full-Vocab F32 Argmax (V = 120832, 1888 vectors of 64 F32).
// Mode 0 (grid [24]): 24 TPCs scan V/24 in parallel -> part_val[64, T] + part_idx[64, T] (SRAM!).
// Mode 1 (grid [1]):  1 TPC merges 24 partials -> out_idx[T] + out_val[T].
// 100% vectorized, lower-index tie-break, ~10x faster on T=1 decode & all 7 DFly2.1 LC steps!
// Tensors (dim 0 fastest): logits f32 [V, T], part_val f32 [64, T], part_idx i32 [64, T], out_idx i32 [T], out_val f32 [T].
// Scalar param: mode (0=part, 1=reduce).
#include "hy4_math_gaudi2.h"

void main(tensor logits, tensor part_val, tensor part_idx, tensor out_idx, tensor out_val, int mode)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;
    const int V = get_dim_size(logits, 0);
    const int T = get_dim_size(logits, 1);

    if (mode == 0) {
        const int NV = V >> 6;
        const int per = (NV + 23) / 24;
        const int64 lanes = (int64)read_lane_id_4b_b();
        for (int tid = start[0]; tid < end[0]; ++tid) {
            const int v0 = tid * per;
            int v1 = v0 + per;
            if (v1 > NV) v1 = NV;
            for (int t = 0; t < T; ++t) {
                float64 bval = (float64)(-3.402823466e+38f);
                int64   bidx = 0;
                #pragma loop_unroll(1)
                for (int v = v0; v < v1; ++v) {
                    const int o = v << 6;
                    int5 c = {o, t, 0, 0, 0};
                    const float64 x = v_f32_ld_tnsr_b(c, logits, SW_L0CS);
                    bidx = v_i32_sel_grt_f32_b(x, bval, lanes + o, bidx);
                    bval = v_f32_max_b(x, bval);
                }
                const float64 rmax = m5_r_max64(bval);
                const int64 cand = v_i32_sel_eq_f32_b(bval, rmax, bidx, 0x7fffffff);
                int64 mn = cand;
                mn = v_i32_min_b(mn, v_i32_mov_dual_group_all_b(mn, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
                mn = v_i32_min_b(mn, v_i32_mov_dual_group_all_b(mn, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
                mn = v_i32_min_b(mn, v_i32_mov_group_b(mn, 0xffffffff, 63, 0));
                const int64 a = v_i32_min_b(v_i32_shuffle_b(mn, (uchar256)0x80, 0, mn), v_i32_shuffle_b(mn, (uchar256)0x81, 0, mn));
                const int64 b = v_i32_min_b(v_i32_shuffle_b(mn, (uchar256)0x82, 0, mn), v_i32_shuffle_b(mn, (uchar256)0x83, 0, mn));
                const int64 c = v_i32_min_b(v_i32_shuffle_b(mn, (uchar256)0x84, 0, mn), v_i32_shuffle_b(mn, (uchar256)0x85, 0, mn));
                const int64 d = v_i32_min_b(v_i32_shuffle_b(mn, (uchar256)0x86, 0, mn), v_i32_shuffle_b(mn, (uchar256)0x87, 0, mn));
                const int64 rmin = v_i32_min_b(v_i32_min_b(a, b), v_i32_min_b(c, d));

                int5 pc = {tid, t, 0, 0, 0};
                v_f32_st_tnsr_partial(pc, part_val, rmax, 0, 0);
                v_i32_st_tnsr_partial(pc, part_idx, rmin, 0, 0);
            }
        }
    } else if (start[0] == 0) {
        const int64 lanes = (int64)read_lane_id_4b_b();
        const bool64 valid = v_i32_cmp_less_b(lanes, 24);
        for (int t = 0; t < T; ++t) {
            int5 pc = {0, t, 0, 0, 0};
            const float64 pv = v_f32_mov_vb(v_f32_ld_tnsr_b(pc, part_val, 0), 0, (float64)(-3.402823466e+38f), valid, 0);
            const int64   pi = v_i32_mov_vb(v_i32_ld_tnsr_b(pc, part_idx, 0), 0, 0x7fffffff, valid, 0);
            const float64 rmax = m5_r_max64(pv);
            const int64 cand = v_i32_sel_eq_f32_b(pv, rmax, pi, 0x7fffffff);
            int64 mn = cand;
            mn = v_i32_min_b(mn, v_i32_mov_dual_group_all_b(mn, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
            mn = v_i32_min_b(mn, v_i32_mov_dual_group_all_b(mn, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
            mn = v_i32_min_b(mn, v_i32_mov_group_b(mn, 0xffffffff, 63, 0));
            const int64 a = v_i32_min_b(v_i32_shuffle_b(mn, (uchar256)0x80, 0, mn), v_i32_shuffle_b(mn, (uchar256)0x81, 0, mn));
            const int64 b = v_i32_min_b(v_i32_shuffle_b(mn, (uchar256)0x82, 0, mn), v_i32_shuffle_b(mn, (uchar256)0x83, 0, mn));
            const int64 c = v_i32_min_b(v_i32_shuffle_b(mn, (uchar256)0x84, 0, mn), v_i32_shuffle_b(mn, (uchar256)0x85, 0, mn));
            const int64 d = v_i32_min_b(v_i32_shuffle_b(mn, (uchar256)0x86, 0, mn), v_i32_shuffle_b(mn, (uchar256)0x87, 0, mn));
            const int64 rmin = v_i32_min_b(v_i32_min_b(a, b), v_i32_min_b(c, d));

            int5 oc = {t, 0, 0, 0, 0};
            v_i32_st_tnsr_partial(oc, out_idx, rmin, 0, 0);
            v_f32_st_tnsr_partial(oc, out_val, rmax, 0, 0);
        }
    }
}
