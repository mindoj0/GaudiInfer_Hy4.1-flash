// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Fused DFly2.1 Logit Add + 24-TPC Stage-0 Argmax (V = 120832, 1888 vectors of 64 F32).
// Computes x = base[v] + delta[v] once across 24 TPCs, optionally writes dst[v] = x (write_dst != 0),
// and reduces exact lower-index tie-break argmax partials into part_val[64, 1] / part_idx[64, 1].
// Eliminates separate dfly_vec_add launch + SOB barrier + 483 KiB write on greedy steps!
// Tensors (dim 0 fastest):
//   base     f32 [V]
//   delta    f32 [V]
//   dst      f32 [V]
//   part_val f32 [64, 1]
//   part_idx i32 [64, 1]
// Scalar param: write_dst (int: 0=skip dst store, 1=store dst=base+delta).
// Index space: [24].
#include "hy4_math_gaudi2.h"

void main(tensor base, tensor delta, tensor dst, tensor part_val, tensor part_idx, int write_dst)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    const int V   = get_dim_size(base, 0);
    const int NV  = V >> 6;
    const int per = (NV + 23) / 24;
    const uint64 ulanes = read_lane_id_4b_b();
    const int64  lanes  = (int64)ulanes;
    const uint64 l8  = ulanes & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    for (int tid = start[0]; tid < end[0]; ++tid) {
        const int v0 = tid * per;
        int v1 = v0 + per;
        if (v1 > NV) v1 = NV;

        float64 bval = (float64)(-3.402823466e+38f);
        int64   bidx = 0;

        if (write_dst) {
            #pragma loop_unroll(1)
            for (int v = v0; v < v1; ++v) {
                const int o = v << 6;
                int5 c = {o, 0, 0, 0, 0};
                const float64 x = v_f32_ld_tnsr_b(c, base, SW_L0CS) + v_f32_ld_tnsr_b(c, delta, SW_L0CS);
                v_f32_st_tnsr(c, dst, x);
                bidx = v_i32_sel_grt_f32_b(x, bval, lanes + o, bidx);
                bval = v_f32_max_b(x, bval);
            }
        } else {
            #pragma loop_unroll(1)
            for (int v = v0; v < v1; ++v) {
                const int o = v << 6;
                int5 c = {o, 0, 0, 0, 0};
                const float64 x = v_f32_ld_tnsr_b(c, base, SW_L0CS) + v_f32_ld_tnsr_b(c, delta, SW_L0CS);
                bidx = v_i32_sel_grt_f32_b(x, bval, lanes + o, bidx);
                bval = v_f32_max_b(x, bval);
            }
        }

        const float64 rmax = hy4_r_max64(bval, c4, c2, c1);
        int64 mn = v_i32_sel_eq_f32_b(bval, rmax, bidx, 0x7fffffff);
        mn = v_i32_min_b(mn, v_i32_mov_dual_group_all_b(mn, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
        mn = v_i32_min_b(mn, v_i32_mov_dual_group_all_b(mn, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
        mn = v_i32_min_b(mn, v_i32_mov_group_b(mn, 0xffffffff, 63, 0));
        mn = v_i32_min_b(mn, v_i32_shuffle_b(mn, c4, 0, mn));
        mn = v_i32_min_b(mn, v_i32_shuffle_b(mn, c2, 0, mn));
        mn = v_i32_min_b(mn, v_i32_shuffle_b(mn, c1, 0, mn));

        int5 pc = {tid, 0, 0, 0, 0};
        v_f32_st_tnsr_partial(pc, part_val, rmax, 0, 0);
        v_i32_st_tnsr_partial(pc, part_idx, mn,   0, 0);
    }
}
