// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash MLA Q Concat: [512, T, H] (q_abs) + [64, T, H] (q_rope) -> [576, D1, D2] (q_full).
// Paired 2 contiguous output rows per work item (2 * 1152B = 2304B = 9*256B -> 100% 256B cache-line exclusive!).
//   swap_th == 0: q_full [576, T_sub, H]        (t = o1 + t_off, h = o2)
//   swap_th == 1: q_full [576, H, T_sub]        (t = o2 + t_off, h = o1)
//   swap_th == 2: q_full [576, QT, H * n_tiles] (1-shot tiled layout! QT = D1, H = t_off, tile = o2 / H, h = o2 % H, t = tile*QT + o1)
// Index space: [(T_sub * H) / 2].
void main(tensor q_abs, tensor q_rope, tensor q_full, int swap_th, int t_off)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;
    const int D1 = get_dim_size(q_full, 1);

    if (swap_th == 2) {
        const int H = t_off;
        int lin0 = start[0] << 1;
        int o2 = lin0 / D1;
        int o1 = lin0 - o2 * D1;
        int tile = o2 / H;
        int h = o2 - tile * H;
        #pragma loop_unroll(1)
        for (int wi = start[0]; wi < end[0]; ++wi) {
            #pragma loop_unroll(2)
            for (int sub = 0; sub < 2; ++sub) {
                const int ts = tile * D1 + o1;
                int5 a0 = {0,   ts, h, 0, 0}, a1 = {128, ts, h, 0, 0}, a2 = {256, ts, h, 0, 0}, a3 = {384, ts, h, 0, 0};
                int5 d0 = {0,   o1, o2, 0, 0}, d1 = {128, o1, o2, 0, 0}, d2 = {256, o1, o2, 0, 0}, d3 = {384, o1, o2, 0, 0};
                v_bf16_st_tnsr(d0, q_full, v_bf16_ld_tnsr_b(a0, q_abs, SW_L0CS));
                v_bf16_st_tnsr(d1, q_full, v_bf16_ld_tnsr_b(a1, q_abs, SW_L0CS));
                v_bf16_st_tnsr(d2, q_full, v_bf16_ld_tnsr_b(a2, q_abs, SW_L0CS));
                v_bf16_st_tnsr(d3, q_full, v_bf16_ld_tnsr_b(a3, q_abs, SW_L0CS));
                v_bf16_st_tnsr_partial((int5){512, o1, o2, 0, 0}, q_full,
                    v_bf16_ld_tnsr_partial_b((int5){0, ts, h, 0, 0}, q_rope, 63, 0, SW_L0CS), 63, 0);
                if (++o1 == D1) {
                    o1 = 0; ++o2;
                    if (++h == H) { h = 0; ++tile; }
                }
            }
        }
        return;
    }

    int lin0 = start[0] << 1;
    int o2 = lin0 / D1;
    int o1 = lin0 - o2 * D1;
    if (swap_th == 0) {
        #pragma loop_unroll(1)
        for (int wi = start[0]; wi < end[0]; ++wi) {
            #pragma loop_unroll(2)
            for (int sub = 0; sub < 2; ++sub) {
                const int ts = o1 + t_off;
                int5 a0 = {0,   ts, o2, 0, 0}, a1 = {128, ts, o2, 0, 0}, a2 = {256, ts, o2, 0, 0}, a3 = {384, ts, o2, 0, 0};
                int5 d0 = {0,   o1, o2, 0, 0}, d1 = {128, o1, o2, 0, 0}, d2 = {256, o1, o2, 0, 0}, d3 = {384, o1, o2, 0, 0};
                v_bf16_st_tnsr(d0, q_full, v_bf16_ld_tnsr_b(a0, q_abs, SW_L0CS));
                v_bf16_st_tnsr(d1, q_full, v_bf16_ld_tnsr_b(a1, q_abs, SW_L0CS));
                v_bf16_st_tnsr(d2, q_full, v_bf16_ld_tnsr_b(a2, q_abs, SW_L0CS));
                v_bf16_st_tnsr(d3, q_full, v_bf16_ld_tnsr_b(a3, q_abs, SW_L0CS));
                v_bf16_st_tnsr_partial((int5){512, o1, o2, 0, 0}, q_full,
                    v_bf16_ld_tnsr_partial_b((int5){0, ts, o2, 0, 0}, q_rope, 63, 0, SW_L0CS), 63, 0);
                if (++o1 == D1) { o1 = 0; ++o2; }
            }
        }
    } else {
        #pragma loop_unroll(1)
        for (int wi = start[0]; wi < end[0]; ++wi) {
            #pragma loop_unroll(2)
            for (int sub = 0; sub < 2; ++sub) {
                const int ts = o2 + t_off;
                int5 a0 = {0,   ts, o1, 0, 0}, a1 = {128, ts, o1, 0, 0}, a2 = {256, ts, o1, 0, 0}, a3 = {384, ts, o1, 0, 0};
                int5 d0 = {0,   o1, o2, 0, 0}, d1 = {128, o1, o2, 0, 0}, d2 = {256, o1, o2, 0, 0}, d3 = {384, o1, o2, 0, 0};
                v_bf16_st_tnsr(d0, q_full, v_bf16_ld_tnsr_b(a0, q_abs, SW_L0CS));
                v_bf16_st_tnsr(d1, q_full, v_bf16_ld_tnsr_b(a1, q_abs, SW_L0CS));
                v_bf16_st_tnsr(d2, q_full, v_bf16_ld_tnsr_b(a2, q_abs, SW_L0CS));
                v_bf16_st_tnsr(d3, q_full, v_bf16_ld_tnsr_b(a3, q_abs, SW_L0CS));
                v_bf16_st_tnsr_partial((int5){512, o1, o2, 0, 0}, q_full,
                    v_bf16_ld_tnsr_partial_b((int5){0, ts, o1, 0, 0}, q_rope, 63, 0, SW_L0CS), 63, 0);
                if (++o1 == D1) { o1 = 0; ++o2; }
            }
        }
    }
}
