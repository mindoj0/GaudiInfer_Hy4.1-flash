// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash MLA Context Slice Copy / Transpose:
//   swap_th == 0: src bf16 [512, B, H]        -> dst bf16 [512, T, H] at t = t_off + b
//   swap_th == 1: src bf16 [512, H, B]        -> dst bf16 [512, T, H] at t = t_off + b
//   swap_th == 2: src bf16 [512, QT, H*n_til] -> dst bf16 [512, T, H] (1-shot tiled unpack! H = t_off)
// Scalar params: swap_th (int), t_off (int). Index space: [B * H] (or [T * H] for swap_th==2).
void main(tensor src, tensor dst, int swap_th, int t_off)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    if (swap_th == 2) {
        const int QT = get_dim_size(src, 1);
        const int H  = t_off;
        int s2 = start[0] / QT;
        int s1 = start[0] - s2 * QT;
        int tile = s2 / H;
        int h = s2 - tile * H;
        #pragma loop_unroll(1)
        for (int wi = start[0]; wi < end[0]; ++wi) {
            const int t = tile * QT + s1;
            int5 sc = {0, s1, s2, 0, 0};
            int5 dc = {0, t,  h,  0, 0};
            v_bf16_st_tnsr(dc, dst, v_bf16_ld_tnsr_b(sc, src, SW_L0CS)); sc[0] += 128; dc[0] += 128;
            v_bf16_st_tnsr(dc, dst, v_bf16_ld_tnsr_b(sc, src, SW_L0CS)); sc[0] += 128; dc[0] += 128;
            v_bf16_st_tnsr(dc, dst, v_bf16_ld_tnsr_b(sc, src, SW_L0CS)); sc[0] += 128; dc[0] += 128;
            v_bf16_st_tnsr(dc, dst, v_bf16_ld_tnsr_b(sc, src, SW_L0CS));
            if (++s1 == QT) {
                s1 = 0; ++s2;
                if (++h == H) { h = 0; ++tile; }
            }
        }
        return;
    }

    const int H = swap_th ? get_dim_size(src, 1) : get_dim_size(src, 2);
    int b = start[0] / H;
    int h = start[0] - b * H;
    #pragma loop_unroll(1)
    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int s1 = swap_th ? h : b;
        const int s2 = swap_th ? b : h;
        const int t = t_off + b;
        int5 s0 = {0,   s1, s2, 0, 0}, s1c = {128, s1, s2, 0, 0}, s2c = {256, s1, s2, 0, 0}, s3c = {384, s1, s2, 0, 0};
        int5 d0 = {0,   t,  h,  0, 0}, d1c = {128, t,  h,  0, 0}, d2c = {256, t,  h,  0, 0}, d3c = {384, t,  h,  0, 0};
        v_bf16_st_tnsr(d0,  dst, v_bf16_ld_tnsr_b(s0,  src, SW_L0CS));
        v_bf16_st_tnsr(d1c, dst, v_bf16_ld_tnsr_b(s1c, src, SW_L0CS));
        v_bf16_st_tnsr(d2c, dst, v_bf16_ld_tnsr_b(s2c, src, SW_L0CS));
        v_bf16_st_tnsr(d3c, dst, v_bf16_ld_tnsr_b(s3c, src, SW_L0CS));
        if (++h == H) { h = 0; ++b; }
    }
}
