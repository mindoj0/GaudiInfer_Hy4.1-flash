// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash On-Device 4-Stream Embedding Broadcast: src[3072, T] BF16 -> dst[12288, T] BF16 (4 identical copies).
// Cuts Card 0 entry PCIe H2D transfer 4x (100.6 MB -> 25.1 MB per 4K chunk -> saves ~14-25 ms on Thunderbolt!).
// Tensors (dim 0 fastest):
//   src  bf16 [3072, T]
//   dst  bf16 [12288, T]
// Index space: [T * 6] (each WI copies 4 contiguous 128-bf16 vectors = 1 KiB -> 4x 1 KiB stores across 4 streams).
void main(tensor src, tensor dst)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    int t = start[0] / 6;
    int b = start[0] - t * 6;
    #pragma loop_unroll(1)
    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int d0 = b << 9;  // b * 512
        int5 sc = {d0, t, 0, 0, 0};
        const bfloat128 v0 = v_bf16_ld_tnsr_b(sc, src, SW_L0CS); sc[0] += 128;
        const bfloat128 v1 = v_bf16_ld_tnsr_b(sc, src, SW_L0CS); sc[0] += 128;
        const bfloat128 v2 = v_bf16_ld_tnsr_b(sc, src, SW_L0CS); sc[0] += 128;
        const bfloat128 v3 = v_bf16_ld_tnsr_b(sc, src, SW_L0CS);

        int5 dc0 = {d0,        t, 0, 0, 0};
        int5 dc1 = {d0 + 3072, t, 0, 0, 0};
        int5 dc2 = {d0 + 6144, t, 0, 0, 0};
        int5 dc3 = {d0 + 9216, t, 0, 0, 0};
        v_bf16_st_tnsr(dc0, dst, v0); dc0[0] += 128;
        v_bf16_st_tnsr(dc0, dst, v1); dc0[0] += 128;
        v_bf16_st_tnsr(dc0, dst, v2); dc0[0] += 128;
        v_bf16_st_tnsr(dc0, dst, v3);

        v_bf16_st_tnsr(dc1, dst, v0); dc1[0] += 128;
        v_bf16_st_tnsr(dc1, dst, v1); dc1[0] += 128;
        v_bf16_st_tnsr(dc1, dst, v2); dc1[0] += 128;
        v_bf16_st_tnsr(dc1, dst, v3);

        v_bf16_st_tnsr(dc2, dst, v0); dc2[0] += 128;
        v_bf16_st_tnsr(dc2, dst, v1); dc2[0] += 128;
        v_bf16_st_tnsr(dc2, dst, v2); dc2[0] += 128;
        v_bf16_st_tnsr(dc2, dst, v3);

        v_bf16_st_tnsr(dc3, dst, v0); dc3[0] += 128;
        v_bf16_st_tnsr(dc3, dst, v1); dc3[0] += 128;
        v_bf16_st_tnsr(dc3, dst, v2); dc3[0] += 128;
        v_bf16_st_tnsr(dc3, dst, v3);

        if (++b == 6) { b = 0; ++t; }
    }
}
