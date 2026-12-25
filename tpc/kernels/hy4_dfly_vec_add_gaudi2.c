// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash DFly2.1 Logit Add: dst[v] = base[v] + delta[v] (V = 120832, 1888 vectors of 64 F32).
// Tensors (dim 0 fastest): base f32 [V], delta f32 [V], dst f32 [V].
// Index space: [V / 64] (= 1888 across 24 TPCs -> ~3 us!).
void main(tensor base, tensor delta, tensor dst)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    #pragma loop_unroll(1)
    for (int v = start[0]; v < end[0]; ++v) {
        int5 c = {v << 6, 0, 0, 0, 0};
        const float64 a = v_f32_ld_tnsr_b(c, base, SW_L0CS);
        const float64 b = v_f32_ld_tnsr_b(c, delta, SW_L0CS);
        v_f32_st_tnsr(c, dst, a + b);
    }
}
