// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash ULTRA-FAST Compressed Indexer Score Reduce (16H -> Monotonic I16 BF16 Keys via 1-cycle v_bf16_mac_acc32_b!).
//   - raw_is_bf16 == 0: F32 raw (decode T=1/8), writes per-token g_sc[G_tot, T].
//   - raw_is_bf16 == 1: BF16 raw (exact per-token prefill), 2-vector pipelined -> g_sc[G_tot, QT].
//   - raw_is_bf16 == 2: BF16 raw (QT=16 TILE-MAX prefill!), pools max over 16 consecutive tokens -> 16x smaller g_sc[G_tot, N_TILES]!
// Tensors (dim 0 fastest):
//   raw_f32  f32  [G_chunk, 16, QT]
//   raw_bf16 bf16 [G_chunk, 16, QT]
//   iw_f32   f32  [64, QT]
//   pos      i32  [QT]
//   g_sc     i16  [G_tot, D1_out]
// Scalar params: g_off (int), raw_is_bf16 (int: 0=f32, 1=bf16_tok, 2=bf16_tile16), t_off (int: row_off or ti_out).
// Index space: [QT * (G_chunk / 128)] for mode 0/1, or [(QT / 16) * (G_chunk / 128)] for mode 2.
#include "hy4_math_gaudi2.h"

__local__ float hy4_isr_tw[256];  // 1 KiB SLM: 16 tokens x 16 head weights for tile16 mode

static inline short128 hy4_pack_bf16_to_i16_key(bfloat128 b)
{
    const short128 s  = as_short128(b);
    const short128 nk = as_short128(as_ushort128(s) ^ (ushort128)0x7FFFu);
    short128 k = v_i16_sel_less_i16_b(s, (short128)0, nk, s);
    return v_i16_max_b(v_i16_min_b(k, (short128)32639), (short128)(-32641));
}

void main(tensor raw_f32, tensor raw_bf16, tensor iw_f32, tensor pos, tensor g_sc,
          int g_off, int raw_is_bf16, int t_off)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    const int G_chunk = raw_is_bf16 ? get_dim_size(raw_bf16, 0) : get_dim_size(raw_f32, 0);
    const int NG128 = G_chunk >> 7;
    const int64 lane = (int64)read_lane_id_4b_b();
    const int64 lane2 = lane << 1;
    const float64 neg_inf = (float64)(-1.0e30f);
    const short128 neg_key = (short128)(-32641);
    const bfloat128 zb = (bfloat128)(bf16)0.0f;
    const float128 z128 = {0};

    // FAST TILE-MAX MODE (raw_is_bf16 == 2): pools 16 tokens -> 1 tile row in g_sc[G_tot, N_TILES]!
    if (raw_is_bf16 == 2) {
        int sub = start[0] / NG128;
        int v   = start[0] - sub * NG128;
        int prev_sub = -1;
        int g_loc0 = 0;

        int wi = start[0];
        #pragma loop_unroll(1)
        for (; wi < end[0]; ) {
            const int lt0 = sub << 4;
            const int ti  = t_off + sub;
            if (sub != prev_sub) {
                prev_sub = sub;
                g_loc0 = s_i32_ld_g((__global__ int*)gen_addr((int5){lt0, 0, 0, 0, 0}, pos)) >> 2;
                #pragma loop_unroll(1)
                for (int dt = 0; dt < 16; ++dt) {
                    const int wb = dt << 4;
                    for (int h = 0; h < 16; ++h) {
                        hy4_isr_tw[wb + h] = s_f32_ld_g((__global__ float*)gen_addr((int5){h, lt0 + dt, 0, 0, 0}, iw_f32));
                    }
                }
            }

            // 2-vector (256-group) pipelined tile-max pooling
            if ((v + 1 < NG128) && (wi + 1 < end[0])) {
                const int g0 = v << 7;
                const int g1 = g0 + 128;
                const int gg0 = g_off + g0;
                const int gg1 = g_off + g1;
                int5 oc0 = {gg0, ti, 0, 0, 0};
                int5 oc1 = {gg1, ti, 0, 0, 0};
                if (gg0 >= g_loc0) {
                    v_i16_st_tnsr(oc0, g_sc, neg_key);
                    v_i16_st_tnsr(oc1, g_sc, neg_key);
                    v += 2; wi += 2;
                    if (v >= NG128) { v -= NG128; ++sub; }
                    continue;
                }

                float64 vm0a = neg_inf, vm0b = neg_inf, vm1a = neg_inf, vm1b = neg_inf;
                #pragma loop_unroll(1)
                for (int dt = 0; dt < 16; ++dt) {
                    const int lt = lt0 + dt;
                    const int wb = dt << 4;
                    float128 acc0 = z128, acc1 = z128;
                    int5 c0 = {g0, 0, lt, 0, 0}, c1 = {g1, 0, lt, 0, 0};
                    #pragma loop_unroll(1)
                    for (int h = 0; h < 16; ++h) {
                        c0[1] = h; c1[1] = h;
                        const bfloat128 r0 = v_bf16_max_b(v_bf16_ld_tnsr_b(c0, raw_bf16, SW_L0CS), zb);
                        const bfloat128 r1 = v_bf16_max_b(v_bf16_ld_tnsr_b(c1, raw_bf16, SW_L0CS), zb);
                        const bfloat128 wh = (bfloat128)(bf16)hy4_isr_tw[wb + h];
                        acc0 = v_bf16_mac_acc32_b(r0, wh, acc0, 0);
                        acc1 = v_bf16_mac_acc32_b(r1, wh, acc1, 0);
                    }
                    vm0a = v_f32_max_b(vm0a, acc0.v1); vm0b = v_f32_max_b(vm0b, acc0.v2);
                    vm1a = v_f32_max_b(vm1a, acc1.v1); vm1b = v_f32_max_b(vm1b, acc1.v2);
                }

                if (gg1 + 128 > g_loc0) {
                    vm0a = v_f32_mov_vb(neg_inf, 0, vm0a, v_i32_cmp_geq_b(lane2 + gg0,       g_loc0), 0);
                    vm0b = v_f32_mov_vb(neg_inf, 0, vm0b, v_i32_cmp_geq_b(lane2 + (gg0 + 1), g_loc0), 0);
                    vm1a = v_f32_mov_vb(neg_inf, 0, vm1a, v_i32_cmp_geq_b(lane2 + gg1,       g_loc0), 0);
                    vm1b = v_f32_mov_vb(neg_inf, 0, vm1b, v_i32_cmp_geq_b(lane2 + (gg1 + 1), g_loc0), 0);
                }
                v_i16_st_tnsr(oc0, g_sc, hy4_pack_bf16_to_i16_key(v_convert_f32_to_bf16_all_b((float64_pair_t){vm0a, vm0b})));
                v_i16_st_tnsr(oc1, g_sc, hy4_pack_bf16_to_i16_key(v_convert_f32_to_bf16_all_b((float64_pair_t){vm1a, vm1b})));
                v += 2; wi += 2;
                if (v >= NG128) { v -= NG128; ++sub; }
                continue;
            }

            const int g0 = v << 7;
            const int gg0 = g_off + g0;
            int5 oc = {gg0, ti, 0, 0, 0};
            if (gg0 >= g_loc0) {
                v_i16_st_tnsr(oc, g_sc, neg_key);
                ++wi;
                if (++v == NG128) { v = 0; ++sub; }
                continue;
            }
            float64 vma = neg_inf, vmb = neg_inf;
            #pragma loop_unroll(1)
            for (int dt = 0; dt < 16; ++dt) {
                const int lt = lt0 + dt;
                const int wb = dt << 4;
                float128 acc = z128;
                int5 c0 = {g0, 0, lt, 0, 0};
                #pragma loop_unroll(1)
                for (int h = 0; h < 16; ++h) {
                    c0[1] = h;
                    const bfloat128 r0 = v_bf16_max_b(v_bf16_ld_tnsr_b(c0, raw_bf16, SW_L0CS), zb);
                    acc = v_bf16_mac_acc32_b(r0, (bfloat128)(bf16)hy4_isr_tw[wb + h], acc, 0);
                }
                vma = v_f32_max_b(vma, acc.v1); vmb = v_f32_max_b(vmb, acc.v2);
            }
            if (gg0 + 128 > g_loc0) {
                vma = v_f32_mov_vb(neg_inf, 0, vma, v_i32_cmp_geq_b(lane2 + gg0,       g_loc0), 0);
                vmb = v_f32_mov_vb(neg_inf, 0, vmb, v_i32_cmp_geq_b(lane2 + (gg0 + 1), g_loc0), 0);
            }
            v_i16_st_tnsr(oc, g_sc, hy4_pack_bf16_to_i16_key(v_convert_f32_to_bf16_all_b((float64_pair_t){vma, vmb})));
            ++wi;
            if (++v == NG128) { v = 0; ++sub; }
        }
        return;
    }

    int t = start[0] / NG128;
    int v = start[0] - t * NG128;
    int prev_t = -1;
    int own_g = 0;
    float w[16];

    int wi = start[0];
    #pragma loop_unroll(1)
    for (; wi < end[0]; ) {
        const int tg = t + t_off;
        if (t != prev_t) {
            prev_t = t;
            int5 pc = {tg, 0, 0, 0, 0};
            own_g = s_i32_ld_g((__global__ int*)gen_addr(pc, pos)) >> 2;
            for (int h = 0; h < 16; ++h) {
                int5 wc = {h, tg, 0, 0, 0};
                w[h] = s_f32_ld_g((__global__ float*)gen_addr(wc, iw_f32));
            }
        }

        // Fast 2-vector (256-group) pipelined BF16 path using 1-cycle v_bf16_mac_acc32_b!
        if (raw_is_bf16 && (v + 1 < NG128) && (wi + 1 < end[0])) {
            const int g0 = v << 7;
            const int g1 = g0 + 128;
            const int gg0 = g_off + g0;
            const int gg1 = g_off + g1;
            int5 oc0 = {gg0, tg, 0, 0, 0};
            int5 oc1 = {gg1, tg, 0, 0, 0};
            if (gg0 >= own_g) {
                v_i16_st_tnsr(oc0, g_sc, neg_key);
                v_i16_st_tnsr(oc1, g_sc, neg_key);
                v += 2; wi += 2;
                if (v >= NG128) { v -= NG128; ++t; }
                continue;
            }

            float128 acc0 = z128, acc1 = z128;
            #pragma loop_unroll(2)
            for (int h = 0; h < 16; ++h) {
                const bfloat128 r0 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0, h, t, 0, 0}, raw_bf16, SW_L0CS), zb);
                const bfloat128 r1 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g1, h, t, 0, 0}, raw_bf16, SW_L0CS), zb);
                const bfloat128 wh = (bfloat128)(bf16)w[h];
                acc0 = v_bf16_mac_acc32_b(r0, wh, acc0, 0);
                acc1 = v_bf16_mac_acc32_b(r1, wh, acc1, 0);
            }

            if (gg1 + 128 > own_g) {
                acc0.v1 = v_f32_mov_vb(neg_inf, 0, acc0.v1, v_i32_cmp_geq_b(lane2 + gg0,       own_g), 0);
                acc0.v2 = v_f32_mov_vb(neg_inf, 0, acc0.v2, v_i32_cmp_geq_b(lane2 + (gg0 + 1), own_g), 0);
                acc1.v1 = v_f32_mov_vb(neg_inf, 0, acc1.v1, v_i32_cmp_geq_b(lane2 + gg1,       own_g), 0);
                acc1.v2 = v_f32_mov_vb(neg_inf, 0, acc1.v2, v_i32_cmp_geq_b(lane2 + (gg1 + 1), own_g), 0);
            }
            v_i16_st_tnsr(oc0, g_sc, hy4_pack_bf16_to_i16_key(v_convert_f32_to_bf16_all_b((float64_pair_t){acc0.v1, acc0.v2})));
            v_i16_st_tnsr(oc1, g_sc, hy4_pack_bf16_to_i16_key(v_convert_f32_to_bf16_all_b((float64_pair_t){acc1.v1, acc1.v2})));
            v += 2; wi += 2;
            if (v >= NG128) { v -= NG128; ++t; }
            continue;
        }

        const int g0 = v << 7;
        const int gg0 = g_off + g0;
        int5 oc = {gg0, tg, 0, 0, 0};
        if (gg0 >= own_g) {
            v_i16_st_tnsr(oc, g_sc, neg_key);
            ++wi;
            if (++v == NG128) { v = 0; ++t; }
            continue;
        }

        if (raw_is_bf16) {
            float128 acc = z128;
            #pragma loop_unroll(2)
            for (int h = 0; h < 16; ++h) {
                const bfloat128 r0 = v_bf16_max_b(v_bf16_ld_tnsr_b((int5){g0, h, t, 0, 0}, raw_bf16, SW_L0CS), zb);
                acc = v_bf16_mac_acc32_b(r0, (bfloat128)(bf16)w[h], acc, 0);
            }
            if (gg0 + 128 > own_g) {
                acc.v1 = v_f32_mov_vb(neg_inf, 0, acc.v1, v_i32_cmp_geq_b(lane2 + gg0,       own_g), 0);
                acc.v2 = v_f32_mov_vb(neg_inf, 0, acc.v2, v_i32_cmp_geq_b(lane2 + (gg0 + 1), own_g), 0);
            }
            v_i16_st_tnsr(oc, g_sc, hy4_pack_bf16_to_i16_key(v_convert_f32_to_bf16_all_b((float64_pair_t){acc.v1, acc.v2})));
        } else {
            const int g1 = g0 + 64;
            float64 a0 = 0.0f, a1 = 0.0f;
            #pragma loop_unroll(1)
            for (int h = 0; h < 16; ++h) {
                const float64 wh = (float64)w[h];
                a0 = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b((int5){g0, h, t, 0, 0}, raw_f32, SW_L0CS), 0.0f), wh, a0);
                a1 = v_f32_mac_b(v_f32_max_b(v_f32_ld_tnsr_b((int5){g1, h, t, 0, 0}, raw_f32, SW_L0CS), 0.0f), wh, a1);
            }
            if (gg0 + 128 > own_g) {
                a0 = v_f32_mov_vb(neg_inf, 0, a0, v_i32_cmp_geq_b(lane + gg0,        own_g), 0);
                a1 = v_f32_mov_vb(neg_inf, 0, a1, v_i32_cmp_geq_b(lane + (gg0 + 64), own_g), 0);
            }
            v_i16_st_tnsr(oc, g_sc, hy4_pack_bf16_to_i16_key(m5_f32_pair_to_bf16_linear(a0, a1)));
        }

        ++wi;
        if (++v == NG128) { v = 0; ++t; }
    }
}
