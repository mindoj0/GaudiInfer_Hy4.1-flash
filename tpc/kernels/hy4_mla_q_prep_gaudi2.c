// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash MLA Q Prep (t-Outer Coalesced Fast Path + ZERO Partial Stores!).
//   t_outer == 1 (Prefill T >= 48, even T, grid = [T/2]):
//     Outer loop over token-pairs (4 tokens = 2 pairs per iter when available):
//       - Loads cos_hi, sin_hi, x_sc ONCE per H heads (64x fewer scalar HBM stalls!)
//       - Reads q_raw & w_sc 100% SEQUENTIALLY across h=0..H-1 (ZERO 32 KiB stride bank conflicts!)
//       - Emits 3 FULL 256B stores to q_nope[384, T/2, H] + 1 FULL 256B store to q_rope[128, T/2, H]!
//   t_outer == 0 (Small/odd T: T <= 32, decode T=1/8, DFly T=7): keeps exact paired/odd fallback!
// Scalar params: is_fp8 (int), t_outer (int).
#include "hy4_math_gaudi2.h"

static inline bfloat128 hy4_qp_lo64_lo64(bfloat128 a, bfloat128 b)
{
    const uint64 ua = *((uint64*)&a);
    const uint64 ub = *((uint64*)&b);
    const uint64 r = v_u32_mov_dual_group_all_b(ub, 0xffffffff, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), ua);
    return *((bfloat128*)&r);
}

static inline bfloat128 hy4_qp_hi64_lo64(bfloat128 a, bfloat128 b)
{
    const uint64 ua = *((uint64*)&a);
    const uint64 ub = *((uint64*)&b);
    uint64 r = v_u32_mov_dual_group_all_b(ua, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 0, 0), (uint64)0);
    r = v_u32_mov_dual_group_all_b(ub, 0xffffffff, 0, 1, 0, 1, MkWrA(0, 0, 3, 3), r);
    return *((bfloat128*)&r);
}

static inline bfloat128 hy4_qp_hi64_hi64(bfloat128 a, bfloat128 b)
{
    const uint64 ua = *((uint64*)&a);
    const uint64 ub = *((uint64*)&b);
    const uint64 r = v_u32_mov_dual_group_all_b(ua, 0xffffffff, 2, 3, 2, 3, MkWrA(3, 3, 0, 0), ub);
    return *((bfloat128*)&r);
}

void main(tensor q_raw, tensor x_sc, tensor w_sc, tensor cos_hi, tensor sin_hi,
          tensor q_nope, tensor q_rope, int is_fp8, int t_outer)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    const int n_dim0 = get_dim_size(q_nope, 0);
    if (t_outer && n_dim0 == 384) {
        // ULTRA-FAST t-OUTER PATH (Prefill T >= 48): 64x fewer scalar x_sc loads + sequential q_raw & w_sc + 0 partial stores!
        const int H = get_dim_size(q_nope, 2);
        int tp = start[0];
        // Process 2 token-pairs (4 consecutive tokens) per outer iter -> loads w_sc HALF as often!
        #pragma loop_unroll(1)
        for (; tp + 1 < end[0]; tp += 2) {
            const int tp0 = tp, tp1 = tp + 1;
            const int t0 = tp0 << 1, t1 = t0 + 1, t2 = t0 + 2, t3 = t0 + 3;
            int5 c0 = {0, t0, 0, 0, 0}, c1 = {0, t1, 0, 0, 0}, c2 = {0, t2, 0, 0, 0}, c3 = {0, t3, 0, 0, 0};
            const float64 cv0 = v_f32_ld_tnsr_b(c0, cos_hi, 0), sv0 = v_f32_ld_tnsr_b(c0, sin_hi, 0);
            const float64 cv1 = v_f32_ld_tnsr_b(c1, cos_hi, 0), sv1 = v_f32_ld_tnsr_b(c1, sin_hi, 0);
            const float64 cv2 = v_f32_ld_tnsr_b(c2, cos_hi, 0), sv2 = v_f32_ld_tnsr_b(c2, sin_hi, 0);
            const float64 cv3 = v_f32_ld_tnsr_b(c3, cos_hi, 0), sv3 = v_f32_ld_tnsr_b(c3, sin_hi, 0);
            float64 xs0 = 1.0f, xs1 = 1.0f, xs2 = 1.0f, xs3 = 1.0f;
            if (is_fp8) {
                xs0 = (float64)s_f32_ld_g((__global__ float*)gen_addr(c0, x_sc));
                xs1 = (float64)s_f32_ld_g((__global__ float*)gen_addr(c1, x_sc));
                xs2 = (float64)s_f32_ld_g((__global__ float*)gen_addr(c2, x_sc));
                xs3 = (float64)s_f32_ld_g((__global__ float*)gen_addr(c3, x_sc));
            }

            #pragma loop_unroll(1)
            for (int h = 0; h < H; ++h) {
                const int base = h << 8;
                int5 r00 = {base, t0, 0, 0, 0}, r01 = {base + 128, t0, 0, 0, 0};
                int5 r10 = {base, t1, 0, 0, 0}, r11 = {base + 128, t1, 0, 0, 0};
                int5 r20 = {base, t2, 0, 0, 0}, r21 = {base + 128, t2, 0, 0, 0};
                int5 r30 = {base, t3, 0, 0, 0}, r31 = {base + 128, t3, 0, 0, 0};
                bfloat128 b00 = v_bf16_ld_tnsr_b(r00, q_raw, SW_L0CS), b01 = v_bf16_ld_tnsr_b(r01, q_raw, SW_L0CS);
                bfloat128 b10 = v_bf16_ld_tnsr_b(r10, q_raw, SW_L0CS), b11 = v_bf16_ld_tnsr_b(r11, q_raw, SW_L0CS);
                bfloat128 b20 = v_bf16_ld_tnsr_b(r20, q_raw, SW_L0CS), b21 = v_bf16_ld_tnsr_b(r21, q_raw, SW_L0CS);
                bfloat128 b30 = v_bf16_ld_tnsr_b(r30, q_raw, SW_L0CS), b31 = v_bf16_ld_tnsr_b(r31, q_raw, SW_L0CS);

                float64_pair_t f01 = v_convert_bf16_to_f32_all_b(b01);
                float64_pair_t f11 = v_convert_bf16_to_f32_all_b(b11);
                float64_pair_t f21 = v_convert_bf16_to_f32_all_b(b21);
                float64_pair_t f31 = v_convert_bf16_to_f32_all_b(b31);
                if (is_fp8) {
                    int5 w0 = {base, 0, 0, 0, 0}, w1 = {base + 64, 0, 0, 0, 0};
                    int5 w2 = {base + 128, 0, 0, 0, 0}, w3 = {base + 192, 0, 0, 0, 0};
                    const float64 ws0 = v_f32_ld_tnsr_b(w0, w_sc, SW_L0CS);
                    const float64 ws1 = v_f32_ld_tnsr_b(w1, w_sc, SW_L0CS);
                    const float64 ws2 = v_f32_ld_tnsr_b(w2, w_sc, SW_L0CS);
                    const float64 ws3 = v_f32_ld_tnsr_b(w3, w_sc, SW_L0CS);
                    const float64_pair_t f00 = v_convert_bf16_to_f32_all_b(b00);
                    const float64_pair_t f10 = v_convert_bf16_to_f32_all_b(b10);
                    const float64_pair_t f20 = v_convert_bf16_to_f32_all_b(b20);
                    const float64_pair_t f30 = v_convert_bf16_to_f32_all_b(b30);
                    b00 = v_convert_f32_to_bf16_all_b((float64_pair_t){(f00.v1 * xs0) * ws0, (f00.v2 * xs0) * ws1});
                    b10 = v_convert_f32_to_bf16_all_b((float64_pair_t){(f10.v1 * xs1) * ws0, (f10.v2 * xs1) * ws1});
                    b20 = v_convert_f32_to_bf16_all_b((float64_pair_t){(f20.v1 * xs2) * ws0, (f20.v2 * xs2) * ws1});
                    b30 = v_convert_f32_to_bf16_all_b((float64_pair_t){(f30.v1 * xs3) * ws0, (f30.v2 * xs3) * ws1});
                    b01 = v_convert_f32_to_bf16_all_b((float64_pair_t){(f01.v1 * xs0) * ws2, (f01.v2 * xs0) * ws3});
                    b11 = v_convert_f32_to_bf16_all_b((float64_pair_t){(f11.v1 * xs1) * ws2, (f11.v2 * xs1) * ws3});
                    b21 = v_convert_f32_to_bf16_all_b((float64_pair_t){(f21.v1 * xs2) * ws2, (f21.v2 * xs2) * ws3});
                    b31 = v_convert_f32_to_bf16_all_b((float64_pair_t){(f31.v1 * xs3) * ws2, (f31.v2 * xs3) * ws3});
                    f01 = v_convert_bf16_to_f32_all_b(b01);
                    f11 = v_convert_bf16_to_f32_all_b(b11);
                    f21 = v_convert_bf16_to_f32_all_b(b21);
                    f31 = v_convert_bf16_to_f32_all_b(b31);
                }
                const bfloat128 b01r = v_convert_f32_to_bf16_all_b((float64_pair_t){f01.v1 * cv0 - f01.v2 * sv0, f01.v2 * cv0 + f01.v1 * sv0});
                const bfloat128 b11r = v_convert_f32_to_bf16_all_b((float64_pair_t){f11.v1 * cv1 - f11.v2 * sv1, f11.v2 * cv1 + f11.v1 * sv1});
                const bfloat128 b21r = v_convert_f32_to_bf16_all_b((float64_pair_t){f21.v1 * cv2 - f21.v2 * sv2, f21.v2 * cv2 + f21.v1 * sv2});
                const bfloat128 b31r = v_convert_f32_to_bf16_all_b((float64_pair_t){f31.v1 * cv3 - f31.v2 * sv3, f31.v2 * cv3 + f31.v1 * sv3});

                int5 n00 = {0, tp0, h, 0, 0}, n01 = {128, tp0, h, 0, 0}, n02 = {256, tp0, h, 0, 0};
                int5 n10 = {0, tp1, h, 0, 0}, n11 = {128, tp1, h, 0, 0}, n12 = {256, tp1, h, 0, 0};
                int5 q0c = {0, tp0, h, 0, 0}, q1c = {0, tp1, h, 0, 0};
                v_bf16_st_tnsr(n00, q_nope, b00);
                v_bf16_st_tnsr(n01, q_nope, hy4_qp_lo64_lo64(b01r, b10));
                v_bf16_st_tnsr(n02, q_nope, hy4_qp_hi64_lo64(b10, b11r));
                v_bf16_st_tnsr(n10, q_nope, b20);
                v_bf16_st_tnsr(n11, q_nope, hy4_qp_lo64_lo64(b21r, b30));
                v_bf16_st_tnsr(n12, q_nope, hy4_qp_hi64_lo64(b30, b31r));
                v_bf16_st_tnsr(q0c, q_rope, hy4_qp_hi64_hi64(b01r, b11r));
                v_bf16_st_tnsr(q1c, q_rope, hy4_qp_hi64_hi64(b21r, b31r));
            }
        }
        for (; tp < end[0]; ++tp) {
            const int t0 = tp << 1, t1 = t0 + 1;
            int5 c0 = {0, t0, 0, 0, 0}, c1 = {0, t1, 0, 0, 0};
            const float64 cv0 = v_f32_ld_tnsr_b(c0, cos_hi, 0), sv0 = v_f32_ld_tnsr_b(c0, sin_hi, 0);
            const float64 cv1 = v_f32_ld_tnsr_b(c1, cos_hi, 0), sv1 = v_f32_ld_tnsr_b(c1, sin_hi, 0);
            float64 xs0 = 1.0f, xs1 = 1.0f;
            if (is_fp8) {
                xs0 = (float64)s_f32_ld_g((__global__ float*)gen_addr(c0, x_sc));
                xs1 = (float64)s_f32_ld_g((__global__ float*)gen_addr(c1, x_sc));
            }
            #pragma loop_unroll(1)
            for (int h = 0; h < H; ++h) {
                const int base = h << 8;
                int5 r00 = {base, t0, 0, 0, 0}, r01 = {base + 128, t0, 0, 0, 0};
                int5 r10 = {base, t1, 0, 0, 0}, r11 = {base + 128, t1, 0, 0, 0};
                bfloat128 b00 = v_bf16_ld_tnsr_b(r00, q_raw, SW_L0CS), b01 = v_bf16_ld_tnsr_b(r01, q_raw, SW_L0CS);
                bfloat128 b10 = v_bf16_ld_tnsr_b(r10, q_raw, SW_L0CS), b11 = v_bf16_ld_tnsr_b(r11, q_raw, SW_L0CS);
                float64_pair_t f01 = v_convert_bf16_to_f32_all_b(b01), f11 = v_convert_bf16_to_f32_all_b(b11);
                if (is_fp8) {
                    int5 w0 = {base, 0, 0, 0, 0}, w1 = {base + 64, 0, 0, 0, 0};
                    int5 w2 = {base + 128, 0, 0, 0, 0}, w3 = {base + 192, 0, 0, 0, 0};
                    const float64 ws0 = v_f32_ld_tnsr_b(w0, w_sc, SW_L0CS), ws1 = v_f32_ld_tnsr_b(w1, w_sc, SW_L0CS);
                    const float64 ws2 = v_f32_ld_tnsr_b(w2, w_sc, SW_L0CS), ws3 = v_f32_ld_tnsr_b(w3, w_sc, SW_L0CS);
                    const float64_pair_t f00 = v_convert_bf16_to_f32_all_b(b00), f10 = v_convert_bf16_to_f32_all_b(b10);
                    b00 = v_convert_f32_to_bf16_all_b((float64_pair_t){(f00.v1 * xs0) * ws0, (f00.v2 * xs0) * ws1});
                    b10 = v_convert_f32_to_bf16_all_b((float64_pair_t){(f10.v1 * xs1) * ws0, (f10.v2 * xs1) * ws1});
                    b01 = v_convert_f32_to_bf16_all_b((float64_pair_t){(f01.v1 * xs0) * ws2, (f01.v2 * xs0) * ws3});
                    b11 = v_convert_f32_to_bf16_all_b((float64_pair_t){(f11.v1 * xs1) * ws2, (f11.v2 * xs1) * ws3});
                    f01 = v_convert_bf16_to_f32_all_b(b01); f11 = v_convert_bf16_to_f32_all_b(b11);
                }
                const bfloat128 b01r = v_convert_f32_to_bf16_all_b((float64_pair_t){f01.v1 * cv0 - f01.v2 * sv0, f01.v2 * cv0 + f01.v1 * sv0});
                const bfloat128 b11r = v_convert_f32_to_bf16_all_b((float64_pair_t){f11.v1 * cv1 - f11.v2 * sv1, f11.v2 * cv1 + f11.v1 * sv1});
                int5 nc0 = {0, tp, h, 0, 0}, nc1 = {128, tp, h, 0, 0}, nc2 = {256, tp, h, 0, 0}, qc = {0, tp, h, 0, 0};
                v_bf16_st_tnsr(nc0, q_nope, b00);
                v_bf16_st_tnsr(nc1, q_nope, hy4_qp_lo64_lo64(b01r, b10));
                v_bf16_st_tnsr(nc2, q_nope, hy4_qp_hi64_lo64(b10, b11r));
                v_bf16_st_tnsr(qc,  q_rope, hy4_qp_hi64_hi64(b01r, b11r));
            }
        }
        return;
    }

    if (n_dim0 == 384) {
        // Small even-T paired path (T in {2, 4, 8, 16, 32}): h outer, tp inner, 0 partial stores!
        const int T2 = get_dim_size(q_nope, 1);
        int h = start[0] / T2;
        int tp = start[0] - h * T2;
        int prev_h = -1;
        float64 ws0 = 1.0f, ws1 = 1.0f, ws2 = 1.0f, ws3 = 1.0f;
        #pragma loop_unroll(1)
        for (int wi = start[0]; wi < end[0]; ++wi) {
            const int base = h << 8;
            if (h != prev_h) {
                prev_h = h;
                if (is_fp8) {
                    int5 w0 = {base, 0, 0, 0, 0}, w1 = {base + 64, 0, 0, 0, 0};
                    int5 w2 = {base + 128, 0, 0, 0, 0}, w3 = {base + 192, 0, 0, 0, 0};
                    ws0 = v_f32_ld_tnsr_b(w0, w_sc, 0); ws1 = v_f32_ld_tnsr_b(w1, w_sc, 0);
                    ws2 = v_f32_ld_tnsr_b(w2, w_sc, 0); ws3 = v_f32_ld_tnsr_b(w3, w_sc, 0);
                }
            }
            const int t0 = tp << 1, t1 = t0 + 1;
            int5 c0 = {0, t0, 0, 0, 0}, c1 = {0, t1, 0, 0, 0};
            const float64 cv0 = v_f32_ld_tnsr_b(c0, cos_hi, 0), sv0 = v_f32_ld_tnsr_b(c0, sin_hi, 0);
            const float64 cv1 = v_f32_ld_tnsr_b(c1, cos_hi, 0), sv1 = v_f32_ld_tnsr_b(c1, sin_hi, 0);
            int5 r00 = {base, t0, 0, 0, 0}, r01 = {base + 128, t0, 0, 0, 0};
            int5 r10 = {base, t1, 0, 0, 0}, r11 = {base + 128, t1, 0, 0, 0};
            bfloat128 b00 = v_bf16_ld_tnsr_b(r00, q_raw, SW_L0CS), b01 = v_bf16_ld_tnsr_b(r01, q_raw, SW_L0CS);
            bfloat128 b10 = v_bf16_ld_tnsr_b(r10, q_raw, SW_L0CS), b11 = v_bf16_ld_tnsr_b(r11, q_raw, SW_L0CS);
            float64_pair_t f01 = v_convert_bf16_to_f32_all_b(b01), f11 = v_convert_bf16_to_f32_all_b(b11);
            if (is_fp8) {
                const float64 xs0 = (float64)s_f32_ld_g((__global__ float*)gen_addr(c0, x_sc));
                const float64 xs1 = (float64)s_f32_ld_g((__global__ float*)gen_addr(c1, x_sc));
                const float64_pair_t f00 = v_convert_bf16_to_f32_all_b(b00), f10 = v_convert_bf16_to_f32_all_b(b10);
                b00 = v_convert_f32_to_bf16_all_b((float64_pair_t){(f00.v1 * xs0) * ws0, (f00.v2 * xs0) * ws1});
                b10 = v_convert_f32_to_bf16_all_b((float64_pair_t){(f10.v1 * xs1) * ws0, (f10.v2 * xs1) * ws1});
                b01 = v_convert_f32_to_bf16_all_b((float64_pair_t){(f01.v1 * xs0) * ws2, (f01.v2 * xs0) * ws3});
                b11 = v_convert_f32_to_bf16_all_b((float64_pair_t){(f11.v1 * xs1) * ws2, (f11.v2 * xs1) * ws3});
                f01 = v_convert_bf16_to_f32_all_b(b01); f11 = v_convert_bf16_to_f32_all_b(b11);
            }
            const bfloat128 b01r = v_convert_f32_to_bf16_all_b((float64_pair_t){f01.v1 * cv0 - f01.v2 * sv0, f01.v2 * cv0 + f01.v1 * sv0});
            const bfloat128 b11r = v_convert_f32_to_bf16_all_b((float64_pair_t){f11.v1 * cv1 - f11.v2 * sv1, f11.v2 * cv1 + f11.v1 * sv1});
            int5 nc0 = {0, tp, h, 0, 0}, nc1 = {128, tp, h, 0, 0}, nc2 = {256, tp, h, 0, 0}, qc = {0, tp, h, 0, 0};
            v_bf16_st_tnsr(nc0, q_nope, b00);
            v_bf16_st_tnsr(nc1, q_nope, hy4_qp_lo64_lo64(b01r, b10));
            v_bf16_st_tnsr(nc2, q_nope, hy4_qp_hi64_lo64(b10, b11r));
            v_bf16_st_tnsr(qc,  q_rope, hy4_qp_hi64_hi64(b01r, b11r));
            if (++tp == T2) { tp = 0; ++h; }
        }
        return;
    }

    // Odd-T fallback (decode T=1, DFly T=7)
    const int T = get_dim_size(q_nope, 1);
    int prev_h = -1;
    float64 ws0 = 1.0f, ws1 = 1.0f, ws2 = 1.0f, ws3 = 1.0f;
    #pragma loop_unroll(1)
    for (int wi = start[0]; wi < end[0]; ++wi) {
        for (int sub = 0; sub < 2; ++sub) {
            const int lin = (wi << 1) + sub;
            const int h = lin / T;
            const int t = lin - h * T;
            const int base = h << 8;
            if (h != prev_h) {
                prev_h = h;
                if (is_fp8) {
                    int5 w0 = {base, 0, 0, 0, 0}, w1 = {base + 64, 0, 0, 0, 0};
                    int5 w2 = {base + 128, 0, 0, 0, 0}, w3 = {base + 192, 0, 0, 0, 0};
                    ws0 = v_f32_ld_tnsr_b(w0, w_sc, 0); ws1 = v_f32_ld_tnsr_b(w1, w_sc, 0);
                    ws2 = v_f32_ld_tnsr_b(w2, w_sc, 0); ws3 = v_f32_ld_tnsr_b(w3, w_sc, 0);
                }
            }
            int5 cc = {0, t, 0, 0, 0};
            const float64 cv = v_f32_ld_tnsr_b(cc, cos_hi, 0), sv = v_f32_ld_tnsr_b(cc, sin_hi, 0);
            float64 xs = 1.0f;
            if (is_fp8) xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(cc, x_sc));
            int5 rc0 = {base, t, 0, 0, 0}, rc1 = {base + 128, t, 0, 0, 0};
            bfloat128 b0 = v_bf16_ld_tnsr_b(rc0, q_raw, SW_L0CS), b1 = v_bf16_ld_tnsr_b(rc1, q_raw, SW_L0CS);
            float64_pair_t f1 = v_convert_bf16_to_f32_all_b(b1);
            if (is_fp8) {
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(b0);
                b0 = v_convert_f32_to_bf16_all_b((float64_pair_t){(f0.v1 * xs) * ws0, (f0.v2 * xs) * ws1});
                b1 = v_convert_f32_to_bf16_all_b((float64_pair_t){(f1.v1 * xs) * ws2, (f1.v2 * xs) * ws3});
                f1 = v_convert_bf16_to_f32_all_b(b1);
            }
            const bfloat128 b1r = v_convert_f32_to_bf16_all_b((float64_pair_t){f1.v1 * cv - f1.v2 * sv, f1.v2 * cv + f1.v1 * sv});
            int5 nc0 = {0, t, h, 0, 0}, nc1 = {128, t, h, 0, 0};
            v_bf16_st_tnsr(nc0, q_nope, b0);
            v_bf16_st_tnsr_partial(nc1, q_nope, b1r, 63, 0);
            bfloat128 qr = v_bf16_mov_dual_group_b(b1r, 0xffffffff, 2, 0, MkWr(1, 1), b1r);
            qr = v_bf16_mov_dual_group_b(b1r, 0xffffffff, 3, 1, MkWr(1, 1), qr);
            int5 qc = {0, t, h, 0, 0};
            v_bf16_st_tnsr_partial(qc, q_rope, qr, 63, 0);
        }
    }
}
