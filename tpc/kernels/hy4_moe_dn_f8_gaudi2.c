// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Decode (T<=8) High-Bandwidth Native FP8-MAC MoE Down-Proj (K=1536, N=1536).
// Uses L0D-prefetched packed u32 scalar activation loads (s_u32_ld_g_inc + scalar minifloat MAC broadcast)
// + 16-deep (cnt=1,2) / 8-deep (cnt=3,4) w2_f8 HBM streaming with zero VRF spills.
// Tensors (dim 0 fastest):
//   act_f8    f8   [1536, 16, T]
//   act_sc    f32  [64, 6, 16, T]
//   u_exp     i32  [129]
//   u_cnt     i32  [128]
//   u_tok     i32  [4, 128]
//   u_slot    i32  [4, 128]
//   w2_f8     f8   [1536, 1536, 512]
//   w2_sc_tpc f32  [1536, 512]
//   ys        bf16 [1536, 16, T]
// Index space: [24] (24 persistent TPCs).
#include "hy4_math_gaudi2.h"

static inline minifloat hy4_dn_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

static inline void hy4_prefetch_act1536(tensor act_f8, int slot, int tok) {
    int5 pc = {0, slot, tok, 0, 0};
    #pragma loop_unroll(6)
    for (int pf = 0; pf < 6; ++pf) {
        prefetch((__global__ void*)gen_addr(pc, act_f8));
        pc[0] += 256;
    }
}

#define HY4_DN_M1_S4(WA, WB, WC, WD, PV, DO_W) do { \
    if (DO_W) { c0[1] += 4; c1[1] += 4; c2[1] += 4; c3[1] += 4; } \
    b0a = v_f8_mac_acc32_b((WA), hy4_dn_b2f8((PV)),       b0a, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(c0, w2_f8, SW_L0CS); \
    b0b = v_f8_mac_acc32_b((WB), hy4_dn_b2f8((PV) >> 8),  b0b, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(c1, w2_f8, SW_L0CS); \
    b0a = v_f8_mac_acc32_b((WC), hy4_dn_b2f8((PV) >> 16), b0a, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(c2, w2_f8, SW_L0CS); \
    b0b = v_f8_mac_acc32_b((WD), hy4_dn_b2f8((PV) >> 24), b0b, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(c3, w2_f8, SW_L0CS); \
} while (0)

#define HY4_DN_M2_S4(WA, WB, WC, WD, PA, PB, DO_W) do { \
    if (DO_W) { c0[1] += 4; c1[1] += 4; c2[1] += 4; c3[1] += 4; } \
    const minifloat _a0 = hy4_dn_b2f8((PA)),       _b0 = hy4_dn_b2f8((PB)); \
    b0 = v_f8_mac_acc32_b((WA), _a0, b0, 0); b1 = v_f8_mac_acc32_b((WA), _b0, b1, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(c0, w2_f8, SW_L0CS); \
    const minifloat _a1 = hy4_dn_b2f8((PA) >> 8),  _b1 = hy4_dn_b2f8((PB) >> 8); \
    b0 = v_f8_mac_acc32_b((WB), _a1, b0, 0); b1 = v_f8_mac_acc32_b((WB), _b1, b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(c1, w2_f8, SW_L0CS); \
    const minifloat _a2 = hy4_dn_b2f8((PA) >> 16), _b2 = hy4_dn_b2f8((PB) >> 16); \
    b0 = v_f8_mac_acc32_b((WC), _a2, b0, 0); b1 = v_f8_mac_acc32_b((WC), _b2, b1, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(c2, w2_f8, SW_L0CS); \
    const minifloat _a3 = hy4_dn_b2f8((PA) >> 24), _b3 = hy4_dn_b2f8((PB) >> 24); \
    b0 = v_f8_mac_acc32_b((WD), _a3, b0, 0); b1 = v_f8_mac_acc32_b((WD), _b3, b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(c3, w2_f8, SW_L0CS); \
} while (0)

#define HY4_DN_M3_S4(WA, WB, WC, WD, P0, P1, P2, DO_W) do { \
    if (DO_W) { c0[1] += 4; c1[1] += 4; c2[1] += 4; c3[1] += 4; } \
    const unsigned int _q0 = (P0), _q1 = (P1), _q2 = (P2); \
    b0 = v_f8_mac_acc32_b((WA), hy4_dn_b2f8(_q0),       b0, 0); b1 = v_f8_mac_acc32_b((WA), hy4_dn_b2f8(_q1),       b1, 0); \
    b2 = v_f8_mac_acc32_b((WA), hy4_dn_b2f8(_q2),       b2, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(c0, w2_f8, SW_L0CS); \
    b0 = v_f8_mac_acc32_b((WB), hy4_dn_b2f8(_q0 >> 8),  b0, 0); b1 = v_f8_mac_acc32_b((WB), hy4_dn_b2f8(_q1 >> 8),  b1, 0); \
    b2 = v_f8_mac_acc32_b((WB), hy4_dn_b2f8(_q2 >> 8),  b2, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(c1, w2_f8, SW_L0CS); \
    b0 = v_f8_mac_acc32_b((WC), hy4_dn_b2f8(_q0 >> 16), b0, 0); b1 = v_f8_mac_acc32_b((WC), hy4_dn_b2f8(_q1 >> 16), b1, 0); \
    b2 = v_f8_mac_acc32_b((WC), hy4_dn_b2f8(_q2 >> 16), b2, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(c2, w2_f8, SW_L0CS); \
    b0 = v_f8_mac_acc32_b((WD), hy4_dn_b2f8(_q0 >> 24), b0, 0); b1 = v_f8_mac_acc32_b((WD), hy4_dn_b2f8(_q1 >> 24), b1, 0); \
    b2 = v_f8_mac_acc32_b((WD), hy4_dn_b2f8(_q2 >> 24), b2, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(c3, w2_f8, SW_L0CS); \
} while (0)

#define HY4_DN_M4_S4(WA, WB, WC, WD, P0, P1, P2, P3, DO_W) do { \
    if (DO_W) { c0[1] += 4; c1[1] += 4; c2[1] += 4; c3[1] += 4; } \
    const unsigned int _q0 = (P0), _q1 = (P1), _q2 = (P2), _q3 = (P3); \
    b0 = v_f8_mac_acc32_b((WA), hy4_dn_b2f8(_q0),       b0, 0); b1 = v_f8_mac_acc32_b((WA), hy4_dn_b2f8(_q1),       b1, 0); \
    b2 = v_f8_mac_acc32_b((WA), hy4_dn_b2f8(_q2),       b2, 0); b3 = v_f8_mac_acc32_b((WA), hy4_dn_b2f8(_q3),       b3, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(c0, w2_f8, SW_L0CS); \
    b0 = v_f8_mac_acc32_b((WB), hy4_dn_b2f8(_q0 >> 8),  b0, 0); b1 = v_f8_mac_acc32_b((WB), hy4_dn_b2f8(_q1 >> 8),  b1, 0); \
    b2 = v_f8_mac_acc32_b((WB), hy4_dn_b2f8(_q2 >> 8),  b2, 0); b3 = v_f8_mac_acc32_b((WB), hy4_dn_b2f8(_q3 >> 8),  b3, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(c1, w2_f8, SW_L0CS); \
    b0 = v_f8_mac_acc32_b((WC), hy4_dn_b2f8(_q0 >> 16), b0, 0); b1 = v_f8_mac_acc32_b((WC), hy4_dn_b2f8(_q1 >> 16), b1, 0); \
    b2 = v_f8_mac_acc32_b((WC), hy4_dn_b2f8(_q2 >> 16), b2, 0); b3 = v_f8_mac_acc32_b((WC), hy4_dn_b2f8(_q3 >> 16), b3, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(c2, w2_f8, SW_L0CS); \
    b0 = v_f8_mac_acc32_b((WD), hy4_dn_b2f8(_q0 >> 24), b0, 0); b1 = v_f8_mac_acc32_b((WD), hy4_dn_b2f8(_q1 >> 24), b1, 0); \
    b2 = v_f8_mac_acc32_b((WD), hy4_dn_b2f8(_q2 >> 24), b2, 0); b3 = v_f8_mac_acc32_b((WD), hy4_dn_b2f8(_q3 >> 24), b3, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(c3, w2_f8, SW_L0CS); \
} while (0)

__local__ float64 hy4_dn_vlm[4][4];

void main(tensor act_f8, tensor act_sc, tensor u_exp, tensor u_cnt, tensor u_tok, tensor u_slot,
          tensor w2_f8, tensor w2_sc_tpc, tensor ys)
{
    const int tid = get_index_space_offset()[0];
    int5 uend = {128, 0, 0, 0, 0};
    int U = s_i32_ld_g((__global__ int*)gen_addr(uend, u_exp));
    if (U <= 0) return;
    if (U > 128) U = 128;

    const int total = U * 6;
    const int n_waves = (total + 23) / 24;
    #pragma loop_unroll(1)
    for (int wave = 0; wave < n_waves; ++wave) {
        const int rev = (wave ^ (wave >> 1)) & 1;
        const int wi = wave * 24 + (rev ? (23 - tid) : tid);
        if (wi >= total) continue;

        const int u = wi / 6;
        const int g = wi - u * 6;
        int5 uc = {u, 0, 0, 0, 0};
        const int e   = s_i32_ld_g((__global__ int*)gen_addr(uc, u_exp));
        const int cnt = s_i32_ld_g((__global__ int*)gen_addr(uc, u_cnt));

        int ts[4], js[4];
        for (int q = 0; q < cnt; ++q) {
            int5 tc = {q, u, 0, 0, 0};
            ts[q] = s_i32_ld_g((__global__ int*)gen_addr(tc, u_tok));
            js[q] = s_i32_ld_g((__global__ int*)gen_addr(tc, u_slot));
            hy4_prefetch_act1536(act_f8, js[q], ts[q]);
            hy4_dn_vlm[q][0] = 0.0f; hy4_dn_vlm[q][1] = 0.0f;
            hy4_dn_vlm[q][2] = 0.0f; hy4_dn_vlm[q][3] = 0.0f;
        }

        const int n0 = g << 8;

        #pragma loop_unroll(1)
        for (int kg = 0; kg < 6; ++kg) {
            const int k_base = kg << 8;
            int5 c0 = {n0, k_base + 0, e, 0, 0}, c1 = {n0, k_base + 1, e, 0, 0};
            int5 c2 = {n0, k_base + 2, e, 0, 0}, c3 = {n0, k_base + 3, e, 0, 0};
            float256 b0 = {0}, b1 = {0}, b2 = {0}, b3 = {0};

            if (cnt == 1) {
                minifloat256 w0  = v_f8_ld_tnsr_b(c0, w2_f8, SW_L0CS), w1  = v_f8_ld_tnsr_b(c1, w2_f8, SW_L0CS);
                minifloat256 w2  = v_f8_ld_tnsr_b(c2, w2_f8, SW_L0CS), w3  = v_f8_ld_tnsr_b(c3, w2_f8, SW_L0CS);
                c0[1] = k_base + 4;  c1[1] = k_base + 5;  c2[1] = k_base + 6;  c3[1] = k_base + 7;
                minifloat256 w4  = v_f8_ld_tnsr_b(c0, w2_f8, SW_L0CS), w5  = v_f8_ld_tnsr_b(c1, w2_f8, SW_L0CS);
                minifloat256 w6  = v_f8_ld_tnsr_b(c2, w2_f8, SW_L0CS), w7  = v_f8_ld_tnsr_b(c3, w2_f8, SW_L0CS);
                c0[1] = k_base + 8;  c1[1] = k_base + 9;  c2[1] = k_base + 10; c3[1] = k_base + 11;
                minifloat256 w8  = v_f8_ld_tnsr_b(c0, w2_f8, SW_L0CS), w9  = v_f8_ld_tnsr_b(c1, w2_f8, SW_L0CS);
                minifloat256 w10 = v_f8_ld_tnsr_b(c2, w2_f8, SW_L0CS), w11 = v_f8_ld_tnsr_b(c3, w2_f8, SW_L0CS);
                c0[1] = k_base + 12; c1[1] = k_base + 13; c2[1] = k_base + 14; c3[1] = k_base + 15;
                minifloat256 w12 = v_f8_ld_tnsr_b(c0, w2_f8, SW_L0CS), w13 = v_f8_ld_tnsr_b(c1, w2_f8, SW_L0CS);
                minifloat256 w14 = v_f8_ld_tnsr_b(c2, w2_f8, SW_L0CS), w15 = v_f8_ld_tnsr_b(c3, w2_f8, SW_L0CS);
                int5 xc0 = {k_base, js[0], ts[0], 0, 0};
                __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr(xc0, act_f8);
                unsigned int p0 = s_u32_ld_g_inc(&xp0), p1 = s_u32_ld_g_inc(&xp0);
                unsigned int p2 = s_u32_ld_g_inc(&xp0), p3 = s_u32_ld_g_inc(&xp0);
                float256 b0a = {0}, b0b = {0};
                #pragma loop_unroll(1)
                for (int s = 0; s < 15; ++s) {
                    HY4_DN_M1_S4(w0,  w1,  w2,  w3,  p0, 1); p0 = s_u32_ld_g_inc(&xp0);
                    HY4_DN_M1_S4(w4,  w5,  w6,  w7,  p1, 1); p1 = s_u32_ld_g_inc(&xp0);
                    HY4_DN_M1_S4(w8,  w9,  w10, w11, p2, 1); p2 = s_u32_ld_g_inc(&xp0);
                    HY4_DN_M1_S4(w12, w13, w14, w15, p3, 1); p3 = s_u32_ld_g_inc(&xp0);
                }
                HY4_DN_M1_S4(w0,  w1,  w2,  w3,  p0, 0);
                HY4_DN_M1_S4(w4,  w5,  w6,  w7,  p1, 0);
                HY4_DN_M1_S4(w8,  w9,  w10, w11, p2, 0);
                HY4_DN_M1_S4(w12, w13, w14, w15, p3, 0);
                b0.v1 = b0a.v1 + b0b.v1; b0.v2 = b0a.v2 + b0b.v2;
                b0.v3 = b0a.v3 + b0b.v3; b0.v4 = b0a.v4 + b0b.v4;
            } else if (cnt == 2) {
                minifloat256 w0  = v_f8_ld_tnsr_b(c0, w2_f8, SW_L0CS), w1  = v_f8_ld_tnsr_b(c1, w2_f8, SW_L0CS);
                minifloat256 w2  = v_f8_ld_tnsr_b(c2, w2_f8, SW_L0CS), w3  = v_f8_ld_tnsr_b(c3, w2_f8, SW_L0CS);
                c0[1] = k_base + 4;  c1[1] = k_base + 5;  c2[1] = k_base + 6;  c3[1] = k_base + 7;
                minifloat256 w4  = v_f8_ld_tnsr_b(c0, w2_f8, SW_L0CS), w5  = v_f8_ld_tnsr_b(c1, w2_f8, SW_L0CS);
                minifloat256 w6  = v_f8_ld_tnsr_b(c2, w2_f8, SW_L0CS), w7  = v_f8_ld_tnsr_b(c3, w2_f8, SW_L0CS);
                c0[1] = k_base + 8;  c1[1] = k_base + 9;  c2[1] = k_base + 10; c3[1] = k_base + 11;
                minifloat256 w8  = v_f8_ld_tnsr_b(c0, w2_f8, SW_L0CS), w9  = v_f8_ld_tnsr_b(c1, w2_f8, SW_L0CS);
                minifloat256 w10 = v_f8_ld_tnsr_b(c2, w2_f8, SW_L0CS), w11 = v_f8_ld_tnsr_b(c3, w2_f8, SW_L0CS);
                c0[1] = k_base + 12; c1[1] = k_base + 13; c2[1] = k_base + 14; c3[1] = k_base + 15;
                minifloat256 w12 = v_f8_ld_tnsr_b(c0, w2_f8, SW_L0CS), w13 = v_f8_ld_tnsr_b(c1, w2_f8, SW_L0CS);
                minifloat256 w14 = v_f8_ld_tnsr_b(c2, w2_f8, SW_L0CS), w15 = v_f8_ld_tnsr_b(c3, w2_f8, SW_L0CS);
                int5 xc0 = {k_base, js[0], ts[0], 0, 0}, xc1 = {k_base, js[1], ts[1], 0, 0};
                __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr(xc0, act_f8);
                __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr(xc1, act_f8);
                unsigned int pa0 = s_u32_ld_g_inc(&xp0), pb0 = s_u32_ld_g_inc(&xp1);
                unsigned int pa1 = s_u32_ld_g_inc(&xp0), pb1 = s_u32_ld_g_inc(&xp1);
                unsigned int pa2 = s_u32_ld_g_inc(&xp0), pb2 = s_u32_ld_g_inc(&xp1);
                unsigned int pa3 = s_u32_ld_g_inc(&xp0), pb3 = s_u32_ld_g_inc(&xp1);
                #pragma loop_unroll(1)
                for (int s = 0; s < 15; ++s) {
                    HY4_DN_M2_S4(w0,  w1,  w2,  w3,  pa0, pb0, 1); pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1);
                    HY4_DN_M2_S4(w4,  w5,  w6,  w7,  pa1, pb1, 1); pa1 = s_u32_ld_g_inc(&xp0); pb1 = s_u32_ld_g_inc(&xp1);
                    HY4_DN_M2_S4(w8,  w9,  w10, w11, pa2, pb2, 1); pa2 = s_u32_ld_g_inc(&xp0); pb2 = s_u32_ld_g_inc(&xp1);
                    HY4_DN_M2_S4(w12, w13, w14, w15, pa3, pb3, 1); pa3 = s_u32_ld_g_inc(&xp0); pb3 = s_u32_ld_g_inc(&xp1);
                }
                HY4_DN_M2_S4(w0,  w1,  w2,  w3,  pa0, pb0, 0);
                HY4_DN_M2_S4(w4,  w5,  w6,  w7,  pa1, pb1, 0);
                HY4_DN_M2_S4(w8,  w9,  w10, w11, pa2, pb2, 0);
                HY4_DN_M2_S4(w12, w13, w14, w15, pa3, pb3, 0);
            } else if (cnt == 3) {
                minifloat256 w0 = v_f8_ld_tnsr_b(c0, w2_f8, SW_L0CS), w1 = v_f8_ld_tnsr_b(c1, w2_f8, SW_L0CS);
                minifloat256 w2 = v_f8_ld_tnsr_b(c2, w2_f8, SW_L0CS), w3 = v_f8_ld_tnsr_b(c3, w2_f8, SW_L0CS);
                c0[1] = k_base + 4; c1[1] = k_base + 5; c2[1] = k_base + 6; c3[1] = k_base + 7;
                minifloat256 w4 = v_f8_ld_tnsr_b(c0, w2_f8, SW_L0CS), w5 = v_f8_ld_tnsr_b(c1, w2_f8, SW_L0CS);
                minifloat256 w6 = v_f8_ld_tnsr_b(c2, w2_f8, SW_L0CS), w7 = v_f8_ld_tnsr_b(c3, w2_f8, SW_L0CS);
                int5 xc0 = {k_base, js[0], ts[0], 0, 0}, xc1 = {k_base, js[1], ts[1], 0, 0}, xc2 = {k_base, js[2], ts[2], 0, 0};
                __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr(xc0, act_f8);
                __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr(xc1, act_f8);
                __global__ unsigned int* xp2 = (__global__ unsigned int*)gen_addr(xc2, act_f8);
                unsigned int pa0 = s_u32_ld_g_inc(&xp0), pb0 = s_u32_ld_g_inc(&xp1), pc0 = s_u32_ld_g_inc(&xp2);
                unsigned int pa1 = s_u32_ld_g_inc(&xp0), pb1 = s_u32_ld_g_inc(&xp1), pc1 = s_u32_ld_g_inc(&xp2);
                #pragma loop_unroll(1)
                for (int s = 0; s < 31; ++s) {
                    HY4_DN_M3_S4(w0, w1, w2, w3, pa0, pb0, pc0, 1);
                    pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1); pc0 = s_u32_ld_g_inc(&xp2);
                    HY4_DN_M3_S4(w4, w5, w6, w7, pa1, pb1, pc1, 1);
                    pa1 = s_u32_ld_g_inc(&xp0); pb1 = s_u32_ld_g_inc(&xp1); pc1 = s_u32_ld_g_inc(&xp2);
                }
                HY4_DN_M3_S4(w0, w1, w2, w3, pa0, pb0, pc0, 0);
                HY4_DN_M3_S4(w4, w5, w6, w7, pa1, pb1, pc1, 0);
            } else {
                minifloat256 w0 = v_f8_ld_tnsr_b(c0, w2_f8, SW_L0CS), w1 = v_f8_ld_tnsr_b(c1, w2_f8, SW_L0CS);
                minifloat256 w2 = v_f8_ld_tnsr_b(c2, w2_f8, SW_L0CS), w3 = v_f8_ld_tnsr_b(c3, w2_f8, SW_L0CS);
                c0[1] = k_base + 4; c1[1] = k_base + 5; c2[1] = k_base + 6; c3[1] = k_base + 7;
                minifloat256 w4 = v_f8_ld_tnsr_b(c0, w2_f8, SW_L0CS), w5 = v_f8_ld_tnsr_b(c1, w2_f8, SW_L0CS);
                minifloat256 w6 = v_f8_ld_tnsr_b(c2, w2_f8, SW_L0CS), w7 = v_f8_ld_tnsr_b(c3, w2_f8, SW_L0CS);
                int5 xc0 = {k_base, js[0], ts[0], 0, 0}, xc1 = {k_base, js[1], ts[1], 0, 0};
                int5 xc2 = {k_base, js[2], ts[2], 0, 0}, xc3 = {k_base, js[3], ts[3], 0, 0};
                __global__ unsigned int* xp0 = (__global__ unsigned int*)gen_addr(xc0, act_f8);
                __global__ unsigned int* xp1 = (__global__ unsigned int*)gen_addr(xc1, act_f8);
                __global__ unsigned int* xp2 = (__global__ unsigned int*)gen_addr(xc2, act_f8);
                __global__ unsigned int* xp3 = (__global__ unsigned int*)gen_addr(xc3, act_f8);
                unsigned int pa0 = s_u32_ld_g_inc(&xp0), pb0 = s_u32_ld_g_inc(&xp1), pc0 = s_u32_ld_g_inc(&xp2), pd0 = s_u32_ld_g_inc(&xp3);
                unsigned int pa1 = s_u32_ld_g_inc(&xp0), pb1 = s_u32_ld_g_inc(&xp1), pc1 = s_u32_ld_g_inc(&xp2), pd1 = s_u32_ld_g_inc(&xp3);
                #pragma loop_unroll(1)
                for (int s = 0; s < 31; ++s) {
                    HY4_DN_M4_S4(w0, w1, w2, w3, pa0, pb0, pc0, pd0, 1);
                    pa0 = s_u32_ld_g_inc(&xp0); pb0 = s_u32_ld_g_inc(&xp1); pc0 = s_u32_ld_g_inc(&xp2); pd0 = s_u32_ld_g_inc(&xp3);
                    HY4_DN_M4_S4(w4, w5, w6, w7, pa1, pb1, pc1, pd1, 1);
                    pa1 = s_u32_ld_g_inc(&xp0); pb1 = s_u32_ld_g_inc(&xp1); pc1 = s_u32_ld_g_inc(&xp2); pd1 = s_u32_ld_g_inc(&xp3);
                }
                HY4_DN_M4_S4(w0, w1, w2, w3, pa0, pb0, pc0, pd0, 0);
                HY4_DN_M4_S4(w4, w5, w6, w7, pa1, pb1, pc1, pd1, 0);
            }

            for (int q = 0; q < cnt; ++q) {
                int5 asc = {0, kg, js[q], ts[q], 0};
                const float64 as = (float64)s_f32_ld_g((__global__ float*)gen_addr(asc, act_sc));
                const float256 bb = (q == 0) ? b0 : ((q == 1) ? b1 : ((q == 2) ? b2 : b3));
                hy4_dn_vlm[q][0] = v_f32_mac_b(bb.v1, as, hy4_dn_vlm[q][0]);
                hy4_dn_vlm[q][1] = v_f32_mac_b(bb.v2, as, hy4_dn_vlm[q][1]);
                hy4_dn_vlm[q][2] = v_f32_mac_b(bb.v3, as, hy4_dn_vlm[q][2]);
                hy4_dn_vlm[q][3] = v_f32_mac_b(bb.v4, as, hy4_dn_vlm[q][3]);
            }
        }

        int5 s0 = {n0, e, 0, 0, 0}, s1 = {n0 + 64, e, 0, 0, 0}, s2 = {n0 + 128, e, 0, 0, 0}, s3 = {n0 + 192, e, 0, 0, 0};
        const float64 ws0 = v_f32_ld_tnsr_b(s0, w2_sc_tpc, 0), ws1 = v_f32_ld_tnsr_b(s1, w2_sc_tpc, 0);
        const float64 ws2 = v_f32_ld_tnsr_b(s2, w2_sc_tpc, 0), ws3 = v_f32_ld_tnsr_b(s3, w2_sc_tpc, 0);

        for (int q = 0; q < cnt; ++q) {
            const bfloat128_pair_t lin = hy4_mac4_to_bf16_linear(
                hy4_dn_vlm[q][0] * ws0, hy4_dn_vlm[q][1] * ws1,
                hy4_dn_vlm[q][2] * ws2, hy4_dn_vlm[q][3] * ws3);
            int5 oc0 = {n0,       js[q], ts[q], 0, 0};
            int5 oc1 = {n0 + 128, js[q], ts[q], 0, 0};
            v_bf16_st_tnsr(oc0, ys, lin.v1);
            v_bf16_st_tnsr(oc1, ys, lin.v2);
        }
    }
}
