// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash Decode (T<=8) High-Bandwidth Native FP8-MAC MoE Gate+Up + Clamped SwiGLU.
// Uses L0D-prefetched packed u32 scalar activation loads (s_u32_ld_g_inc + scalar minifloat MAC broadcast)
// so 100% of TPC vector load bandwidth serves 16-deep (cnt=1) / 8-deep (cnt=2..4) w1_f8 HBM streaming
// with dual accumulators and zero VRF spills (modeled on q4m_moe_fused4_f8b128_gaudi2.c).
// Tensors (dim 0 fastest):
//   lat_f8    f8  [1536, T]
//   lat_sc    f32 [1, T]
//   u_exp     i32 [129]
//   u_cnt     i32 [128]
//   u_tok     i32 [4, 128]
//   u_slot    i32 [4, 128]
//   w1_f8     f8  [3072, 1536, 512]   (linear [E, K, N])
//   w1_sc_tpc f32 [3072, 512]         (per 256 cols: [0::4, 1::4, 2::4, 3::4])
//   act_f8    f8  [1536, 16, T]
//   act_sc    f32 [64, 6, 16, T]      (exclusive 256B line per (g, j, t)!)
// Scalar param: swiglu_limit (float, 10.0f).
// Index space: [24] (24 persistent TPCs).
#include "hy4_math_gaudi2.h"

static inline minifloat hy4_b2f8(unsigned int b) {
    unsigned char c = (unsigned char)b;
    return *((minifloat*)&c);
}

static inline void hy4_prefetch_lat1536(tensor lat_f8, int tok) {
    int5 pc = {0, tok, 0, 0, 0};
    #pragma loop_unroll(6)
    for (int pf = 0; pf < 6; ++pf) {
        prefetch((__global__ void*)gen_addr(pc, lat_f8));
        pc[0] += 256;
    }
}

#define HY4_UP_M1_S4(WA, WB, WC, WD, PV, DO_W) do { \
    if (DO_W) { c0[1] += 4; c1[1] += 4; c2[1] += 4; c3[1] += 4; } \
    b0 = v_f8_mac_acc32_b((WA), hy4_b2f8((PV)),       b0, 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(c0, w1_f8, SW_L0CS); \
    b1 = v_f8_mac_acc32_b((WB), hy4_b2f8((PV) >> 8),  b1, 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(c1, w1_f8, SW_L0CS); \
    b0 = v_f8_mac_acc32_b((WC), hy4_b2f8((PV) >> 16), b0, 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(c2, w1_f8, SW_L0CS); \
    b1 = v_f8_mac_acc32_b((WD), hy4_b2f8((PV) >> 24), b1, 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(c3, w1_f8, SW_L0CS); \
} while (0)

#define HY4_UP_PASS_C1(OUT_ACC, NBASE) do { \
    int5 c0 = {(NBASE), 0, e, 0, 0}, c1 = {(NBASE), 1, e, 0, 0}, c2 = {(NBASE), 2, e, 0, 0}, c3 = {(NBASE), 3, e, 0, 0}; \
    minifloat256 w0  = v_f8_ld_tnsr_b(c0, w1_f8, SW_L0CS), w1  = v_f8_ld_tnsr_b(c1, w1_f8, SW_L0CS); \
    minifloat256 w2  = v_f8_ld_tnsr_b(c2, w1_f8, SW_L0CS), w3  = v_f8_ld_tnsr_b(c3, w1_f8, SW_L0CS); \
    c0[1] = 4;  c1[1] = 5;  c2[1] = 6;  c3[1] = 7; \
    minifloat256 w4  = v_f8_ld_tnsr_b(c0, w1_f8, SW_L0CS), w5  = v_f8_ld_tnsr_b(c1, w1_f8, SW_L0CS); \
    minifloat256 w6  = v_f8_ld_tnsr_b(c2, w1_f8, SW_L0CS), w7  = v_f8_ld_tnsr_b(c3, w1_f8, SW_L0CS); \
    c0[1] = 8;  c1[1] = 9;  c2[1] = 10; c3[1] = 11; \
    minifloat256 w8  = v_f8_ld_tnsr_b(c0, w1_f8, SW_L0CS), w9  = v_f8_ld_tnsr_b(c1, w1_f8, SW_L0CS); \
    minifloat256 w10 = v_f8_ld_tnsr_b(c2, w1_f8, SW_L0CS), w11 = v_f8_ld_tnsr_b(c3, w1_f8, SW_L0CS); \
    c0[1] = 12; c1[1] = 13; c2[1] = 14; c3[1] = 15; \
    minifloat256 w12 = v_f8_ld_tnsr_b(c0, w1_f8, SW_L0CS), w13 = v_f8_ld_tnsr_b(c1, w1_f8, SW_L0CS); \
    minifloat256 w14 = v_f8_ld_tnsr_b(c2, w1_f8, SW_L0CS), w15 = v_f8_ld_tnsr_b(c3, w1_f8, SW_L0CS); \
    int5 xc_ = {0, t0, 0, 0, 0}; \
    __global__ unsigned int* xp_ = (__global__ unsigned int*)gen_addr(xc_, lat_f8); \
    unsigned int p0 = s_u32_ld_g_inc(&xp_), p1 = s_u32_ld_g_inc(&xp_); \
    unsigned int p2 = s_u32_ld_g_inc(&xp_), p3 = s_u32_ld_g_inc(&xp_); \
    float256 b0 = {0}, b1 = {0}; \
    _Pragma("loop_unroll(1)") \
    for (int s = 0; s < 95; ++s) { \
        HY4_UP_M1_S4(w0,  w1,  w2,  w3,  p0, 1); p0 = s_u32_ld_g_inc(&xp_); \
        HY4_UP_M1_S4(w4,  w5,  w6,  w7,  p1, 1); p1 = s_u32_ld_g_inc(&xp_); \
        HY4_UP_M1_S4(w8,  w9,  w10, w11, p2, 1); p2 = s_u32_ld_g_inc(&xp_); \
        HY4_UP_M1_S4(w12, w13, w14, w15, p3, 1); p3 = s_u32_ld_g_inc(&xp_); \
    } \
    HY4_UP_M1_S4(w0,  w1,  w2,  w3,  p0, 0); \
    HY4_UP_M1_S4(w4,  w5,  w6,  w7,  p1, 0); \
    HY4_UP_M1_S4(w8,  w9,  w10, w11, p2, 0); \
    HY4_UP_M1_S4(w12, w13, w14, w15, p3, 0); \
    (OUT_ACC).v1 = b0.v1 + b1.v1; (OUT_ACC).v2 = b0.v2 + b1.v2; \
    (OUT_ACC).v3 = b0.v3 + b1.v3; (OUT_ACC).v4 = b0.v4 + b1.v4; \
} while (0)

#define HY4_UP_M2_S4(A0, A1, WA, WB, WC, WD, PA, PB, DO_W) do { \
    if (DO_W) { c0[1] += 4; c1[1] += 4; c2[1] += 4; c3[1] += 4; } \
    const minifloat _a0 = hy4_b2f8((PA)),       _b0 = hy4_b2f8((PB)); \
    (A0) = v_f8_mac_acc32_b((WA), _a0, (A0), 0); (A1) = v_f8_mac_acc32_b((WA), _b0, (A1), 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(c0, w1_f8, SW_L0CS); \
    const minifloat _a1 = hy4_b2f8((PA) >> 8),  _b1 = hy4_b2f8((PB) >> 8); \
    (A0) = v_f8_mac_acc32_b((WB), _a1, (A0), 0); (A1) = v_f8_mac_acc32_b((WB), _b1, (A1), 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(c1, w1_f8, SW_L0CS); \
    const minifloat _a2 = hy4_b2f8((PA) >> 16), _b2 = hy4_b2f8((PB) >> 16); \
    (A0) = v_f8_mac_acc32_b((WC), _a2, (A0), 0); (A1) = v_f8_mac_acc32_b((WC), _b2, (A1), 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(c2, w1_f8, SW_L0CS); \
    const minifloat _a3 = hy4_b2f8((PA) >> 24), _b3 = hy4_b2f8((PB) >> 24); \
    (A0) = v_f8_mac_acc32_b((WD), _a3, (A0), 0); (A1) = v_f8_mac_acc32_b((WD), _b3, (A1), 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(c3, w1_f8, SW_L0CS); \
} while (0)

#define HY4_UP_PASS_C2(A0, A1, NBASE) do { \
    int5 c0 = {(NBASE), 0, e, 0, 0}, c1 = {(NBASE), 1, e, 0, 0}, c2 = {(NBASE), 2, e, 0, 0}, c3 = {(NBASE), 3, e, 0, 0}; \
    minifloat256 w0  = v_f8_ld_tnsr_b(c0, w1_f8, SW_L0CS), w1  = v_f8_ld_tnsr_b(c1, w1_f8, SW_L0CS); \
    minifloat256 w2  = v_f8_ld_tnsr_b(c2, w1_f8, SW_L0CS), w3  = v_f8_ld_tnsr_b(c3, w1_f8, SW_L0CS); \
    c0[1] = 4;  c1[1] = 5;  c2[1] = 6;  c3[1] = 7; \
    minifloat256 w4  = v_f8_ld_tnsr_b(c0, w1_f8, SW_L0CS), w5  = v_f8_ld_tnsr_b(c1, w1_f8, SW_L0CS); \
    minifloat256 w6  = v_f8_ld_tnsr_b(c2, w1_f8, SW_L0CS), w7  = v_f8_ld_tnsr_b(c3, w1_f8, SW_L0CS); \
    c0[1] = 8;  c1[1] = 9;  c2[1] = 10; c3[1] = 11; \
    minifloat256 w8  = v_f8_ld_tnsr_b(c0, w1_f8, SW_L0CS), w9  = v_f8_ld_tnsr_b(c1, w1_f8, SW_L0CS); \
    minifloat256 w10 = v_f8_ld_tnsr_b(c2, w1_f8, SW_L0CS), w11 = v_f8_ld_tnsr_b(c3, w1_f8, SW_L0CS); \
    c0[1] = 12; c1[1] = 13; c2[1] = 14; c3[1] = 15; \
    minifloat256 w12 = v_f8_ld_tnsr_b(c0, w1_f8, SW_L0CS), w13 = v_f8_ld_tnsr_b(c1, w1_f8, SW_L0CS); \
    minifloat256 w14 = v_f8_ld_tnsr_b(c2, w1_f8, SW_L0CS), w15 = v_f8_ld_tnsr_b(c3, w1_f8, SW_L0CS); \
    int5 xc0_ = {0, t0, 0, 0, 0}, xc1_ = {0, t1, 0, 0, 0}; \
    __global__ unsigned int* xp0_ = (__global__ unsigned int*)gen_addr(xc0_, lat_f8); \
    __global__ unsigned int* xp1_ = (__global__ unsigned int*)gen_addr(xc1_, lat_f8); \
    unsigned int pa0 = s_u32_ld_g_inc(&xp0_), pb0 = s_u32_ld_g_inc(&xp1_); \
    unsigned int pa1 = s_u32_ld_g_inc(&xp0_), pb1 = s_u32_ld_g_inc(&xp1_); \
    unsigned int pa2 = s_u32_ld_g_inc(&xp0_), pb2 = s_u32_ld_g_inc(&xp1_); \
    unsigned int pa3 = s_u32_ld_g_inc(&xp0_), pb3 = s_u32_ld_g_inc(&xp1_); \
    _Pragma("loop_unroll(1)") \
    for (int s = 0; s < 95; ++s) { \
        HY4_UP_M2_S4((A0), (A1), w0,  w1,  w2,  w3,  pa0, pb0, 1); pa0 = s_u32_ld_g_inc(&xp0_); pb0 = s_u32_ld_g_inc(&xp1_); \
        HY4_UP_M2_S4((A0), (A1), w4,  w5,  w6,  w7,  pa1, pb1, 1); pa1 = s_u32_ld_g_inc(&xp0_); pb1 = s_u32_ld_g_inc(&xp1_); \
        HY4_UP_M2_S4((A0), (A1), w8,  w9,  w10, w11, pa2, pb2, 1); pa2 = s_u32_ld_g_inc(&xp0_); pb2 = s_u32_ld_g_inc(&xp1_); \
        HY4_UP_M2_S4((A0), (A1), w12, w13, w14, w15, pa3, pb3, 1); pa3 = s_u32_ld_g_inc(&xp0_); pb3 = s_u32_ld_g_inc(&xp1_); \
    } \
    HY4_UP_M2_S4((A0), (A1), w0,  w1,  w2,  w3,  pa0, pb0, 0); \
    HY4_UP_M2_S4((A0), (A1), w4,  w5,  w6,  w7,  pa1, pb1, 0); \
    HY4_UP_M2_S4((A0), (A1), w8,  w9,  w10, w11, pa2, pb2, 0); \
    HY4_UP_M2_S4((A0), (A1), w12, w13, w14, w15, pa3, pb3, 0); \
} while (0)

#define HY4_UP_M3_S4(A0, A1, A2, WA, WB, WC, WD, P0, P1, P2, DO_W) do { \
    if (DO_W) { c0[1] += 4; c1[1] += 4; c2[1] += 4; c3[1] += 4; } \
    const unsigned int _q0 = (P0), _q1 = (P1), _q2 = (P2); \
    (A0) = v_f8_mac_acc32_b((WA), hy4_b2f8(_q0),       (A0), 0); (A1) = v_f8_mac_acc32_b((WA), hy4_b2f8(_q1),       (A1), 0); \
    (A2) = v_f8_mac_acc32_b((WA), hy4_b2f8(_q2),       (A2), 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(c0, w1_f8, SW_L0CS); \
    (A0) = v_f8_mac_acc32_b((WB), hy4_b2f8(_q0 >> 8),  (A0), 0); (A1) = v_f8_mac_acc32_b((WB), hy4_b2f8(_q1 >> 8),  (A1), 0); \
    (A2) = v_f8_mac_acc32_b((WB), hy4_b2f8(_q2 >> 8),  (A2), 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(c1, w1_f8, SW_L0CS); \
    (A0) = v_f8_mac_acc32_b((WC), hy4_b2f8(_q0 >> 16), (A0), 0); (A1) = v_f8_mac_acc32_b((WC), hy4_b2f8(_q1 >> 16), (A1), 0); \
    (A2) = v_f8_mac_acc32_b((WC), hy4_b2f8(_q2 >> 16), (A2), 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(c2, w1_f8, SW_L0CS); \
    (A0) = v_f8_mac_acc32_b((WD), hy4_b2f8(_q0 >> 24), (A0), 0); (A1) = v_f8_mac_acc32_b((WD), hy4_b2f8(_q1 >> 24), (A1), 0); \
    (A2) = v_f8_mac_acc32_b((WD), hy4_b2f8(_q2 >> 24), (A2), 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(c3, w1_f8, SW_L0CS); \
} while (0)

#define HY4_UP_PASS_C3(A0, A1, A2, NBASE) do { \
    int5 c0 = {(NBASE), 0, e, 0, 0}, c1 = {(NBASE), 1, e, 0, 0}, c2 = {(NBASE), 2, e, 0, 0}, c3 = {(NBASE), 3, e, 0, 0}; \
    minifloat256 w0 = v_f8_ld_tnsr_b(c0, w1_f8, SW_L0CS), w1 = v_f8_ld_tnsr_b(c1, w1_f8, SW_L0CS); \
    minifloat256 w2 = v_f8_ld_tnsr_b(c2, w1_f8, SW_L0CS), w3 = v_f8_ld_tnsr_b(c3, w1_f8, SW_L0CS); \
    c0[1] = 4; c1[1] = 5; c2[1] = 6; c3[1] = 7; \
    minifloat256 w4 = v_f8_ld_tnsr_b(c0, w1_f8, SW_L0CS), w5 = v_f8_ld_tnsr_b(c1, w1_f8, SW_L0CS); \
    minifloat256 w6 = v_f8_ld_tnsr_b(c2, w1_f8, SW_L0CS), w7 = v_f8_ld_tnsr_b(c3, w1_f8, SW_L0CS); \
    int5 xc0_ = {0, t0, 0, 0, 0}, xc1_ = {0, t1, 0, 0, 0}, xc2_ = {0, t2, 0, 0, 0}; \
    __global__ unsigned int* xp0_ = (__global__ unsigned int*)gen_addr(xc0_, lat_f8); \
    __global__ unsigned int* xp1_ = (__global__ unsigned int*)gen_addr(xc1_, lat_f8); \
    __global__ unsigned int* xp2_ = (__global__ unsigned int*)gen_addr(xc2_, lat_f8); \
    unsigned int pa0 = s_u32_ld_g_inc(&xp0_), pb0 = s_u32_ld_g_inc(&xp1_), pc0 = s_u32_ld_g_inc(&xp2_); \
    unsigned int pa1 = s_u32_ld_g_inc(&xp0_), pb1 = s_u32_ld_g_inc(&xp1_), pc1 = s_u32_ld_g_inc(&xp2_); \
    _Pragma("loop_unroll(1)") \
    for (int s = 0; s < 191; ++s) { \
        HY4_UP_M3_S4((A0), (A1), (A2), w0, w1, w2, w3, pa0, pb0, pc0, 1); \
        pa0 = s_u32_ld_g_inc(&xp0_); pb0 = s_u32_ld_g_inc(&xp1_); pc0 = s_u32_ld_g_inc(&xp2_); \
        HY4_UP_M3_S4((A0), (A1), (A2), w4, w5, w6, w7, pa1, pb1, pc1, 1); \
        pa1 = s_u32_ld_g_inc(&xp0_); pb1 = s_u32_ld_g_inc(&xp1_); pc1 = s_u32_ld_g_inc(&xp2_); \
    } \
    HY4_UP_M3_S4((A0), (A1), (A2), w0, w1, w2, w3, pa0, pb0, pc0, 0); \
    HY4_UP_M3_S4((A0), (A1), (A2), w4, w5, w6, w7, pa1, pb1, pc1, 0); \
} while (0)

#define HY4_UP_M4_S4(A0, A1, A2, A3, WA, WB, WC, WD, P0, P1, P2, P3, DO_W) do { \
    if (DO_W) { c0[1] += 4; c1[1] += 4; c2[1] += 4; c3[1] += 4; } \
    const unsigned int _q0 = (P0), _q1 = (P1), _q2 = (P2), _q3 = (P3); \
    (A0) = v_f8_mac_acc32_b((WA), hy4_b2f8(_q0),       (A0), 0); (A1) = v_f8_mac_acc32_b((WA), hy4_b2f8(_q1),       (A1), 0); \
    (A2) = v_f8_mac_acc32_b((WA), hy4_b2f8(_q2),       (A2), 0); (A3) = v_f8_mac_acc32_b((WA), hy4_b2f8(_q3),       (A3), 0); if (DO_W) (WA) = v_f8_ld_tnsr_b(c0, w1_f8, SW_L0CS); \
    (A0) = v_f8_mac_acc32_b((WB), hy4_b2f8(_q0 >> 8),  (A0), 0); (A1) = v_f8_mac_acc32_b((WB), hy4_b2f8(_q1 >> 8),  (A1), 0); \
    (A2) = v_f8_mac_acc32_b((WB), hy4_b2f8(_q2 >> 8),  (A2), 0); (A3) = v_f8_mac_acc32_b((WB), hy4_b2f8(_q3 >> 8),  (A3), 0); if (DO_W) (WB) = v_f8_ld_tnsr_b(c1, w1_f8, SW_L0CS); \
    (A0) = v_f8_mac_acc32_b((WC), hy4_b2f8(_q0 >> 16), (A0), 0); (A1) = v_f8_mac_acc32_b((WC), hy4_b2f8(_q1 >> 16), (A1), 0); \
    (A2) = v_f8_mac_acc32_b((WC), hy4_b2f8(_q2 >> 16), (A2), 0); (A3) = v_f8_mac_acc32_b((WC), hy4_b2f8(_q3 >> 16), (A3), 0); if (DO_W) (WC) = v_f8_ld_tnsr_b(c2, w1_f8, SW_L0CS); \
    (A0) = v_f8_mac_acc32_b((WD), hy4_b2f8(_q0 >> 24), (A0), 0); (A1) = v_f8_mac_acc32_b((WD), hy4_b2f8(_q1 >> 24), (A1), 0); \
    (A2) = v_f8_mac_acc32_b((WD), hy4_b2f8(_q2 >> 24), (A2), 0); (A3) = v_f8_mac_acc32_b((WD), hy4_b2f8(_q3 >> 24), (A3), 0); if (DO_W) (WD) = v_f8_ld_tnsr_b(c3, w1_f8, SW_L0CS); \
} while (0)

#define HY4_UP_PASS_C4(A0, A1, A2, A3, NBASE) do { \
    int5 c0 = {(NBASE), 0, e, 0, 0}, c1 = {(NBASE), 1, e, 0, 0}, c2 = {(NBASE), 2, e, 0, 0}, c3 = {(NBASE), 3, e, 0, 0}; \
    minifloat256 w0 = v_f8_ld_tnsr_b(c0, w1_f8, SW_L0CS), w1 = v_f8_ld_tnsr_b(c1, w1_f8, SW_L0CS); \
    minifloat256 w2 = v_f8_ld_tnsr_b(c2, w1_f8, SW_L0CS), w3 = v_f8_ld_tnsr_b(c3, w1_f8, SW_L0CS); \
    c0[1] = 4; c1[1] = 5; c2[1] = 6; c3[1] = 7; \
    minifloat256 w4 = v_f8_ld_tnsr_b(c0, w1_f8, SW_L0CS), w5 = v_f8_ld_tnsr_b(c1, w1_f8, SW_L0CS); \
    minifloat256 w6 = v_f8_ld_tnsr_b(c2, w1_f8, SW_L0CS), w7 = v_f8_ld_tnsr_b(c3, w1_f8, SW_L0CS); \
    int5 xc0_ = {0, t0, 0, 0, 0}, xc1_ = {0, t1, 0, 0, 0}, xc2_ = {0, t2, 0, 0, 0}, xc3_ = {0, t3, 0, 0, 0}; \
    __global__ unsigned int* xp0_ = (__global__ unsigned int*)gen_addr(xc0_, lat_f8); \
    __global__ unsigned int* xp1_ = (__global__ unsigned int*)gen_addr(xc1_, lat_f8); \
    __global__ unsigned int* xp2_ = (__global__ unsigned int*)gen_addr(xc2_, lat_f8); \
    __global__ unsigned int* xp3_ = (__global__ unsigned int*)gen_addr(xc3_, lat_f8); \
    unsigned int pa0 = s_u32_ld_g_inc(&xp0_), pb0 = s_u32_ld_g_inc(&xp1_), pc0 = s_u32_ld_g_inc(&xp2_), pd0 = s_u32_ld_g_inc(&xp3_); \
    unsigned int pa1 = s_u32_ld_g_inc(&xp0_), pb1 = s_u32_ld_g_inc(&xp1_), pc1 = s_u32_ld_g_inc(&xp2_), pd1 = s_u32_ld_g_inc(&xp3_); \
    _Pragma("loop_unroll(1)") \
    for (int s = 0; s < 191; ++s) { \
        HY4_UP_M4_S4((A0), (A1), (A2), (A3), w0, w1, w2, w3, pa0, pb0, pc0, pd0, 1); \
        pa0 = s_u32_ld_g_inc(&xp0_); pb0 = s_u32_ld_g_inc(&xp1_); pc0 = s_u32_ld_g_inc(&xp2_); pd0 = s_u32_ld_g_inc(&xp3_); \
        HY4_UP_M4_S4((A0), (A1), (A2), (A3), w4, w5, w6, w7, pa1, pb1, pc1, pd1, 1); \
        pa1 = s_u32_ld_g_inc(&xp0_); pb1 = s_u32_ld_g_inc(&xp1_); pc1 = s_u32_ld_g_inc(&xp2_); pd1 = s_u32_ld_g_inc(&xp3_); \
    } \
    HY4_UP_M4_S4((A0), (A1), (A2), (A3), w0, w1, w2, w3, pa0, pb0, pc0, pd0, 0); \
    HY4_UP_M4_S4((A0), (A1), (A2), (A3), w4, w5, w6, w7, pa1, pb1, pc1, pd1, 0); \
} while (0)

__local__ float64 hy4_up_vlm[4][4];

void main(tensor lat_f8, tensor lat_sc, tensor u_exp, tensor u_cnt, tensor u_tok, tensor u_slot,
          tensor w1_f8, tensor w1_sc_tpc, tensor act_f8, tensor act_sc, float swiglu_limit)
{
    const int tid = get_index_space_offset()[0];
    int5 uend = {128, 0, 0, 0, 0};
    int U = s_i32_ld_g((__global__ int*)gen_addr(uend, u_exp));
    if (U <= 0) return;
    if (U > 128) U = 128;

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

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
            hy4_prefetch_lat1536(lat_f8, ts[q]);
        }

        const int gn0 = g << 8;
        const int un0 = 1536 + gn0;
        const int t0 = ts[0], t1 = ts[1], t2 = ts[2], t3 = ts[3];

        float256 ua0 = {0}, ua1 = {0}, ua2 = {0}, ua3 = {0};

        if (cnt == 1) {
            float256 ga0 = {0};
            HY4_UP_PASS_C1(ga0, gn0);
            hy4_up_vlm[0][0] = ga0.v1; hy4_up_vlm[0][1] = ga0.v2;
            hy4_up_vlm[0][2] = ga0.v3; hy4_up_vlm[0][3] = ga0.v4;
            HY4_UP_PASS_C1(ua0, un0);
        } else if (cnt == 2) {
            float256 ga0 = {0}, ga1 = {0};
            HY4_UP_PASS_C2(ga0, ga1, gn0);
            hy4_up_vlm[0][0] = ga0.v1; hy4_up_vlm[0][1] = ga0.v2; hy4_up_vlm[0][2] = ga0.v3; hy4_up_vlm[0][3] = ga0.v4;
            hy4_up_vlm[1][0] = ga1.v1; hy4_up_vlm[1][1] = ga1.v2; hy4_up_vlm[1][2] = ga1.v3; hy4_up_vlm[1][3] = ga1.v4;
            HY4_UP_PASS_C2(ua0, ua1, un0);
        } else if (cnt == 3) {
            float256 ga0 = {0}, ga1 = {0}, ga2 = {0};
            HY4_UP_PASS_C3(ga0, ga1, ga2, gn0);
            hy4_up_vlm[0][0] = ga0.v1; hy4_up_vlm[0][1] = ga0.v2; hy4_up_vlm[0][2] = ga0.v3; hy4_up_vlm[0][3] = ga0.v4;
            hy4_up_vlm[1][0] = ga1.v1; hy4_up_vlm[1][1] = ga1.v2; hy4_up_vlm[1][2] = ga1.v3; hy4_up_vlm[1][3] = ga1.v4;
            hy4_up_vlm[2][0] = ga2.v1; hy4_up_vlm[2][1] = ga2.v2; hy4_up_vlm[2][2] = ga2.v3; hy4_up_vlm[2][3] = ga2.v4;
            HY4_UP_PASS_C3(ua0, ua1, ua2, un0);
        } else {
            float256 ga0 = {0}, ga1 = {0}, ga2 = {0}, ga3 = {0};
            HY4_UP_PASS_C4(ga0, ga1, ga2, ga3, gn0);
            hy4_up_vlm[0][0] = ga0.v1; hy4_up_vlm[0][1] = ga0.v2; hy4_up_vlm[0][2] = ga0.v3; hy4_up_vlm[0][3] = ga0.v4;
            hy4_up_vlm[1][0] = ga1.v1; hy4_up_vlm[1][1] = ga1.v2; hy4_up_vlm[1][2] = ga1.v3; hy4_up_vlm[1][3] = ga1.v4;
            hy4_up_vlm[2][0] = ga2.v1; hy4_up_vlm[2][1] = ga2.v2; hy4_up_vlm[2][2] = ga2.v3; hy4_up_vlm[2][3] = ga2.v4;
            hy4_up_vlm[3][0] = ga3.v1; hy4_up_vlm[3][1] = ga3.v2; hy4_up_vlm[3][2] = ga3.v3; hy4_up_vlm[3][3] = ga3.v4;
            HY4_UP_PASS_C4(ua0, ua1, ua2, ua3, un0);
        }

        int5 sg0 = {gn0, e, 0, 0, 0}, sg1 = {gn0 + 64, e, 0, 0, 0}, sg2 = {gn0 + 128, e, 0, 0, 0}, sg3 = {gn0 + 192, e, 0, 0, 0};
        int5 su0 = {un0, e, 0, 0, 0}, su1 = {un0 + 64, e, 0, 0, 0}, su2 = {un0 + 128, e, 0, 0, 0}, su3 = {un0 + 192, e, 0, 0, 0};
        const float64 wsg0 = v_f32_ld_tnsr_b(sg0, w1_sc_tpc, 0), wsg1 = v_f32_ld_tnsr_b(sg1, w1_sc_tpc, 0);
        const float64 wsg2 = v_f32_ld_tnsr_b(sg2, w1_sc_tpc, 0), wsg3 = v_f32_ld_tnsr_b(sg3, w1_sc_tpc, 0);
        const float64 wsu0 = v_f32_ld_tnsr_b(su0, w1_sc_tpc, 0), wsu1 = v_f32_ld_tnsr_b(su1, w1_sc_tpc, 0);
        const float64 wsu2 = v_f32_ld_tnsr_b(su2, w1_sc_tpc, 0), wsu3 = v_f32_ld_tnsr_b(su3, w1_sc_tpc, 0);

        #pragma loop_unroll(1)
        for (int q = 0; q < cnt; ++q) {
            const float256 ua = (q == 0) ? ua0 : ((q == 1) ? ua1 : ((q == 2) ? ua2 : ua3));
            int5 lsc = {0, ts[q], 0, 0, 0};
            const float64 xs = (float64)s_f32_ld_g((__global__ float*)gen_addr(lsc, lat_sc));

            const float64 gc0 = v_f32_min_b((hy4_up_vlm[q][0] * xs) * wsg0, swiglu_limit);
            const float64 gc1 = v_f32_min_b((hy4_up_vlm[q][1] * xs) * wsg1, swiglu_limit);
            const float64 gc2 = v_f32_min_b((hy4_up_vlm[q][2] * xs) * wsg2, swiglu_limit);
            const float64 gc3 = v_f32_min_b((hy4_up_vlm[q][3] * xs) * wsg3, swiglu_limit);
            const float64 uc0 = v_f32_min_b(v_f32_max_b((ua.v1 * xs) * wsu0, -swiglu_limit), swiglu_limit);
            const float64 uc1 = v_f32_min_b(v_f32_max_b((ua.v2 * xs) * wsu1, -swiglu_limit), swiglu_limit);
            const float64 uc2 = v_f32_min_b(v_f32_max_b((ua.v3 * xs) * wsu2, -swiglu_limit), swiglu_limit);
            const float64 uc3 = v_f32_min_b(v_f32_max_b((ua.v4 * xs) * wsu3, -swiglu_limit), swiglu_limit);
            float64 sg0, sg1, sg2, sg3;
            HY4_SIG4(gc0, gc1, gc2, gc3, sg0, sg1, sg2, sg3);
            const float64 a0 = (gc0 * sg0) * uc0;
            const float64 a1 = (gc1 * sg1) * uc1;
            const float64 a2 = (gc2 * sg2) * uc2;
            const float64 a3 = (gc3 * sg3) * uc3;

            const float64 mx = hy4_r_max64(v_f32_max_b(
                v_f32_max_b(v_f32_abs_b(a0), v_f32_abs_b(a1)),
                v_f32_max_b(v_f32_abs_b(a2), v_f32_abs_b(a3))), c4, c2, c1);
            const float64 sc_a = (mx + 1.0e-8f) * (1.0f / 240.0f);
            float64 inv_a = as_float64((int64)0x7ef311c3 - as_int64(sc_a));
            inv_a = inv_a * (2.0f - sc_a * inv_a);
            inv_a = inv_a * (2.0f - sc_a * inv_a);

            int5 asc = {0, g, js[q], ts[q], 0};
            v_f32_st_tnsr(asc, act_sc, sc_a);

            const bfloat128_pair_t lin = hy4_mac4_to_bf16_linear(a0 * inv_a, a1 * inv_a, a2 * inv_a, a3 * inv_a);
            int5 ac = {gn0, js[q], ts[q], 0, 0};
            v_f8_st_tnsr(ac, act_f8, v_convert_bf16_to_f8_all_b(lin, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
        }
    }
}
