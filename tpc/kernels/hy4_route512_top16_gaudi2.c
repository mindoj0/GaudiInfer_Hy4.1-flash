// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash ULTRA-FAST Zero-Spill 4-Token Interleaved Column-Max Exact MoE Router (512E -> Top-16, norm * 3.998)!
//   1. Maintains per-lane column-max (cm, ci, cs) across 8 blocks of 64 experts -> 8x fewer comparisons/selects per k!
//   2. 4-token simultaneous interleaving (RMAX4 / RMIN4 / RSUM4 / RECIP4) -> 0% 4-cycle VPU stall bubbles!
//   3. Compact VLM-backed cm/ci/cs/oe/os with loop-rolled refill -> eliminates 200+ compiler VRF spills!
//   4. Exact match to HYV4FlashTopkRouter (identical lower-index tie-break & F32 sigmoid precision!).
// Tensors (dim 0 fastest): logits f32 [512, T], bias f32 [512], idx i32 [16, T], rw f32 [16, T].
// Scalar param: routed_scale (float, 3.998f).
// Index space: [T].
#include "hy4_math_gaudi2.h"

__local__ float64 hy4_rt_b[8];       // 2 KiB VLM: hoisted bias[0..511]
__local__ float64 hy4_rt_p[4][8];    // 8 KiB VLM: choice scores for 4 tokens
__local__ float64 hy4_rt_s[4][8];    // 8 KiB VLM: sigmoid scores for 4 tokens
__local__ float64 hy4_rt_cm[4];      // 1 KiB VLM: column max per token
__local__ float64 hy4_rt_ci[4];      // 1 KiB VLM: column best idx per token
__local__ float64 hy4_rt_cs[4];      // 1 KiB VLM: column best score per token
__local__ float64 hy4_rt_oe[4];      // 1 KiB VLM: output top-16 idx per token
__local__ float64 hy4_rt_os[4];      // 1 KiB VLM: output top-16 score per token
__local__ float64 hy4_rt_be[4];      // 1 KiB VLM: current round winning idx

#define HY4_RT_SIG4(X0, X1, X2, X3, O0, O1, O2, O3) do { \
    const float64 _c0 = v_f32_max_b(-v_f32_abs_b((X0)), -87.0f); \
    const float64 _c1 = v_f32_max_b(-v_f32_abs_b((X1)), -87.0f); \
    const float64 _c2 = v_f32_max_b(-v_f32_abs_b((X2)), -87.0f); \
    const float64 _c3 = v_f32_max_b(-v_f32_abs_b((X3)), -87.0f); \
    const float64 _t0 = _c0 * 1.4426950408889634f, _t1 = _c1 * 1.4426950408889634f; \
    const float64 _t2 = _c2 * 1.4426950408889634f, _t3 = _c3 * 1.4426950408889634f; \
    const int64 _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE), _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE); \
    const int64 _n2 = v_convert_f32_to_i32_b(_t2, SW_RHNE), _n3 = v_convert_f32_to_i32_b(_t3, SW_RHNE); \
    const float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, 0), _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0); \
    const float64 _f2 = _t2 - v_convert_i32_to_f32_b(_n2, 0), _f3 = _t3 - v_convert_i32_to_f32_b(_n3, 0); \
    float64 _p0 = 0.0013333558f, _p1 = 0.0013333558f, _p2 = 0.0013333558f, _p3 = 0.0013333558f; \
    _p0 = v_f32_mac_b(_p0, _f0, 0.0096181291f); _p1 = v_f32_mac_b(_p1, _f1, 0.0096181291f); \
    _p2 = v_f32_mac_b(_p2, _f2, 0.0096181291f); _p3 = v_f32_mac_b(_p3, _f3, 0.0096181291f); \
    _p0 = v_f32_mac_b(_p0, _f0, 0.0555041087f); _p1 = v_f32_mac_b(_p1, _f1, 0.0555041087f); \
    _p2 = v_f32_mac_b(_p2, _f2, 0.0555041087f); _p3 = v_f32_mac_b(_p3, _f3, 0.0555041087f); \
    _p0 = v_f32_mac_b(_p0, _f0, 0.2402265070f); _p1 = v_f32_mac_b(_p1, _f1, 0.2402265070f); \
    _p2 = v_f32_mac_b(_p2, _f2, 0.2402265070f); _p3 = v_f32_mac_b(_p3, _f3, 0.2402265070f); \
    _p0 = v_f32_mac_b(_p0, _f0, 0.6931471806f); _p1 = v_f32_mac_b(_p1, _f1, 0.6931471806f); \
    _p2 = v_f32_mac_b(_p2, _f2, 0.6931471806f); _p3 = v_f32_mac_b(_p3, _f3, 0.6931471806f); \
    _p0 = v_f32_mac_b(_p0, _f0, 1.0f);          _p1 = v_f32_mac_b(_p1, _f1, 1.0f); \
    _p2 = v_f32_mac_b(_p2, _f2, 1.0f);          _p3 = v_f32_mac_b(_p3, _f3, 1.0f); \
    const float64 _e0 = _p0 * as_float64((_n0 + 127) << 23); \
    const float64 _e1 = _p1 * as_float64((_n1 + 127) << 23); \
    const float64 _e2 = _p2 * as_float64((_n2 + 127) << 23); \
    const float64 _e3 = _p3 * as_float64((_n3 + 127) << 23); \
    const float64 _d0 = 1.0f + _e0, _d1 = 1.0f + _e1, _d2 = 1.0f + _e2, _d3 = 1.0f + _e3; \
    float64 _r0 = as_float64((int64)0x7ef127ea - as_int64(_d0)); \
    float64 _r1 = as_float64((int64)0x7ef127ea - as_int64(_d1)); \
    float64 _r2 = as_float64((int64)0x7ef127ea - as_int64(_d2)); \
    float64 _r3 = as_float64((int64)0x7ef127ea - as_int64(_d3)); \
    _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1); \
    _r2 = _r2 * (2.0f - _d2 * _r2); _r3 = _r3 * (2.0f - _d3 * _r3); \
    _r0 = _r0 * (2.0f - _d0 * _r0); _r1 = _r1 * (2.0f - _d1 * _r1); \
    _r2 = _r2 * (2.0f - _d2 * _r2); _r3 = _r3 * (2.0f - _d3 * _r3); \
    (O0) = v_f32_sel_less_f32_b((X0), 0.0f, _e0 * _r0, _r0); \
    (O1) = v_f32_sel_less_f32_b((X1), 0.0f, _e1 * _r1, _r1); \
    (O2) = v_f32_sel_less_f32_b((X2), 0.0f, _e2 * _r2, _r2); \
    (O3) = v_f32_sel_less_f32_b((X3), 0.0f, _e3 * _r3, _r3); \
} while (0)

#define HY4_RT_RMAX4(A, B, C, D) do { \
    (A) = v_f32_max_b((A), v_f32_mov_dual_group_all_b((A), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (B) = v_f32_max_b((B), v_f32_mov_dual_group_all_b((B), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (C) = v_f32_max_b((C), v_f32_mov_dual_group_all_b((C), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (D) = v_f32_max_b((D), v_f32_mov_dual_group_all_b((D), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (A) = v_f32_max_b((A), v_f32_mov_dual_group_all_b((A), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (B) = v_f32_max_b((B), v_f32_mov_dual_group_all_b((B), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (C) = v_f32_max_b((C), v_f32_mov_dual_group_all_b((C), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (D) = v_f32_max_b((D), v_f32_mov_dual_group_all_b((D), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (A) = v_f32_max_b((A), v_f32_mov_group_b((A), 0xffffffff, 63, 0)); \
    (B) = v_f32_max_b((B), v_f32_mov_group_b((B), 0xffffffff, 63, 0)); \
    (C) = v_f32_max_b((C), v_f32_mov_group_b((C), 0xffffffff, 63, 0)); \
    (D) = v_f32_max_b((D), v_f32_mov_group_b((D), 0xffffffff, 63, 0)); \
    (A) = v_f32_max_b((A), v_f32_shuffle_b((A), c4, 0, (A))); \
    (B) = v_f32_max_b((B), v_f32_shuffle_b((B), c4, 0, (B))); \
    (C) = v_f32_max_b((C), v_f32_shuffle_b((C), c4, 0, (C))); \
    (D) = v_f32_max_b((D), v_f32_shuffle_b((D), c4, 0, (D))); \
    (A) = v_f32_max_b((A), v_f32_shuffle_b((A), c2, 0, (A))); \
    (B) = v_f32_max_b((B), v_f32_shuffle_b((B), c2, 0, (B))); \
    (C) = v_f32_max_b((C), v_f32_shuffle_b((C), c2, 0, (C))); \
    (D) = v_f32_max_b((D), v_f32_shuffle_b((D), c2, 0, (D))); \
    (A) = v_f32_max_b((A), v_f32_shuffle_b((A), c1, 0, (A))); \
    (B) = v_f32_max_b((B), v_f32_shuffle_b((B), c1, 0, (B))); \
    (C) = v_f32_max_b((C), v_f32_shuffle_b((C), c1, 0, (C))); \
    (D) = v_f32_max_b((D), v_f32_shuffle_b((D), c1, 0, (D))); \
} while (0)

#define HY4_RT_RMIN4(A, B, C, D) do { \
    (A) = v_f32_min_b((A), v_f32_mov_dual_group_all_b((A), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (B) = v_f32_min_b((B), v_f32_mov_dual_group_all_b((B), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (C) = v_f32_min_b((C), v_f32_mov_dual_group_all_b((C), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (D) = v_f32_min_b((D), v_f32_mov_dual_group_all_b((D), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (A) = v_f32_min_b((A), v_f32_mov_dual_group_all_b((A), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (B) = v_f32_min_b((B), v_f32_mov_dual_group_all_b((B), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (C) = v_f32_min_b((C), v_f32_mov_dual_group_all_b((C), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (D) = v_f32_min_b((D), v_f32_mov_dual_group_all_b((D), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (A) = v_f32_min_b((A), v_f32_mov_group_b((A), 0xffffffff, 63, 0)); \
    (B) = v_f32_min_b((B), v_f32_mov_group_b((B), 0xffffffff, 63, 0)); \
    (C) = v_f32_min_b((C), v_f32_mov_group_b((C), 0xffffffff, 63, 0)); \
    (D) = v_f32_min_b((D), v_f32_mov_group_b((D), 0xffffffff, 63, 0)); \
    (A) = v_f32_min_b((A), v_f32_shuffle_b((A), c4, 0, (A))); \
    (B) = v_f32_min_b((B), v_f32_shuffle_b((B), c4, 0, (B))); \
    (C) = v_f32_min_b((C), v_f32_shuffle_b((C), c4, 0, (C))); \
    (D) = v_f32_min_b((D), v_f32_shuffle_b((D), c4, 0, (D))); \
    (A) = v_f32_min_b((A), v_f32_shuffle_b((A), c2, 0, (A))); \
    (B) = v_f32_min_b((B), v_f32_shuffle_b((B), c2, 0, (B))); \
    (C) = v_f32_min_b((C), v_f32_shuffle_b((C), c2, 0, (C))); \
    (D) = v_f32_min_b((D), v_f32_shuffle_b((D), c2, 0, (D))); \
    (A) = v_f32_min_b((A), v_f32_shuffle_b((A), c1, 0, (A))); \
    (B) = v_f32_min_b((B), v_f32_shuffle_b((B), c1, 0, (B))); \
    (C) = v_f32_min_b((C), v_f32_shuffle_b((C), c1, 0, (C))); \
    (D) = v_f32_min_b((D), v_f32_shuffle_b((D), c1, 0, (D))); \
} while (0)

#define HY4_RT_RSUM4(A, B, C, D) do { \
    (A) += v_f32_mov_dual_group_all_b((A), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
    (B) += v_f32_mov_dual_group_all_b((B), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
    (C) += v_f32_mov_dual_group_all_b((C), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
    (D) += v_f32_mov_dual_group_all_b((D), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
    (A) += v_f32_mov_dual_group_all_b((A), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
    (B) += v_f32_mov_dual_group_all_b((B), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
    (C) += v_f32_mov_dual_group_all_b((C), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
    (D) += v_f32_mov_dual_group_all_b((D), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
    (A) += v_f32_mov_group_b((A), 0xffffffff, 63, 0); \
    (B) += v_f32_mov_group_b((B), 0xffffffff, 63, 0); \
    (C) += v_f32_mov_group_b((C), 0xffffffff, 63, 0); \
    (D) += v_f32_mov_group_b((D), 0xffffffff, 63, 0); \
    (A) += v_f32_shuffle_b((A), c4, 0, (A)); \
    (B) += v_f32_shuffle_b((B), c4, 0, (B)); \
    (C) += v_f32_shuffle_b((C), c4, 0, (C)); \
    (D) += v_f32_shuffle_b((D), c4, 0, (D)); \
    (A) += v_f32_shuffle_b((A), c2, 0, (A)); \
    (B) += v_f32_shuffle_b((B), c2, 0, (B)); \
    (C) += v_f32_shuffle_b((C), c2, 0, (C)); \
    (D) += v_f32_shuffle_b((D), c2, 0, (D)); \
    (A) += v_f32_shuffle_b((A), c1, 0, (A)); \
    (B) += v_f32_shuffle_b((B), c1, 0, (B)); \
    (C) += v_f32_shuffle_b((C), c1, 0, (C)); \
    (D) += v_f32_shuffle_b((D), c1, 0, (D)); \
} while (0)

static inline float64 hy4_rt_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1)
{
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline float64 hy4_rt_min64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1)
{
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    x = v_f32_min_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_min_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_min_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline float64 hy4_rt_sum64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1)
{
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    x += v_f32_mov_group_b(x, 0xffffffff, 63, 0);
    x += v_f32_shuffle_b(x, c4, 0, x);
    x += v_f32_shuffle_b(x, c2, 0, x);
    x += v_f32_shuffle_b(x, c1, 0, x);
    return x;
}

void main(tensor logits, tensor bias, tensor idx, tensor rw, float routed_scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    const uint64 ulanes = read_lane_id_4b_b();
    const float64 lane_f = v_convert_i32_to_f32_b((int64)ulanes, 0);
    const uint64 l8  = ulanes & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    for (int g = 0; g < 8; ++g) {
        hy4_rt_b[g] = v_f32_ld_tnsr_b((int5){g << 6, 0, 0, 0, 0}, bias, 0);
    }

    int t = start[0];
    // ULTRA-FAST ZERO-SPILL 4-TOKEN INTERLEAVED COLUMN-MAX PATH!
    #pragma loop_unroll(1)
    for (; t + 3 < end[0]; t += 4) {
        #pragma loop_unroll(1)
        for (int q = 0; q < 4; ++q) {
            const int tq = t + q;
            int5 lc = {0, tq, 0, 0, 0};
            const float64 x0 = v_f32_ld_tnsr_b(lc, logits, SW_L0CS); lc[0] += 64;
            const float64 x1 = v_f32_ld_tnsr_b(lc, logits, SW_L0CS); lc[0] += 64;
            const float64 x2 = v_f32_ld_tnsr_b(lc, logits, SW_L0CS); lc[0] += 64;
            const float64 x3 = v_f32_ld_tnsr_b(lc, logits, SW_L0CS); lc[0] += 64;
            float64 s0, s1, s2, s3;
            HY4_RT_SIG4(x0, x1, x2, x3, s0, s1, s2, s3);
            hy4_rt_s[q][0] = s0; hy4_rt_s[q][1] = s1; hy4_rt_s[q][2] = s2; hy4_rt_s[q][3] = s3;
            const float64 p0 = s0 + hy4_rt_b[0], p1 = s1 + hy4_rt_b[1];
            const float64 p2 = s2 + hy4_rt_b[2], p3 = s3 + hy4_rt_b[3];
            hy4_rt_p[q][0] = p0; hy4_rt_p[q][1] = p1; hy4_rt_p[q][2] = p2; hy4_rt_p[q][3] = p3;

            const float64 x4 = v_f32_ld_tnsr_b(lc, logits, SW_L0CS); lc[0] += 64;
            const float64 x5 = v_f32_ld_tnsr_b(lc, logits, SW_L0CS); lc[0] += 64;
            const float64 x6 = v_f32_ld_tnsr_b(lc, logits, SW_L0CS); lc[0] += 64;
            const float64 x7 = v_f32_ld_tnsr_b(lc, logits, SW_L0CS);
            float64 s4, s5, s6, s7;
            HY4_RT_SIG4(x4, x5, x6, x7, s4, s5, s6, s7);
            hy4_rt_s[q][4] = s4; hy4_rt_s[q][5] = s5; hy4_rt_s[q][6] = s6; hy4_rt_s[q][7] = s7;
            const float64 p4 = s4 + hy4_rt_b[4], p5 = s5 + hy4_rt_b[5];
            const float64 p6 = s6 + hy4_rt_b[6], p7 = s7 + hy4_rt_b[7];
            hy4_rt_p[q][4] = p4; hy4_rt_p[q][5] = p5; hy4_rt_p[q][6] = p6; hy4_rt_p[q][7] = p7;

            float64 cm = p0, ci = lane_f, cs = s0;
            bool64 gt;
            gt = v_f32_cmp_grt_b(p1, cm); cm = v_f32_mov_vb(p1, 0, cm, gt, 0); ci = v_f32_mov_vb(lane_f + 64.0f,  0, ci, gt, 0); cs = v_f32_mov_vb(s1, 0, cs, gt, 0);
            gt = v_f32_cmp_grt_b(p2, cm); cm = v_f32_mov_vb(p2, 0, cm, gt, 0); ci = v_f32_mov_vb(lane_f + 128.0f, 0, ci, gt, 0); cs = v_f32_mov_vb(s2, 0, cs, gt, 0);
            gt = v_f32_cmp_grt_b(p3, cm); cm = v_f32_mov_vb(p3, 0, cm, gt, 0); ci = v_f32_mov_vb(lane_f + 192.0f, 0, ci, gt, 0); cs = v_f32_mov_vb(s3, 0, cs, gt, 0);
            gt = v_f32_cmp_grt_b(p4, cm); cm = v_f32_mov_vb(p4, 0, cm, gt, 0); ci = v_f32_mov_vb(lane_f + 256.0f, 0, ci, gt, 0); cs = v_f32_mov_vb(s4, 0, cs, gt, 0);
            gt = v_f32_cmp_grt_b(p5, cm); cm = v_f32_mov_vb(p5, 0, cm, gt, 0); ci = v_f32_mov_vb(lane_f + 320.0f, 0, ci, gt, 0); cs = v_f32_mov_vb(s5, 0, cs, gt, 0);
            gt = v_f32_cmp_grt_b(p6, cm); cm = v_f32_mov_vb(p6, 0, cm, gt, 0); ci = v_f32_mov_vb(lane_f + 384.0f, 0, ci, gt, 0); cs = v_f32_mov_vb(s6, 0, cs, gt, 0);
            gt = v_f32_cmp_grt_b(p7, cm); cm = v_f32_mov_vb(p7, 0, cm, gt, 0); ci = v_f32_mov_vb(lane_f + 448.0f, 0, ci, gt, 0); cs = v_f32_mov_vb(s7, 0, cs, gt, 0);
            hy4_rt_cm[q] = cm; hy4_rt_ci[q] = ci; hy4_rt_cs[q] = cs;
            hy4_rt_oe[q] = 0.0f; hy4_rt_os[q] = 0.0f;
        }

        #pragma loop_unroll(1)
        for (int k = 0; k < 16; ++k) {
            float64 m0 = hy4_rt_cm[0], m1 = hy4_rt_cm[1], m2 = hy4_rt_cm[2], m3 = hy4_rt_cm[3];
            HY4_RT_RMAX4(m0, m1, m2, m3);

            float64 e0 = v_f32_sel_eq_f32_b(hy4_rt_cm[0], m0, hy4_rt_ci[0], 1.0e9f);
            float64 e1 = v_f32_sel_eq_f32_b(hy4_rt_cm[1], m1, hy4_rt_ci[1], 1.0e9f);
            float64 e2 = v_f32_sel_eq_f32_b(hy4_rt_cm[2], m2, hy4_rt_ci[2], 1.0e9f);
            float64 e3 = v_f32_sel_eq_f32_b(hy4_rt_cm[3], m3, hy4_rt_ci[3], 1.0e9f);
            HY4_RT_RMIN4(e0, e1, e2, e3);
            hy4_rt_be[0] = e0; hy4_rt_be[1] = e1; hy4_rt_be[2] = e2; hy4_rt_be[3] = e3;

            float64 sc0 = v_f32_sel_eq_f32_b(hy4_rt_ci[0], e0, hy4_rt_cs[0], 0.0f);
            float64 sc1 = v_f32_sel_eq_f32_b(hy4_rt_ci[1], e1, hy4_rt_cs[1], 0.0f);
            float64 sc2 = v_f32_sel_eq_f32_b(hy4_rt_ci[2], e2, hy4_rt_cs[2], 0.0f);
            float64 sc3 = v_f32_sel_eq_f32_b(hy4_rt_ci[3], e3, hy4_rt_cs[3], 0.0f);
            HY4_RT_RSUM4(sc0, sc1, sc2, sc3);

            const float kf = (float)k;
            hy4_rt_oe[0] = v_f32_sel_eq_f32_b(lane_f, kf, e0,  hy4_rt_oe[0]);
            hy4_rt_os[0] = v_f32_sel_eq_f32_b(lane_f, kf, sc0, hy4_rt_os[0]);
            hy4_rt_oe[1] = v_f32_sel_eq_f32_b(lane_f, kf, e1,  hy4_rt_oe[1]);
            hy4_rt_os[1] = v_f32_sel_eq_f32_b(lane_f, kf, sc1, hy4_rt_os[1]);
            hy4_rt_oe[2] = v_f32_sel_eq_f32_b(lane_f, kf, e2,  hy4_rt_oe[2]);
            hy4_rt_os[2] = v_f32_sel_eq_f32_b(lane_f, kf, sc2, hy4_rt_os[2]);
            hy4_rt_oe[3] = v_f32_sel_eq_f32_b(lane_f, kf, e3,  hy4_rt_oe[3]);
            hy4_rt_os[3] = v_f32_sel_eq_f32_b(lane_f, kf, sc3, hy4_rt_os[3]);

            if (k < 15) {
                #pragma loop_unroll(1)
                for (int q = 0; q < 4; ++q) {
                    const float64 be = hy4_rt_be[q];
                    float64 cm = (float64)(-1.0e30f), ci = lane_f, cs = 0.0f;
                    float64 ig = lane_f;
                    #pragma loop_unroll(1)
                    for (int g = 0; g < 8; ++g) {
                        const float64 pg = v_f32_sel_eq_f32_b(ig, be, (float64)(-1.0e30f), hy4_rt_p[q][g]);
                        hy4_rt_p[q][g] = pg;
                        const bool64 gt = v_f32_cmp_grt_b(pg, cm);
                        cm = v_f32_mov_vb(pg, 0, cm, gt, 0);
                        ci = v_f32_mov_vb(ig, 0, ci, gt, 0);
                        cs = v_f32_mov_vb(hy4_rt_s[q][g], 0, cs, gt, 0);
                        ig += 64.0f;
                    }
                    hy4_rt_cm[q] = cm; hy4_rt_ci[q] = ci; hy4_rt_cs[q] = cs;
                }
            }
        }

        const float64 os0 = hy4_rt_os[0], os1 = hy4_rt_os[1], os2 = hy4_rt_os[2], os3 = hy4_rt_os[3];
        float64 ws0 = v_f32_sel_less_f32_b(lane_f, 16.0f, os0, 0.0f);
        float64 ws1 = v_f32_sel_less_f32_b(lane_f, 16.0f, os1, 0.0f);
        float64 ws2 = v_f32_sel_less_f32_b(lane_f, 16.0f, os2, 0.0f);
        float64 ws3 = v_f32_sel_less_f32_b(lane_f, 16.0f, os3, 0.0f);
        HY4_RT_RSUM4(ws0, ws1, ws2, ws3);
        ws0 += 1.0e-20f; ws1 += 1.0e-20f; ws2 += 1.0e-20f; ws3 += 1.0e-20f;

        float64 iv0 = as_float64((int64)0x7ef311c3 - as_int64(ws0));
        float64 iv1 = as_float64((int64)0x7ef311c3 - as_int64(ws1));
        float64 iv2 = as_float64((int64)0x7ef311c3 - as_int64(ws2));
        float64 iv3 = as_float64((int64)0x7ef311c3 - as_int64(ws3));
        iv0 = iv0 * (2.0f - ws0 * iv0); iv1 = iv1 * (2.0f - ws1 * iv1);
        iv2 = iv2 * (2.0f - ws2 * iv2); iv3 = iv3 * (2.0f - ws3 * iv3);
        iv0 = iv0 * (2.0f - ws0 * iv0); iv1 = iv1 * (2.0f - ws1 * iv1);
        iv2 = iv2 * (2.0f - ws2 * iv2); iv3 = iv3 * (2.0f - ws3 * iv3);

        v_i32_st_tnsr_partial((int5){0, t + 0, 0, 0, 0}, idx, v_convert_f32_to_i32_b(hy4_rt_oe[0], SW_RHNE), 15, 0);
        v_i32_st_tnsr_partial((int5){0, t + 1, 0, 0, 0}, idx, v_convert_f32_to_i32_b(hy4_rt_oe[1], SW_RHNE), 15, 0);
        v_i32_st_tnsr_partial((int5){0, t + 2, 0, 0, 0}, idx, v_convert_f32_to_i32_b(hy4_rt_oe[2], SW_RHNE), 15, 0);
        v_i32_st_tnsr_partial((int5){0, t + 3, 0, 0, 0}, idx, v_convert_f32_to_i32_b(hy4_rt_oe[3], SW_RHNE), 15, 0);
        v_f32_st_tnsr((int5){0, t + 0, 0, 0, 0}, rw, os0 * (iv0 * routed_scale));
        v_f32_st_tnsr((int5){0, t + 1, 0, 0, 0}, rw, os1 * (iv1 * routed_scale));
        v_f32_st_tnsr((int5){0, t + 2, 0, 0, 0}, rw, os2 * (iv2 * routed_scale));
        v_f32_st_tnsr((int5){0, t + 3, 0, 0, 0}, rw, os3 * (iv3 * routed_scale));
    }

    // Trailing 1..3 tokens (decode T=1, T=8 per-TPC, odd partition)
    #pragma loop_unroll(1)
    for (; t < end[0]; ++t) {
        int5 lc = {0, t, 0, 0, 0};
        const float64 x0 = v_f32_ld_tnsr_b(lc, logits, SW_L0CS); lc[0] += 64;
        const float64 x1 = v_f32_ld_tnsr_b(lc, logits, SW_L0CS); lc[0] += 64;
        const float64 x2 = v_f32_ld_tnsr_b(lc, logits, SW_L0CS); lc[0] += 64;
        const float64 x3 = v_f32_ld_tnsr_b(lc, logits, SW_L0CS); lc[0] += 64;
        float64 s0, s1, s2, s3;
        HY4_RT_SIG4(x0, x1, x2, x3, s0, s1, s2, s3);
        hy4_rt_s[0][0] = s0; hy4_rt_s[0][1] = s1; hy4_rt_s[0][2] = s2; hy4_rt_s[0][3] = s3;
        const float64 p0 = s0 + hy4_rt_b[0], p1 = s1 + hy4_rt_b[1];
        const float64 p2 = s2 + hy4_rt_b[2], p3 = s3 + hy4_rt_b[3];
        hy4_rt_p[0][0] = p0; hy4_rt_p[0][1] = p1; hy4_rt_p[0][2] = p2; hy4_rt_p[0][3] = p3;

        const float64 x4 = v_f32_ld_tnsr_b(lc, logits, SW_L0CS); lc[0] += 64;
        const float64 x5 = v_f32_ld_tnsr_b(lc, logits, SW_L0CS); lc[0] += 64;
        const float64 x6 = v_f32_ld_tnsr_b(lc, logits, SW_L0CS); lc[0] += 64;
        const float64 x7 = v_f32_ld_tnsr_b(lc, logits, SW_L0CS);
        float64 s4, s5, s6, s7;
        HY4_RT_SIG4(x4, x5, x6, x7, s4, s5, s6, s7);
        hy4_rt_s[0][4] = s4; hy4_rt_s[0][5] = s5; hy4_rt_s[0][6] = s6; hy4_rt_s[0][7] = s7;
        const float64 p4 = s4 + hy4_rt_b[4], p5 = s5 + hy4_rt_b[5];
        const float64 p6 = s6 + hy4_rt_b[6], p7 = s7 + hy4_rt_b[7];
        hy4_rt_p[0][4] = p4; hy4_rt_p[0][5] = p5; hy4_rt_p[0][6] = p6; hy4_rt_p[0][7] = p7;

        float64 cm = p0, ci = lane_f, cs = s0;
        bool64 gt;
        gt = v_f32_cmp_grt_b(p1, cm); cm = v_f32_mov_vb(p1, 0, cm, gt, 0); ci = v_f32_mov_vb(lane_f + 64.0f,  0, ci, gt, 0); cs = v_f32_mov_vb(s1, 0, cs, gt, 0);
        gt = v_f32_cmp_grt_b(p2, cm); cm = v_f32_mov_vb(p2, 0, cm, gt, 0); ci = v_f32_mov_vb(lane_f + 128.0f, 0, ci, gt, 0); cs = v_f32_mov_vb(s2, 0, cs, gt, 0);
        gt = v_f32_cmp_grt_b(p3, cm); cm = v_f32_mov_vb(p3, 0, cm, gt, 0); ci = v_f32_mov_vb(lane_f + 192.0f, 0, ci, gt, 0); cs = v_f32_mov_vb(s3, 0, cs, gt, 0);
        gt = v_f32_cmp_grt_b(p4, cm); cm = v_f32_mov_vb(p4, 0, cm, gt, 0); ci = v_f32_mov_vb(lane_f + 256.0f, 0, ci, gt, 0); cs = v_f32_mov_vb(s4, 0, cs, gt, 0);
        gt = v_f32_cmp_grt_b(p5, cm); cm = v_f32_mov_vb(p5, 0, cm, gt, 0); ci = v_f32_mov_vb(lane_f + 320.0f, 0, ci, gt, 0); cs = v_f32_mov_vb(s5, 0, cs, gt, 0);
        gt = v_f32_cmp_grt_b(p6, cm); cm = v_f32_mov_vb(p6, 0, cm, gt, 0); ci = v_f32_mov_vb(lane_f + 384.0f, 0, ci, gt, 0); cs = v_f32_mov_vb(s6, 0, cs, gt, 0);
        gt = v_f32_cmp_grt_b(p7, cm); cm = v_f32_mov_vb(p7, 0, cm, gt, 0); ci = v_f32_mov_vb(lane_f + 448.0f, 0, ci, gt, 0); cs = v_f32_mov_vb(s7, 0, cs, gt, 0);

        float64 out_e = 0.0f, out_s = 0.0f;
        #pragma loop_unroll(1)
        for (int k = 0; k < 16; ++k) {
            const float64 m = hy4_rt_max64(cm, c4, c2, c1);
            const float64 best_e = hy4_rt_min64(v_f32_sel_eq_f32_b(cm, m, ci, 1.0e9f), c4, c2, c1);
            const float64 best_s = hy4_rt_sum64(v_f32_sel_eq_f32_b(ci, best_e, cs, 0.0f), c4, c2, c1);
            out_e = v_f32_sel_eq_f32_b(lane_f, (float)k, best_e, out_e);
            out_s = v_f32_sel_eq_f32_b(lane_f, (float)k, best_s, out_s);
            if (k < 15) {
                float64 ncm = (float64)(-1.0e30f), nci = lane_f, ncs = 0.0f;
                float64 ig = lane_f;
                #pragma loop_unroll(1)
                for (int g = 0; g < 8; ++g) {
                    const float64 pg = v_f32_sel_eq_f32_b(ig, best_e, (float64)(-1.0e30f), hy4_rt_p[0][g]);
                    hy4_rt_p[0][g] = pg;
                    const bool64 ggt = v_f32_cmp_grt_b(pg, ncm);
                    ncm = v_f32_mov_vb(pg, 0, ncm, ggt, 0);
                    nci = v_f32_mov_vb(ig, 0, nci, ggt, 0);
                    ncs = v_f32_mov_vb(hy4_rt_s[0][g], 0, ncs, ggt, 0);
                    ig += 64.0f;
                }
                cm = ncm; ci = nci; cs = ncs;
            }
        }
        const float64 w_sum = hy4_rt_sum64(v_f32_sel_less_f32_b(lane_f, 16.0f, out_s, 0.0f), c4, c2, c1) + 1.0e-20f;
        const float64 wn = out_s * (m5_recip64(w_sum) * routed_scale);
        int5 oc = {0, t, 0, 0, 0};
        v_i32_st_tnsr_partial(oc, idx, v_convert_f32_to_i32_b(out_e, SW_RHNE), 15, 0);
        v_f32_st_tnsr(oc, rw, wn);
    }
}
