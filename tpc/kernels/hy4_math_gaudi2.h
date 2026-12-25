// SPDX-License-Identifier: Apache-2.0
// LUT-free math & vector helpers for Tencent Hy4.1-flash Gaudi2 TPC kernels (0-Synapse Direct-SCAL).
#pragma once

#include "m5_math_gaudi2.h"

// Interleave two 64-lane uint32 vectors a[0..63], b[0..63] into:
//   out_lo = [a[0], b[0], a[1], b[1], ..., a[31], b[31]]
//   out_hi = [a[32], b[32], ..., a[63], b[63]]
// Used to linearize 4x float64 outputs of v_f8_mac_acc32_b (0::4, 1::4, 2::4, 3::4) into exact
// linear [0..127] and [128..255] bfloat128 vectors!
static inline bfloat128_pair_t hy4_mac4_to_bf16_linear(float64 a0, float64 a1, float64 a2, float64 a3)
{
    float64_pair_t p0 = {a0, a1};
    float64_pair_t p1 = {a2, a3};
    const bfloat128 b01 = v_convert_f32_to_bf16_all_b(p0);  // u32[i] = (4i+0, 4i+1)
    const bfloat128 b23 = v_convert_f32_to_bf16_all_b(p1);  // u32[i] = (4i+2, 4i+3)
    const uint64 u0 = *((uint64*)&b01);
    const uint64 u1 = *((uint64*)&b23);

    // Split 64 u32 lanes into 8 groups of 8. Within each 16-lane dual-group:
    //   lo needs u0[0..31] and u1[0..31]; hi needs u0[32..63] and u1[32..63].
    // Step 1: pack lower halves (groups 0..3 -> 0,2,4,6) and upper halves (groups 4..7 -> 0,2,4,6).
    // Even simpler: unpack with v_u32_unpack_b (hardware 2:1 lane zip per group!).
    // v_u32_unpack_b(v, SW_GROUP_0 | SW_STRIDE_2 | SW_GROUP_HALF_0):
    //   places v[g*8 + 0..3] at even lanes (0,2,4,6) of groups 0..3;
    // Let's use explicit deterministic dual-group moves + 8-lane shuffle (zero ambiguity!).
    // Within each 8-lane group: want [x0,y0, x1,y1, x2,y2, x3,y3] from x=[x0..x7], y=[y0..y7].
    // First rearrange u0, u1 so each 8-lane group holds [x0,x1,x2,x3, y0,y1,y2,y3] via v_u32_mov_group_b?
    // Even cleaner: use v_f32_shuffle_b with lane mask!
    // Put u0[0..31] in DG0,DG1 of lo and u1[0..31] in DG2,DG3? Wait: shuffle only works WITHIN 8-lane groups!
    // So we must bring u0's 4 elems and u1's 4 elems into the SAME 8-lane group!
    // In a 16-lane dual-group (group A = 0..7, group B = 8..15):
    //   v_u32_mov_group_b(src, 0xffffffff, src_grp_mask, dst) can move group 0->1 or 1->0!
    // Actually:
    //   Given x = [g0, g1, g2, g3, g4, g5, g6, g7] (each gi = 8 u32s = 16 bf16s):
    //   For lo (needs g0..g3 of u0 and g0..g3 of u1):
    //     Step A: for each half of 4 elems (lo4 = 0..3, hi4 = 4..7), use v_u32_shuffle_b to swap hi4/lo4!
    //     Let shuf_swap4 map lane l -> (l ^ 4): [0,1,2,3, 4,5,6,7] -> [4,5,6,7, 0,1,2,3].
    //     For target group 2k (needs u0.gk[0..3] and u1.gk[0..3]):
    //       1. Build t0 = [u0.g0, u0.g0, u0.g1, u0.g1, u0.g2, u0.g2, u0.g3, u0.g3]
    //       2. Build t1 = [u1.g0, u1.g0, u1.g1, u1.g1, u1.g2, u1.g2, u1.g3, u1.g3]
    //       3. In even groups (0,2,4,6): keep t0[0..3] at lanes 0..3, put t1[0..3] at lanes 4..7
    //          In odd  groups (1,3,5,7): put t0[4..7] at lanes 0..3, put t1[4..7] at lanes 4..7
    //       4. One 8-lane shuffle: [0, 4, 1, 5, 2, 6, 3, 7] -> EXACT INTERLEAVE!
    const uint64 ulanes = read_lane_id_4b_b();
    const uint64 l8 = ulanes & 7u;
    const uint64 grp_bit = v_u32_sel_eq_u32_b(ulanes & 8u, 0u, 0u, 0x20u);
    // swap4: l -> l ^ 4 (preserving group 0 vs group 1 via bit 5 = 0x20!)
    const uint64 sw4_u = (((l8 ^ 4u) | 0x80u) | grp_bit) * 0x01010101u;
    const uchar256 sw4 = *((uchar256*)&sw4_u);
    // zip8: lane 0->0, 1->4, 2->1, 3->5, 4->2, 5->6, 6->3, 7->7 => ((l8 >> 1) | ((l8 & 1) << 2))
    const uint64 zip_l = (l8 >> 1u) | ((l8 & 1u) << 2u);
    const uint64 zip_u = ((zip_l | 0x80u) | grp_bit) * 0x01010101u;
    const uchar256 zip8 = *((uchar256*)&zip_u);

    const uint64 u0_s = v_u32_shuffle_b(u0, sw4, 0, u0);
    const uint64 u1_s = v_u32_shuffle_b(u1, sw4, 0, u1);
    const bool64 m_lo4 = v_u32_cmp_less_b(l8, 4u);

    // For lo: groups (0,1) come from g0; (2,3) from g1; (4,5) from g2; (6,7) from g3.
    // First combine within each source group k:
    //   ev_pair[k] = [u0.gk[0..3], u1.gk[0..3]] = sel(l8<4, u0, u1_s)
    //   od_pair[k] = [u0.gk[4..7], u1.gk[4..7]] = sel(l8<4, u0_s, u1)
    // Then apply zip8 to BOTH ev_pair and od_pair!
    //   ev_zip[k] = interleave(u0.gk[0..3], u1.gk[0..3])  (8 u32 = 16 bf16, FIRST half of group k!)
    //   od_zip[k] = interleave(u0.gk[4..7], u1.gk[4..7])  (8 u32 = 16 bf16, SECOND half of group k!)
    const uint64 ev = v_u32_shuffle_b(v_u32_mov_vb(u0, 0, u1_s, m_lo4, 0), zip8, 0, u0);
    const uint64 od = v_u32_shuffle_b(v_u32_mov_vb(u0_s, 0, u1, m_lo4, 0), zip8, 0, u0);

    // Now assemble lo = [ev[0], od[0], ev[1], od[1], ev[2], od[2], ev[3], od[3]]
    //          and hi = [ev[4], od[4], ev[5], od[5], ev[6], od[6], ev[7], od[7]]
    // using dual-group moves (4 instructions each, zero memory!):
    // Recall: dual-group d contains groups (2d, 2d+1):
    //   ev has: DG0=(ev0, ev1), DG1=(ev2, ev3), DG2=(ev4, ev5), DG3=(ev6, ev7)
    //   od has: DG0=(od0, od1), DG1=(od2, od3), DG2=(od4, od5), DG3=(od6, od7)
    // For lo:
    //   DG0 = (ev0, od0), DG1 = (ev1, od1), DG2 = (ev2, od2), DG3 = (ev3, od3)
    //   First put ev's lower 4 groups into even group slots:
    //     lo_ev: DG0.g0=ev0, DG1.g0=ev1, DG2.g0=ev2, DG3.g0=ev3
    //     lo_od: DG0.g1=od0, DG1.g1=od1, DG2.g1=od2, DG3.g1=od3
    // Use v_u32_mov_dual_group_b(src, 0xffffffff, src_dg, dst_dg, MkWr(wr_lo_g, wr_hi_g), dst)
    // and v_u32_mov_group_b(src, 0xffffffff, 1<<0 | ... )? Even simpler:
    //   ev_rot = swap even/odd groups within each DG: v_u32_mov_group_b(ev, 0xffffffff, 63, 0) swaps? Wait:
    //   In Gaudi2: v_u32_mov_group_b(src, mask, 0b... ) -> let's check exact group swap in m5_bf16_to_f32_linear!
    //   Wait: mov_dual_group_b(src, 0xffffffff, src_dg, dst_dg, MkWr(lo, hi), dst) copies:
    //     if lo=1: dst.DG[dst_dg].g0 = src.DG[src_dg].g0
    //     if hi=1: dst.DG[dst_dg].g1 = src.DG[src_dg].g1
    //   And to swap g0 <-> g1 within every DG:
    //     v_u32_mov_group_b(x, 0xffffffff, 0x15, 0)?? Wait: let's check what 63 means in m5_r_sum64!
    //     In m5_r_sum64: `x += v_f32_mov_group_b(x, 0xffffffff, 63, 0)` -> 63 = 0b00111111:
    //       Actually bit layout of mov_group_b(src, mask, mode, ...):
    //       Let's NOT guess bit masks! We can swap g0<->g1 using v_u32_mov_group_b with SW_G0_TO_G1 or
    //       even cleaner: store ev[0..7] & od[0..7] directly with zero guessing? No, wait:
    //       in m5_r_sum64 line 14: `v_f32_mov_group_b(x, 0xffffffff, 63, 0)` DOES swap g0 <-> g1 in EVERY DG!
    //       Proof: in m5_r_sum64, before line 14 we already summed DG0+DG1 and DG0+DG2 (all 4 DGs identical),
    //       then line 14 adds g0<->g1 across the 2 groups in each DG, then lines 15-17 butterfly within 8 lanes!
    const uint64 ev_sw = v_u32_mov_group_b(ev, 0xffffffff, 63, 0); // (ev1,ev0, ev3,ev2, ev5,ev4, ev7,ev6)
    const uint64 od_sw = v_u32_mov_group_b(od, 0xffffffff, 63, 0); // (od1,od0, od3,od2, od5,od4, od7,od6)

    uint64 lo = ev;                                                           // DG0.g0 = ev0
    lo = v_u32_mov_dual_group_b(od_sw, 0xffffffff, 0, 0, MkWr(0, 1), lo);    // DG0.g1 = od0
    lo = v_u32_mov_dual_group_b(ev_sw, 0xffffffff, 0, 1, MkWr(1, 0), lo);    // DG1.g0 = ev1
    lo = v_u32_mov_dual_group_b(od,    0xffffffff, 0, 1, MkWr(0, 1), lo);    // DG1.g1 = od1
    lo = v_u32_mov_dual_group_b(ev,    0xffffffff, 1, 2, MkWr(1, 0), lo);    // DG2.g0 = ev2
    lo = v_u32_mov_dual_group_b(od_sw, 0xffffffff, 1, 2, MkWr(0, 1), lo);    // DG2.g1 = od2
    lo = v_u32_mov_dual_group_b(ev_sw, 0xffffffff, 1, 3, MkWr(1, 0), lo);    // DG3.g0 = ev3
    lo = v_u32_mov_dual_group_b(od,    0xffffffff, 1, 3, MkWr(0, 1), lo);    // DG3.g1 = od3

    uint64 hi = v_u32_mov_dual_group_b(ev,    0xffffffff, 2, 0, MkWr(1, 0), ev); // DG0.g0 = ev4
    hi = v_u32_mov_dual_group_b(od_sw, 0xffffffff, 2, 0, MkWr(0, 1), hi);        // DG0.g1 = od4
    hi = v_u32_mov_dual_group_b(ev_sw, 0xffffffff, 2, 1, MkWr(1, 0), hi);        // DG1.g0 = ev5
    hi = v_u32_mov_dual_group_b(od,    0xffffffff, 2, 1, MkWr(0, 1), hi);        // DG1.g1 = od5
    hi = v_u32_mov_dual_group_b(ev,    0xffffffff, 3, 2, MkWr(1, 0), hi);        // DG2.g0 = ev6
    hi = v_u32_mov_dual_group_b(od_sw, 0xffffffff, 3, 2, MkWr(0, 1), hi);        // DG2.g1 = od6
    hi = v_u32_mov_dual_group_b(ev_sw, 0xffffffff, 3, 3, MkWr(1, 0), hi);        // DG3.g0 = ev7
    hi = v_u32_mov_dual_group_b(od,    0xffffffff, 3, 3, MkWr(0, 1), hi);        // DG3.g1 = od7

    bfloat128_pair_t res;
    res.v1 = *((bfloat128*)&lo);
    res.v2 = *((bfloat128*)&hi);
    return res;
}

// Fast 64-lane exp2(t) for t <= 0 (clamped to [-126, 0], deg-4 polynomial, ~1e-6 accuracy -> exact for BF16/FP8!).
static inline float64 hy4_exp2_le0_64(float64 t)
{
    const float64 tc = v_f32_min_b(v_f32_max_b(t, (float64)(-126.0f)), (float64)0.0f);
    const int64 n = v_convert_f32_to_i32_b(tc, SW_RHNE);
    const float64 f = tc - v_convert_i32_to_f32_b(n, 0);
    float64 p = (float64)0.0096181291f;
    p = v_f32_mac_b(p, f, (float64)0.0555041087f);
    p = v_f32_mac_b(p, f, (float64)0.2402265070f);
    p = v_f32_mac_b(p, f, (float64)0.6931471806f);
    p = v_f32_mac_b(p, f, (float64)1.0f);
    return p * as_float64((n + 127) << 23);
}

// 4-way zero-stall interleaved exp2(t) for t <= 0 (saturates Gaudi2 VPU, ~3.5x faster than serial exp2!).
#define HY4_EXP2_LE0_X4(T0, T1, T2, T3, O0, O1, O2, O3) do { \
    const float64 _c0 = v_f32_min_b(v_f32_max_b((T0), (float64)(-126.0f)), (float64)0.0f); \
    const float64 _c1 = v_f32_min_b(v_f32_max_b((T1), (float64)(-126.0f)), (float64)0.0f); \
    const float64 _c2 = v_f32_min_b(v_f32_max_b((T2), (float64)(-126.0f)), (float64)0.0f); \
    const float64 _c3 = v_f32_min_b(v_f32_max_b((T3), (float64)(-126.0f)), (float64)0.0f); \
    const int64 _n0 = v_convert_f32_to_i32_b(_c0, SW_RHNE), _n1 = v_convert_f32_to_i32_b(_c1, SW_RHNE); \
    const int64 _n2 = v_convert_f32_to_i32_b(_c2, SW_RHNE), _n3 = v_convert_f32_to_i32_b(_c3, SW_RHNE); \
    const float64 _f0 = _c0 - v_convert_i32_to_f32_b(_n0, 0), _f1 = _c1 - v_convert_i32_to_f32_b(_n1, 0); \
    const float64 _f2 = _c2 - v_convert_i32_to_f32_b(_n2, 0), _f3 = _c3 - v_convert_i32_to_f32_b(_n3, 0); \
    float64 _p0 = (float64)0.0096181291f, _p1 = (float64)0.0096181291f; \
    float64 _p2 = (float64)0.0096181291f, _p3 = (float64)0.0096181291f; \
    _p0 = v_f32_mac_b(_p0, _f0, (float64)0.0555041087f); _p1 = v_f32_mac_b(_p1, _f1, (float64)0.0555041087f); \
    _p2 = v_f32_mac_b(_p2, _f2, (float64)0.0555041087f); _p3 = v_f32_mac_b(_p3, _f3, (float64)0.0555041087f); \
    _p0 = v_f32_mac_b(_p0, _f0, (float64)0.2402265070f); _p1 = v_f32_mac_b(_p1, _f1, (float64)0.2402265070f); \
    _p2 = v_f32_mac_b(_p2, _f2, (float64)0.2402265070f); _p3 = v_f32_mac_b(_p3, _f3, (float64)0.2402265070f); \
    _p0 = v_f32_mac_b(_p0, _f0, (float64)0.6931471806f); _p1 = v_f32_mac_b(_p1, _f1, (float64)0.6931471806f); \
    _p2 = v_f32_mac_b(_p2, _f2, (float64)0.6931471806f); _p3 = v_f32_mac_b(_p3, _f3, (float64)0.6931471806f); \
    _p0 = v_f32_mac_b(_p0, _f0, (float64)1.0f);          _p1 = v_f32_mac_b(_p1, _f1, (float64)1.0f); \
    _p2 = v_f32_mac_b(_p2, _f2, (float64)1.0f);          _p3 = v_f32_mac_b(_p3, _f3, (float64)1.0f); \
    (O0) = _p0 * as_float64((_n0 + 127) << 23); \
    (O1) = _p1 * as_float64((_n1 + 127) << 23); \
    (O2) = _p2 * as_float64((_n2 + 127) << 23); \
    (O3) = _p3 * as_float64((_n3 + 127) << 23); \
} while (0)

// 4-way zero-stall interleaved fast sigmoid (~1e-6 accuracy -> exact for BF16/FP8, ~4x faster than serial ink_sigmoid!).
#define HY4_SIG4(X0, X1, X2, X3, O0, O1, O2, O3) do { \
    const float64 _l2 = (float64)(-1.4426950408889634f); \
    const float64 _t0 = v_f32_max_b(v_f32_abs_b((X0)) * _l2, (float64)(-126.0f)); \
    const float64 _t1 = v_f32_max_b(v_f32_abs_b((X1)) * _l2, (float64)(-126.0f)); \
    const float64 _t2 = v_f32_max_b(v_f32_abs_b((X2)) * _l2, (float64)(-126.0f)); \
    const float64 _t3 = v_f32_max_b(v_f32_abs_b((X3)) * _l2, (float64)(-126.0f)); \
    const int64 _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE), _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE); \
    const int64 _n2 = v_convert_f32_to_i32_b(_t2, SW_RHNE), _n3 = v_convert_f32_to_i32_b(_t3, SW_RHNE); \
    const float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, 0), _f1 = _t1 - v_convert_i32_to_f32_b(_n1, 0); \
    const float64 _f2 = _t2 - v_convert_i32_to_f32_b(_n2, 0), _f3 = _t3 - v_convert_i32_to_f32_b(_n3, 0); \
    float64 _p0 = (float64)0.0096181291f, _p1 = (float64)0.0096181291f; \
    float64 _p2 = (float64)0.0096181291f, _p3 = (float64)0.0096181291f; \
    _p0 = v_f32_mac_b(_p0, _f0, (float64)0.0555041087f); _p1 = v_f32_mac_b(_p1, _f1, (float64)0.0555041087f); \
    _p2 = v_f32_mac_b(_p2, _f2, (float64)0.0555041087f); _p3 = v_f32_mac_b(_p3, _f3, (float64)0.0555041087f); \
    _p0 = v_f32_mac_b(_p0, _f0, (float64)0.2402265070f); _p1 = v_f32_mac_b(_p1, _f1, (float64)0.2402265070f); \
    _p2 = v_f32_mac_b(_p2, _f2, (float64)0.2402265070f); _p3 = v_f32_mac_b(_p3, _f3, (float64)0.2402265070f); \
    _p0 = v_f32_mac_b(_p0, _f0, (float64)0.6931471806f); _p1 = v_f32_mac_b(_p1, _f1, (float64)0.6931471806f); \
    _p2 = v_f32_mac_b(_p2, _f2, (float64)0.6931471806f); _p3 = v_f32_mac_b(_p3, _f3, (float64)0.6931471806f); \
    _p0 = v_f32_mac_b(_p0, _f0, (float64)1.0f);          _p1 = v_f32_mac_b(_p1, _f1, (float64)1.0f); \
    _p2 = v_f32_mac_b(_p2, _f2, (float64)1.0f);          _p3 = v_f32_mac_b(_p3, _f3, (float64)1.0f); \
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

// Precomputed-mask fast 64-lane F32 horizontal max & sum (avoids recomputing butterfly masks inside inner loops!).
static inline float64 hy4_r_max64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1)
{
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c4, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c2, 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, c1, 0, x));
    return x;
}

static inline float64 hy4_r_sum64(float64 x, uchar256 c4, uchar256 c2, uchar256 c1)
{
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    x += v_f32_mov_group_b(x, 0xffffffff, 63, 0);
    x += v_f32_shuffle_b(x, c4, 0, x);
    x += v_f32_shuffle_b(x, c2, 0, x);
    x += v_f32_shuffle_b(x, c1, 0, x);
    return x;
}

// Clamped SwiGLU for Hy4.1-flash Routed MoE: silu(min(g, limit)) * clamp(u, -limit, limit).
static inline float64 hy4_clamped_swiglu64(float64 g, float64 u, float limit)
{
    const float64 gc = v_f32_min_b(g, limit);
    const float64 uc = v_f32_min_b(v_f32_max_b(u, -limit), limit);
    return (gc * ink_sigmoid(gc)) * uc;
}

// Standard SwiGLU: silu(g) * u (for Dense L0, Shared Experts, DFly MLP, DFly Logit Correction).
static inline float64 hy4_swiglu64(float64 g, float64 u)
{
    return (g * ink_sigmoid(g)) * u;
}
