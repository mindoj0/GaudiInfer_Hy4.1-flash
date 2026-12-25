// SPDX-License-Identifier: Apache-2.0
// LUT-free math & vector helpers for Mistral 5 (NemoChonk) Gaudi2 TPC kernels (Synapse & Direct safe).
#pragma once

#include "ink_math_gaudi2.h"

// 64-lane F32 horizontal sum (broadcast to all 64 lanes, LUT-free, 12-op butterfly XOR-shuffle!).
static inline float64 m5_r_sum64(float64 x) {
    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    x += v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    x += v_f32_mov_group_b(x, 0xffffffff, 63, 0);
    x += v_f32_shuffle_b(x, *((uchar256*)&c4u), 0, x);
    x += v_f32_shuffle_b(x, *((uchar256*)&c2u), 0, x);
    x += v_f32_shuffle_b(x, *((uchar256*)&c1u), 0, x);
    return x;
}

// 4-way zero-stall interleaved 64-lane F32 horizontal sum (precomputed butterfly masks c4, c2, c1).
#define M5_SUM64_X4(X0, X1, X2, X3, C4, C2, C1) do { \
        (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
        (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
        (X2) += v_f32_mov_dual_group_all_b((X2), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
        (X3) += v_f32_mov_dual_group_all_b((X3), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
        (X0) += v_f32_mov_dual_group_all_b((X0), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
        (X1) += v_f32_mov_dual_group_all_b((X1), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
        (X2) += v_f32_mov_dual_group_all_b((X2), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
        (X3) += v_f32_mov_dual_group_all_b((X3), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
        (X0) += v_f32_mov_group_b((X0), 0xffffffff, 63, 0); \
        (X1) += v_f32_mov_group_b((X1), 0xffffffff, 63, 0); \
        (X2) += v_f32_mov_group_b((X2), 0xffffffff, 63, 0); \
        (X3) += v_f32_mov_group_b((X3), 0xffffffff, 63, 0); \
        (X0) += v_f32_shuffle_b((X0), (C4), 0, (X0)); \
        (X1) += v_f32_shuffle_b((X1), (C4), 0, (X1)); \
        (X2) += v_f32_shuffle_b((X2), (C4), 0, (X2)); \
        (X3) += v_f32_shuffle_b((X3), (C4), 0, (X3)); \
        (X0) += v_f32_shuffle_b((X0), (C2), 0, (X0)); \
        (X1) += v_f32_shuffle_b((X1), (C2), 0, (X1)); \
        (X2) += v_f32_shuffle_b((X2), (C2), 0, (X2)); \
        (X3) += v_f32_shuffle_b((X3), (C2), 0, (X3)); \
        (X0) += v_f32_shuffle_b((X0), (C1), 0, (X0)); \
        (X1) += v_f32_shuffle_b((X1), (C1), 0, (X1)); \
        (X2) += v_f32_shuffle_b((X2), (C1), 0, (X2)); \
        (X3) += v_f32_shuffle_b((X3), (C1), 0, (X3)); \
    } while (0)

static inline float64 m5_r_max64(float64 x) {
    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c4u), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c2u), 0, x));
    x = v_f32_max_b(x, v_f32_shuffle_b(x, *((uchar256*)&c1u), 0, x));
    return x;
}

static inline float64 m5_r_min64(float64 x) {
    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    x = v_f32_min_b(x, v_f32_mov_group_b(x, 0xffffffff, 63, 0));
    x = v_f32_min_b(x, v_f32_shuffle_b(x, *((uchar256*)&c4u), 0, x));
    x = v_f32_min_b(x, v_f32_shuffle_b(x, *((uchar256*)&c2u), 0, x));
    x = v_f32_min_b(x, v_f32_shuffle_b(x, *((uchar256*)&c1u), 0, x));
    return x;
}

// 64-lane F32 rsqrt (LUT-free, ~1 ulp via 3 Newton iterations).
static inline float64 m5_rsqrt64(float64 x) {
    float64 r = as_float64((int64)0x5f3759df - (as_int64(x) >> 1));
    const float64 h = x * 0.5f;
    r = r * (1.5f - h * (r * r));
    r = r * (1.5f - h * (r * r));
    r = r * (1.5f - h * (r * r));
    return r;
}

// Scalar LUT-free rsqrt, exp, sigmoid, ln, softplus.
static inline float m5_s_rsqrt(float x) {
    float r = as_float(0x5f3759df - (as_int(x) >> 1));
    const float h = x * 0.5f;
    r = r * (1.5f - h * r * r);
    r = r * (1.5f - h * r * r);
    r = r * (1.5f - h * r * r);
    return r;
}

static inline float m5_s_exp(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    const float t = x * 1.4426950408889634f;
    const int n = s_convert_f32_to_i32(t, SW_RHNE);
    const float f = t - (float)n;
    float p = 0.0013333558f;
    p = p * f + 0.0096181291f;
    p = p * f + 0.0555041087f;
    p = p * f + 0.2402265070f;
    p = p * f + 0.6931471806f;
    p = p * f + 1.0f;
    return p * as_float((n + 127) << 23);
}

static inline float m5_s_sigmoid(float x) {
    const float ax = x >= 0.0f ? x : -x;
    const float e = m5_s_exp(-ax);
    const float r = ink_srecip(1.0f + e);
    return x >= 0.0f ? r : (e * r);
}

static inline float m5_s_log(float x) {
    // x > 0: write x = 2^e * m with m in [sqrt(0.5), sqrt(2)], u = (m - 1)/(m + 1)
    int bits = as_int(x);
    int e = ((bits >> 23) & 0xff) - 127;
    float m = as_float((bits & 0x007fffff) | (127 << 23));
    if (m > 1.41421356237f) {
        m *= 0.5f;
        e += 1;
    }
    const float u = (m - 1.0f) * ink_srecip(m + 1.0f);
    const float u2 = u * u;
    float p = 0.2f;
    p = p * u2 + 0.2857142857f;
    p = p * u2 + 0.4f;
    p = p * u2 + 0.6666666667f;
    p = p * u2 + 2.0f;
    return (float)e * 0.69314718056f + u * p;
}

static inline float m5_s_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return m5_s_exp(x);
    return m5_s_log(1.0f + m5_s_exp(x));
}

static inline float64 m5_bf16_round(float64 x) {
    float64_pair_t p;
    p.v1 = x; p.v2 = x;
    return v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(p)).v1;
}

static inline float m5_s_bf16_round(float x) {
    const unsigned int u = (unsigned int)as_int(x);
    const unsigned int r = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    return as_float((int)r);
}

// Clamped squared ReLU: relu(bf16(scale * tanh(x / scale)))^2 (exact match to ML5 moe.py/mlp.py).
static inline float64 m5_clamped_relu2(float64 x, float scale, float inv_scale) {
    const float64 c = m5_bf16_round(scale * ink_tanh(x * inv_scale));
    const float64 r = v_f32_max_b(c, 0.0f);
    return r * r;
}

// Convert bfloat128 [0..127] to two LINEAR float64 vectors [0..63] and [64..127].
static inline float64_pair_t m5_bf16_to_f32_linear(bfloat128 input) {
    bfloat128_pair_t unpacked;
    unpacked.v1 = v_bf16_unpack_b(
        input, ((e_group_0) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), unpacked.v1);
    unpacked.v2 = v_bf16_unpack_b(
        input, ((e_group_1) << 8) | ((e_every_second_element) << 9) | ((e_lower_half_group) << 10), unpacked.v2);
    const bfloat128 fg = unpacked.v1;
    unpacked.v1 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 0, 1, MkWr(1, 1), unpacked.v1);
    unpacked.v1 = v_bf16_mov_dual_group_b(fg,          0xFFFFFFFF, 1, 2, MkWr(1, 1), unpacked.v1);
    unpacked.v1 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 1, 3, MkWr(1, 1), unpacked.v1);

    unpacked.v2 = v_bf16_mov_dual_group_b(fg,          0xFFFFFFFF, 2, 0, MkWr(1, 1), unpacked.v2);
    unpacked.v2 = v_bf16_mov_dual_group_b(unpacked.v2, 0xFFFFFFFF, 2, 1, MkWr(1, 1), unpacked.v2);
    unpacked.v2 = v_bf16_mov_dual_group_b(fg,          0xFFFFFFFF, 3, 2, MkWr(1, 1), unpacked.v2);

    const float64_pair_t first = v_convert_bf16_to_f32_all_b(unpacked.v1);
    const float64_pair_t second = v_convert_bf16_to_f32_all_b(unpacked.v2);
    float64_pair_t res;
    res.v1 = first.v1;
    res.v2 = second.v1;
    return res;
}

// Convert linear float64 [0..63] to linear bfloat128 lower half [0..63] (for partial store of 64 bf16).
static inline bfloat128 m5_f32_to_bf16_lo64(float64 x) {
    const bfloat128 sp = v_convert_f32_to_bf16_b(x, 0, SW_RHNE, (bfloat128)0);
    bfloat128 pk = v_bf16_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);
    pk = v_bf16_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_bf16_mov_dual_group_pack_b(pk, SW_PACK21, (bfloat128)0);
}

// Convert two linear float64 vectors [0..63], [64..127] to one linear bfloat128 [0..127].
static inline bfloat128 m5_f32_pair_to_bf16_linear(float64 lo, float64 hi) {
    bfloat128 p0 = m5_f32_to_bf16_lo64(lo);
    const bfloat128 p1 = m5_f32_to_bf16_lo64(hi);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

// 64-lane F32 reciprocal (LUT-free, ~1 ulp via 3 Newton iterations).
static inline float64 m5_recip64(float64 x) {
    float64 r = as_float64((int64)0x7ef311c3 - as_int64(x));
    r = r * (2.0f - x * r);
    r = r * (2.0f - x * r);
    r = r * (2.0f - x * r);
    return r;
}

// Pack 128 BF16 -> lower 128 FP8 E4M3 bytes.
static inline minifloat256 m5_pack_f8_lo128(bfloat128 a) {
    const minifloat256 sp = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p = v_f8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p = v_f8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, p);
    return v_f8_mov_dual_group_pack_b(p, SW_PACK21, (minifloat256)0);
}

// Pack 256 BF16 (a: 0..127, b: 128..255) -> 256 FP8 E4M3 bytes.
static inline minifloat256 m5_pack_f8_pair256(bfloat128 a, bfloat128 b) {
    const minifloat256 sp0 = v_convert_bf16_to_f8_b(a, 0, SW_CLIP_FP, (minifloat256)0);
    const minifloat256 sp1 = v_convert_bf16_to_f8_b(b, 0, SW_CLIP_FP, (minifloat256)0);
    minifloat256 p0 = v_f8_pack_b(sp0, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    minifloat256 p1 = v_f8_pack_b(sp1, SW_GROUP_0 | SW_STRIDE_2, (minifloat256)0);
    p0 = v_f8_pack_b(sp0, SW_GROUP_1 | SW_STRIDE_2, p0);
    p1 = v_f8_pack_b(sp1, SW_GROUP_1 | SW_STRIDE_2, p1);
    p0 = v_f8_mov_dual_group_pack_b(p0, SW_PACK21, (minifloat256)0);
    p1 = v_f8_mov_dual_group_pack_b(p1, SW_PACK21, (minifloat256)0);
    p0 = v_f8_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_f8_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}
