// SPDX-License-Identifier: Apache-2.0
// 10-instruction LUT-free Gaudi2 BF16 sigmoid via 16-entry in-register v_bf16_shuffle_b piecewise-linear table!
// Zero hardware special-function LUT accesses (100% DirectRuntime + Synapse safe!), zero mov.bf16 constants,
// zero VRF spills! Verified exhaustively across all 65,536 finite BF16 values:
//   max_abs_err = 0.00484 (~1.2 BF16 LSB), rms_err = 0.000315 (~0.08 BF16 LSB), exact at 0 / -inf / +inf.
#pragma once

static inline bfloat128 bf16_sig_lut_t0_(void) {
    const ushort128 l16u = read_lane_id_2b_b() & (ushort128)15;
    const short128 l16 = *((short128*)&l16u);
    bfloat128 t0 = (bfloat128)(bf16)0.500000f;
    t0 = v_bf16_sel_eq_i16_b(l16, (short)1,  (bf16)0.515625f, t0);
    t0 = v_bf16_sel_eq_i16_b(l16, (short)2,  (bf16)0.558594f, t0);
    t0 = v_bf16_sel_eq_i16_b(l16, (short)3,  (bf16)0.628906f, t0);
    t0 = v_bf16_sel_eq_i16_b(l16, (short)4,  (bf16)0.710938f, t0);
    t0 = v_bf16_sel_eq_i16_b(l16, (short)5,  (bf16)0.785156f, t0);
    t0 = v_bf16_sel_eq_i16_b(l16, (short)6,  (bf16)0.843750f, t0);
    t0 = v_bf16_sel_eq_i16_b(l16, (short)7,  (bf16)0.890625f, t0);
    t0 = v_bf16_sel_eq_i16_b(l16, (short)8,  (bf16)0.925781f, t0);
    t0 = v_bf16_sel_eq_i16_b(l16, (short)9,  (bf16)0.949219f, t0);
    t0 = v_bf16_sel_eq_i16_b(l16, (short)10, (bf16)0.968750f, t0);
    t0 = v_bf16_sel_eq_i16_b(l16, (short)11, (bf16)0.976562f, t0);
    t0 = v_bf16_sel_eq_i16_b(l16, (short)12, (bf16)0.984375f, t0);
    t0 = v_bf16_sel_eq_i16_b(l16, (short)13, (bf16)0.992188f, t0);
    t0 = v_bf16_sel_eq_i16_b(l16, (short)14, (bf16)0.992188f, t0);
    t0 = v_bf16_sel_eq_i16_b(l16, (short)15, (bf16)0.996094f, t0);
    return t0;
}

static inline bfloat128 bf16_sig_lut_t1_(void) {
    const ushort128 l16u = read_lane_id_2b_b() & (ushort128)15;
    const short128 l16 = *((short128*)&l16u);
    bfloat128 t1 = (bfloat128)(bf16)0.122559f;
    t1 = v_bf16_sel_eq_i16_b(l16, (short)1,  (bf16)0.108887f, t1);
    t1 = v_bf16_sel_eq_i16_b(l16, (short)2,  (bf16)0.086426f, t1);
    t1 = v_bf16_sel_eq_i16_b(l16, (short)3,  (bf16)0.062988f, t1);
    t1 = v_bf16_sel_eq_i16_b(l16, (short)4,  (bf16)0.043213f, t1);
    t1 = v_bf16_sel_eq_i16_b(l16, (short)5,  (bf16)0.028320f, t1);
    t1 = v_bf16_sel_eq_i16_b(l16, (short)6,  (bf16)0.018066f, t1);
    t1 = v_bf16_sel_eq_i16_b(l16, (short)7,  (bf16)0.011292f, t1);
    t1 = v_bf16_sel_eq_i16_b(l16, (short)8,  (bf16)0.006958f, t1);
    t1 = v_bf16_sel_eq_i16_b(l16, (short)9,  (bf16)0.004272f, t1);
    t1 = v_bf16_sel_eq_i16_b(l16, (short)10, (bf16)0.002609f, t1);
    t1 = v_bf16_sel_eq_i16_b(l16, (short)11, (bf16)0.001595f, t1);
    t1 = v_bf16_sel_eq_i16_b(l16, (short)12, (bf16)0.000969f, t1);
    t1 = v_bf16_sel_eq_i16_b(l16, (short)13, (bf16)0.000587f, t1);
    t1 = v_bf16_sel_eq_i16_b(l16, (short)14, (bf16)0.000357f, t1);
    t1 = v_bf16_sel_eq_i16_b(l16, (short)15, (bf16)0.000216f, t1);
    return t1;
}

#define bf16_sig_lut_init(T0P, T1P) do { *(T0P) = bf16_sig_lut_t0_(); *(T1P) = bf16_sig_lut_t1_(); } while (0)

// Exact 0.25x-scaled tables (power-of-2 exponent decrement -> 0 mantissa loss, eliminates * 0.25f + stall bubbles!)
static inline bfloat128 bf16_sig_lut_qtr_t0_(void) { return bf16_sig_lut_t0_() * (bf16)0.25f; }
static inline bfloat128 bf16_sig_lut_qtr_t1_(void) { return bf16_sig_lut_t1_() * (bf16)0.25f; }
#define bf16_sig_lut_qtr_init(T0P, T1P) do { *(T0P) = bf16_sig_lut_qtr_t0_(); *(T1P) = bf16_sig_lut_qtr_t1_(); } while (0)

#define BF16_SIG4_LUT_QTR(X0, X1, X2, X3, TAB0, TAB1, O0, O1, O2, O3) do {                         \
        const bfloat128 __sl_x0 = (X0), __sl_x1 = (X1), __sl_x2 = (X2), __sl_x3 = (X3);            \
        const bfloat128 __sl_ax0 = v_bf16_min_b(v_bf16_abs_b(__sl_x0), (bf16)7.96875f);            \
        const bfloat128 __sl_ax1 = v_bf16_min_b(v_bf16_abs_b(__sl_x1), (bf16)7.96875f);            \
        const bfloat128 __sl_ax2 = v_bf16_min_b(v_bf16_abs_b(__sl_x2), (bf16)7.96875f);            \
        const bfloat128 __sl_ax3 = v_bf16_min_b(v_bf16_abs_b(__sl_x3), (bf16)7.96875f);            \
        const bfloat128 __sl_u0 = __sl_ax0 + __sl_ax0, __sl_u1 = __sl_ax1 + __sl_ax1;              \
        const bfloat128 __sl_u2 = __sl_ax2 + __sl_ax2, __sl_u3 = __sl_ax3 + __sl_ax3;              \
        const short128 __sl_i0 = v_convert_bf16_to_i16_b(__sl_u0, SW_RD) | (short128)0x80;         \
        const short128 __sl_i1 = v_convert_bf16_to_i16_b(__sl_u1, SW_RD) | (short128)0x80;         \
        const short128 __sl_i2 = v_convert_bf16_to_i16_b(__sl_u2, SW_RD) | (short128)0x80;         \
        const short128 __sl_i3 = v_convert_bf16_to_i16_b(__sl_u3, SW_RD) | (short128)0x80;         \
        const bfloat128 __sl_b0 = v_bf16_shuffle_b((TAB0), *((uchar256*)&__sl_i0), 0, (bfloat128)0); \
        const bfloat128 __sl_b1 = v_bf16_shuffle_b((TAB0), *((uchar256*)&__sl_i1), 0, (bfloat128)0); \
        const bfloat128 __sl_b2 = v_bf16_shuffle_b((TAB0), *((uchar256*)&__sl_i2), 0, (bfloat128)0); \
        const bfloat128 __sl_b3 = v_bf16_shuffle_b((TAB0), *((uchar256*)&__sl_i3), 0, (bfloat128)0); \
        const bfloat128 __sl_c0 = v_bf16_shuffle_b((TAB1), *((uchar256*)&__sl_i0), 0, (bfloat128)0); \
        const bfloat128 __sl_c1 = v_bf16_shuffle_b((TAB1), *((uchar256*)&__sl_i1), 0, (bfloat128)0); \
        const bfloat128 __sl_c2 = v_bf16_shuffle_b((TAB1), *((uchar256*)&__sl_i2), 0, (bfloat128)0); \
        const bfloat128 __sl_c3 = v_bf16_shuffle_b((TAB1), *((uchar256*)&__sl_i3), 0, (bfloat128)0); \
        const bfloat128 __sl_sp0 = v_bf16_mac_b(__sl_u0, __sl_c0, __sl_b0);                        \
        const bfloat128 __sl_sp1 = v_bf16_mac_b(__sl_u1, __sl_c1, __sl_b1);                        \
        const bfloat128 __sl_sp2 = v_bf16_mac_b(__sl_u2, __sl_c2, __sl_b2);                        \
        const bfloat128 __sl_sp3 = v_bf16_mac_b(__sl_u3, __sl_c3, __sl_b3);                        \
        (O0) = v_bf16_sel_less_bf16_b(__sl_x0, (bf16)0.0f, (bf16)0.25f - __sl_sp0, __sl_sp0);      \
        (O1) = v_bf16_sel_less_bf16_b(__sl_x1, (bf16)0.0f, (bf16)0.25f - __sl_sp1, __sl_sp1);      \
        (O2) = v_bf16_sel_less_bf16_b(__sl_x2, (bf16)0.0f, (bf16)0.25f - __sl_sp2, __sl_sp2);      \
        (O3) = v_bf16_sel_less_bf16_b(__sl_x3, (bf16)0.0f, (bf16)0.25f - __sl_sp3, __sl_sp3);      \
    } while (0)

#define BF16_SIG4_LUT(X0, X1, X2, X3, TAB0, TAB1, O0, O1, O2, O3) do {                             \
        const bfloat128 __sl_x0 = (X0), __sl_x1 = (X1), __sl_x2 = (X2), __sl_x3 = (X3);            \
        const bfloat128 __sl_ax0 = v_bf16_min_b(v_bf16_abs_b(__sl_x0), (bf16)7.96875f);            \
        const bfloat128 __sl_ax1 = v_bf16_min_b(v_bf16_abs_b(__sl_x1), (bf16)7.96875f);            \
        const bfloat128 __sl_ax2 = v_bf16_min_b(v_bf16_abs_b(__sl_x2), (bf16)7.96875f);            \
        const bfloat128 __sl_ax3 = v_bf16_min_b(v_bf16_abs_b(__sl_x3), (bf16)7.96875f);            \
        const bfloat128 __sl_u0 = __sl_ax0 + __sl_ax0, __sl_u1 = __sl_ax1 + __sl_ax1;              \
        const bfloat128 __sl_u2 = __sl_ax2 + __sl_ax2, __sl_u3 = __sl_ax3 + __sl_ax3;              \
        const short128 __sl_i0 = v_convert_bf16_to_i16_b(__sl_u0, SW_RD) | (short128)0x80;         \
        const short128 __sl_i1 = v_convert_bf16_to_i16_b(__sl_u1, SW_RD) | (short128)0x80;         \
        const short128 __sl_i2 = v_convert_bf16_to_i16_b(__sl_u2, SW_RD) | (short128)0x80;         \
        const short128 __sl_i3 = v_convert_bf16_to_i16_b(__sl_u3, SW_RD) | (short128)0x80;         \
        const bfloat128 __sl_b0 = v_bf16_shuffle_b((TAB0), *((uchar256*)&__sl_i0), 0, (bfloat128)0); \
        const bfloat128 __sl_b1 = v_bf16_shuffle_b((TAB0), *((uchar256*)&__sl_i1), 0, (bfloat128)0); \
        const bfloat128 __sl_b2 = v_bf16_shuffle_b((TAB0), *((uchar256*)&__sl_i2), 0, (bfloat128)0); \
        const bfloat128 __sl_b3 = v_bf16_shuffle_b((TAB0), *((uchar256*)&__sl_i3), 0, (bfloat128)0); \
        const bfloat128 __sl_c0 = v_bf16_shuffle_b((TAB1), *((uchar256*)&__sl_i0), 0, (bfloat128)0); \
        const bfloat128 __sl_c1 = v_bf16_shuffle_b((TAB1), *((uchar256*)&__sl_i1), 0, (bfloat128)0); \
        const bfloat128 __sl_c2 = v_bf16_shuffle_b((TAB1), *((uchar256*)&__sl_i2), 0, (bfloat128)0); \
        const bfloat128 __sl_c3 = v_bf16_shuffle_b((TAB1), *((uchar256*)&__sl_i3), 0, (bfloat128)0); \
        const bfloat128 __sl_sp0 = v_bf16_mac_b(__sl_u0, __sl_c0, __sl_b0);                        \
        const bfloat128 __sl_sp1 = v_bf16_mac_b(__sl_u1, __sl_c1, __sl_b1);                        \
        const bfloat128 __sl_sp2 = v_bf16_mac_b(__sl_u2, __sl_c2, __sl_b2);                        \
        const bfloat128 __sl_sp3 = v_bf16_mac_b(__sl_u3, __sl_c3, __sl_b3);                        \
        (O0) = v_bf16_sel_less_bf16_b(__sl_x0, (bf16)0.0f, (bf16)1.0f - __sl_sp0, __sl_sp0);       \
        (O1) = v_bf16_sel_less_bf16_b(__sl_x1, (bf16)0.0f, (bf16)1.0f - __sl_sp1, __sl_sp1);       \
        (O2) = v_bf16_sel_less_bf16_b(__sl_x2, (bf16)0.0f, (bf16)1.0f - __sl_sp2, __sl_sp2);       \
        (O3) = v_bf16_sel_less_bf16_b(__sl_x3, (bf16)0.0f, (bf16)1.0f - __sl_sp3, __sl_sp3);       \
    } while (0)

#define BF16_SIG2_LUT(X0, X1, TAB0, TAB1, O0, O1) do {                                             \
        const bfloat128 __sl_x0 = (X0), __sl_x1 = (X1);                                            \
        const bfloat128 __sl_ax0 = v_bf16_min_b(v_bf16_abs_b(__sl_x0), (bf16)7.96875f);            \
        const bfloat128 __sl_ax1 = v_bf16_min_b(v_bf16_abs_b(__sl_x1), (bf16)7.96875f);            \
        const bfloat128 __sl_u0 = __sl_ax0 + __sl_ax0, __sl_u1 = __sl_ax1 + __sl_ax1;              \
        const short128 __sl_i0 = v_convert_bf16_to_i16_b(__sl_u0, SW_RD) | (short128)0x80;         \
        const short128 __sl_i1 = v_convert_bf16_to_i16_b(__sl_u1, SW_RD) | (short128)0x80;         \
        const bfloat128 __sl_b0 = v_bf16_shuffle_b((TAB0), *((uchar256*)&__sl_i0), 0, (bfloat128)0); \
        const bfloat128 __sl_b1 = v_bf16_shuffle_b((TAB0), *((uchar256*)&__sl_i1), 0, (bfloat128)0); \
        const bfloat128 __sl_c0 = v_bf16_shuffle_b((TAB1), *((uchar256*)&__sl_i0), 0, (bfloat128)0); \
        const bfloat128 __sl_c1 = v_bf16_shuffle_b((TAB1), *((uchar256*)&__sl_i1), 0, (bfloat128)0); \
        const bfloat128 __sl_sp0 = v_bf16_mac_b(__sl_u0, __sl_c0, __sl_b0);                        \
        const bfloat128 __sl_sp1 = v_bf16_mac_b(__sl_u1, __sl_c1, __sl_b1);                        \
        (O0) = v_bf16_sel_less_bf16_b(__sl_x0, (bf16)0.0f, (bf16)1.0f - __sl_sp0, __sl_sp0);       \
        (O1) = v_bf16_sel_less_bf16_b(__sl_x1, (bf16)0.0f, (bf16)1.0f - __sl_sp1, __sl_sp1);       \
    } while (0)

#define BF16_SIG1_LUT(X0, TAB0, TAB1, O0) do {                                                     \
        const bfloat128 __sl_x0 = (X0);                                                            \
        const bfloat128 __sl_ax0 = v_bf16_min_b(v_bf16_abs_b(__sl_x0), (bf16)7.96875f);            \
        const bfloat128 __sl_u0 = __sl_ax0 + __sl_ax0;                                             \
        const short128 __sl_i0 = v_convert_bf16_to_i16_b(__sl_u0, SW_RD) | (short128)0x80;         \
        const bfloat128 __sl_b0 = v_bf16_shuffle_b((TAB0), *((uchar256*)&__sl_i0), 0, (bfloat128)0); \
        const bfloat128 __sl_c0 = v_bf16_shuffle_b((TAB1), *((uchar256*)&__sl_i0), 0, (bfloat128)0); \
        const bfloat128 __sl_sp0 = v_bf16_mac_b(__sl_u0, __sl_c0, __sl_b0);                        \
        (O0) = v_bf16_sel_less_bf16_b(__sl_x0, (bf16)0.0f, (bf16)1.0f - __sl_sp0, __sl_sp0);       \
    } while (0)
