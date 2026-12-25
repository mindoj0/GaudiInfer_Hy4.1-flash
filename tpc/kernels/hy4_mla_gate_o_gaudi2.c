// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash ULTRA-FAST All-BF16 MLA Output Gate + Transpose + 1-Cycle HW FP8 Quant for o_proj!
//   1. Dedicated branch-free (gate_fp8==2 && want_f8) fast path with software-pipelined v_out prefetch!
//   2. In-place coordinate updates + interleaved RMAX2/RECIP2 -> ZERO spills & hides 512 KiB v_out stride!
//   3. 128-wide BF16_SIG4_LUT + 1-cycle HW v_convert_bf16_to_f8_all_b(SW_LINEAR | SW_RHNE | SW_CLIP_FP)!
// Computes: out[h*256 + d, t] = v_out[d, t, h] * sigmoid(gate[h*256 + d, t])
// Index space: [T].
#include "hy4_math_gaudi2.h"
#include "bf16_sig_lut_gaudi2.h"

__local__ bfloat128 hy4_go_buf0[128];  // 32 KiB VLM (token A)
__local__ bfloat128 hy4_go_buf1[128];  // 32 KiB VLM (token B)

#define HY4_GO_RMAX2(A, B) do { \
    (A) = v_f32_max_b((A), v_f32_mov_dual_group_all_b((A), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (B) = v_f32_max_b((B), v_f32_mov_dual_group_all_b((B), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (A) = v_f32_max_b((A), v_f32_mov_dual_group_all_b((A), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (B) = v_f32_max_b((B), v_f32_mov_dual_group_all_b((B), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (A) = v_f32_max_b((A), v_f32_mov_group_b((A), 0xffffffff, 63, 0)); \
    (B) = v_f32_max_b((B), v_f32_mov_group_b((B), 0xffffffff, 63, 0)); \
    (A) = v_f32_max_b((A), v_f32_shuffle_b((A), c4, 0, (A))); \
    (B) = v_f32_max_b((B), v_f32_shuffle_b((B), c4, 0, (B))); \
    (A) = v_f32_max_b((A), v_f32_shuffle_b((A), c2, 0, (A))); \
    (B) = v_f32_max_b((B), v_f32_shuffle_b((B), c2, 0, (B))); \
    (A) = v_f32_max_b((A), v_f32_shuffle_b((A), c1, 0, (A))); \
    (B) = v_f32_max_b((B), v_f32_shuffle_b((B), c1, 0, (B))); \
} while (0)

void main(tensor v_out, tensor gate_raw, tensor g_xsc, tensor g_wsc,
          tensor out_bf16, tensor out_f8, tensor out_xsc, int gate_fp8, int want_f8)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;
    const int H = get_dim_size(v_out, 2);

    bfloat128 tab0, tab1;
    bf16_sig_lut_init(&tab0, &tab1);

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);

    int t = start[0];

    // ULTRA-FAST BRANCH-FREE PAIRED PATH: gate_fp8==2 (BF16 scale) && want_f8==1 (ALL layers L1..L41!)
    if (gate_fp8 == 2 && want_f8) {
        #pragma loop_unroll(1)
        for (; t + 1 < end[0]; t += 2) {
            const int t0 = t, t1 = t + 1;
            const bfloat128 gxs0 = (bfloat128)(bf16)s_f32_ld_g((__global__ float*)gen_addr((int5){0, t0, 0, 0, 0}, g_xsc));
            const bfloat128 gxs1 = (bfloat128)(bf16)s_f32_ld_g((__global__ float*)gen_addr((int5){0, t1, 0, 0, 0}, g_xsc));
            bfloat128 mx0 = (bfloat128)(bf16)0.0f;
            bfloat128 mx1 = (bfloat128)(bf16)0.0f;

            int5 v00 = {0, t0, 0, 0, 0}, v01 = {128, t0, 0, 0, 0};
            int5 v10 = {0, t1, 0, 0, 0}, v11 = {128, t1, 0, 0, 0};
            int5 g0  = {0, t0, 0, 0, 0}, g1  = {0,   t1, 0, 0, 0};
            int5 wc  = {0, 0,  0, 0, 0};

            // Prologue: preload head 0 v_out + gate_raw + g_wsc!
            bfloat128 vv00 = v_bf16_ld_tnsr_b(v00, v_out, SW_L0CS);
            bfloat128 vv01 = v_bf16_ld_tnsr_b(v01, v_out, SW_L0CS);
            bfloat128 vv10 = v_bf16_ld_tnsr_b(v10, v_out, SW_L0CS);
            bfloat128 vv11 = v_bf16_ld_tnsr_b(v11, v_out, SW_L0CS);

            #pragma loop_unroll(1)
            for (int h = 0; h < H; ++h) {
                const bfloat128 gv00 = v_bf16_ld_tnsr_b(g0, gate_raw, SW_L0CS); g0[0] += 128;
                const bfloat128 gv01 = v_bf16_ld_tnsr_b(g0, gate_raw, SW_L0CS); g0[0] += 128;
                const bfloat128 gv10 = v_bf16_ld_tnsr_b(g1, gate_raw, SW_L0CS); g1[0] += 128;
                const bfloat128 gv11 = v_bf16_ld_tnsr_b(g1, gate_raw, SW_L0CS); g1[0] += 128;
                const bfloat128 ws0  = v_bf16_ld_tnsr_b(wc, g_wsc, 0); wc[0] += 128;
                const bfloat128 ws1  = v_bf16_ld_tnsr_b(wc, g_wsc, 0); wc[0] += 128;

                const bfloat128 sc00 = gxs0 * ws0, sc01 = gxs0 * ws1;
                const bfloat128 sc10 = gxs1 * ws0, sc11 = gxs1 * ws1;
                bfloat128 sg00, sg01, sg10, sg11;
                BF16_SIG4_LUT(gv00 * sc00, gv01 * sc01, gv10 * sc10, gv11 * sc11, tab0, tab1, sg00, sg01, sg10, sg11);

                const bfloat128 ob00 = vv00 * sg00, ob01 = vv01 * sg01;
                const bfloat128 ob10 = vv10 * sg10, ob11 = vv11 * sg11;

                // Issue NEXT head's strided v_out loads BEFORE VLM stores & max!
                if (h + 1 < H) {
                    v00[2] = h + 1; v01[2] = h + 1; v10[2] = h + 1; v11[2] = h + 1;
                    vv00 = v_bf16_ld_tnsr_b(v00, v_out, SW_L0CS);
                    vv01 = v_bf16_ld_tnsr_b(v01, v_out, SW_L0CS);
                    vv10 = v_bf16_ld_tnsr_b(v10, v_out, SW_L0CS);
                    vv11 = v_bf16_ld_tnsr_b(v11, v_out, SW_L0CS);
                }

                hy4_go_buf0[h * 2 + 0] = ob00; hy4_go_buf0[h * 2 + 1] = ob01;
                hy4_go_buf1[h * 2 + 0] = ob10; hy4_go_buf1[h * 2 + 1] = ob11;
                mx0 = v_bf16_max_b(mx0, v_bf16_max_b(v_bf16_abs_b(ob00), v_bf16_abs_b(ob01)));
                mx1 = v_bf16_max_b(mx1, v_bf16_max_b(v_bf16_abs_b(ob10), v_bf16_abs_b(ob11)));
            }

            const float64_pair_t mxf0 = v_convert_bf16_to_f32_all_b(mx0);
            const float64_pair_t mxf1 = v_convert_bf16_to_f32_all_b(mx1);
            float64 m0 = v_f32_max_b(mxf0.v1, mxf0.v2);
            float64 m1 = v_f32_max_b(mxf1.v1, mxf1.v2);
            HY4_GO_RMAX2(m0, m1);
            const float64 sc0 = (m0 + 1.0e-8f) * (1.0f / 240.0f);
            const float64 sc1 = (m1 + 1.0e-8f) * (1.0f / 240.0f);
            float64 iv0 = as_float64((int64)0x7ef311c3 - as_int64(sc0));
            float64 iv1 = as_float64((int64)0x7ef311c3 - as_int64(sc1));
            iv0 = iv0 * (2.0f - sc0 * iv0); iv1 = iv1 * (2.0f - sc1 * iv1);
            iv0 = iv0 * (2.0f - sc0 * iv0); iv1 = iv1 * (2.0f - sc1 * iv1);
            const bfloat128 ib0 = v_convert_f32_to_bf16_all_b((float64_pair_t){iv0, iv0});
            const bfloat128 ib1 = v_convert_f32_to_bf16_all_b((float64_pair_t){iv1, iv1});
            v_f32_st_tnsr((int5){0, t0, 0, 0, 0}, out_xsc, sc0);
            v_f32_st_tnsr((int5){0, t1, 0, 0, 0}, out_xsc, sc1);

            int5 o0 = {0, t0, 0, 0, 0}, o1 = {0, t1, 0, 0, 0};
            #pragma loop_unroll(1)
            for (int h = 0; h < H; h += 2) {
                v_f8_st_tnsr(o0, out_f8, v_convert_bf16_to_f8_all_b((bfloat128_pair_t){hy4_go_buf0[h * 2 + 0] * ib0, hy4_go_buf0[h * 2 + 1] * ib0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP)); o0[0] += 256;
                v_f8_st_tnsr(o0, out_f8, v_convert_bf16_to_f8_all_b((bfloat128_pair_t){hy4_go_buf0[h * 2 + 2] * ib0, hy4_go_buf0[h * 2 + 3] * ib0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP)); o0[0] += 256;
                v_f8_st_tnsr(o1, out_f8, v_convert_bf16_to_f8_all_b((bfloat128_pair_t){hy4_go_buf1[h * 2 + 0] * ib1, hy4_go_buf1[h * 2 + 1] * ib1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP)); o1[0] += 256;
                v_f8_st_tnsr(o1, out_f8, v_convert_bf16_to_f8_all_b((bfloat128_pair_t){hy4_go_buf1[h * 2 + 2] * ib1, hy4_go_buf1[h * 2 + 3] * ib1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP)); o1[0] += 256;
            }
        }
    } else if (gate_fp8 == 0 && !want_f8) {
        // Fast BF16 paired path (L0 & DFly2.1!)
        #pragma loop_unroll(1)
        for (; t + 1 < end[0]; t += 2) {
            const int t0 = t, t1 = t + 1;
            int5 v00 = {0, t0, 0, 0, 0}, v01 = {128, t0, 0, 0, 0};
            int5 v10 = {0, t1, 0, 0, 0}, v11 = {128, t1, 0, 0, 0};
            int5 g0  = {0, t0, 0, 0, 0}, g1  = {0,   t1, 0, 0, 0};
            int5 o0  = {0, t0, 0, 0, 0}, o1  = {0,   t1, 0, 0, 0};
            #pragma loop_unroll(1)
            for (int h = 0; h < H; ++h) {
                v00[2] = h; v01[2] = h; v10[2] = h; v11[2] = h;
                const bfloat128 vv00 = v_bf16_ld_tnsr_b(v00, v_out, SW_L0CS);
                const bfloat128 vv01 = v_bf16_ld_tnsr_b(v01, v_out, SW_L0CS);
                const bfloat128 vv10 = v_bf16_ld_tnsr_b(v10, v_out, SW_L0CS);
                const bfloat128 vv11 = v_bf16_ld_tnsr_b(v11, v_out, SW_L0CS);
                const bfloat128 gv00 = v_bf16_ld_tnsr_b(g0, gate_raw, SW_L0CS); g0[0] += 128;
                const bfloat128 gv01 = v_bf16_ld_tnsr_b(g0, gate_raw, SW_L0CS); g0[0] += 128;
                const bfloat128 gv10 = v_bf16_ld_tnsr_b(g1, gate_raw, SW_L0CS); g1[0] += 128;
                const bfloat128 gv11 = v_bf16_ld_tnsr_b(g1, gate_raw, SW_L0CS); g1[0] += 128;
                bfloat128 sg00, sg01, sg10, sg11;
                BF16_SIG4_LUT(gv00, gv01, gv10, gv11, tab0, tab1, sg00, sg01, sg10, sg11);
                v_bf16_st_tnsr(o0, out_bf16, vv00 * sg00); o0[0] += 128;
                v_bf16_st_tnsr(o0, out_bf16, vv01 * sg01); o0[0] += 128;
                v_bf16_st_tnsr(o1, out_bf16, vv10 * sg10); o1[0] += 128;
                v_bf16_st_tnsr(o1, out_bf16, vv11 * sg11); o1[0] += 128;
            }
        }
    }

    // Odd trailing token / general fallback (decode T=1, DFly T=7, odd TPC partition, gate_fp8==1)
    for (; t < end[0]; ++t) {
        bfloat128 gxs = (bfloat128)(bf16)1.0f;
        if (gate_fp8) {
            gxs = (bfloat128)(bf16)s_f32_ld_g((__global__ float*)gen_addr((int5){0, t, 0, 0, 0}, g_xsc));
        }
        bfloat128 mx = (bfloat128)(bf16)0.0f;
        #pragma loop_unroll(1)
        for (int h = 0; h < H; ++h) {
            const int base = h << 8;
            int5 vc0 = {0,   t, h, 0, 0}, vc1 = {128, t, h, 0, 0};
            int5 gc0 = {base,       t, 0, 0, 0}, gc1 = {base + 128, t, 0, 0, 0};
            const bfloat128 vv0 = v_bf16_ld_tnsr_b(vc0, v_out, SW_L0CS);
            const bfloat128 vv1 = v_bf16_ld_tnsr_b(vc1, v_out, SW_L0CS);
            bfloat128 gv0 = v_bf16_ld_tnsr_b(gc0, gate_raw, SW_L0CS);
            bfloat128 gv1 = v_bf16_ld_tnsr_b(gc1, gate_raw, SW_L0CS);
            if (gate_fp8 == 2) {
                gv0 = gv0 * (gxs * v_bf16_ld_tnsr_b((int5){base,       0, 0, 0, 0}, g_wsc, 0));
                gv1 = gv1 * (gxs * v_bf16_ld_tnsr_b((int5){base + 128, 0, 0, 0, 0}, g_wsc, 0));
            } else if (gate_fp8 == 1) {
                gv0 = gv0 * (gxs * m5_f32_pair_to_bf16_linear(
                    v_f32_ld_tnsr_b((int5){base,      0, 0, 0, 0}, g_wsc, 0),
                    v_f32_ld_tnsr_b((int5){base + 64, 0, 0, 0, 0}, g_wsc, 0)));
                gv1 = gv1 * (gxs * m5_f32_pair_to_bf16_linear(
                    v_f32_ld_tnsr_b((int5){base + 128, 0, 0, 0, 0}, g_wsc, 0),
                    v_f32_ld_tnsr_b((int5){base + 192, 0, 0, 0, 0}, g_wsc, 0)));
            }
            bfloat128 sg0, sg1;
            BF16_SIG2_LUT(gv0, gv1, tab0, tab1, sg0, sg1);
            const bfloat128 ob0 = vv0 * sg0, ob1 = vv1 * sg1;
            if (!want_f8) {
                v_bf16_st_tnsr(gc0, out_bf16, ob0);
                v_bf16_st_tnsr(gc1, out_bf16, ob1);
            } else {
                hy4_go_buf0[h * 2 + 0] = ob0;
                hy4_go_buf0[h * 2 + 1] = ob1;
                mx = v_bf16_max_b(mx, v_bf16_max_b(v_bf16_abs_b(ob0), v_bf16_abs_b(ob1)));
            }
        }
        if (want_f8) {
            const float64_pair_t mxf = v_convert_bf16_to_f32_all_b(mx);
            const float64 sc_v = (hy4_r_max64(v_f32_max_b(mxf.v1, mxf.v2), c4, c2, c1) + 1.0e-8f) * (1.0f / 240.0f);
            const float64 inv_v = m5_recip64(sc_v);
            const bfloat128 inv_b = v_convert_f32_to_bf16_all_b((float64_pair_t){inv_v, inv_v});
            v_f32_st_tnsr((int5){0, t, 0, 0, 0}, out_xsc, sc_v);
            #pragma loop_unroll(1)
            for (int h = 0; h < H; ++h) {
                v_f8_st_tnsr((int5){h << 8, t, 0, 0, 0}, out_f8,
                             v_convert_bf16_to_f8_all_b((bfloat128_pair_t){hy4_go_buf0[h * 2 + 0] * inv_b, hy4_go_buf0[h * 2 + 1] * inv_b}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
            }
        }
    }
}
