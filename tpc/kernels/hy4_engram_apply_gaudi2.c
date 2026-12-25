// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash ULTRA-FAST Engram Gated 4-Stream Residual Update (1-cycle v_bf16_mac_acc32_b + hoisted pre_gamma + precomputed masks!).
// Exact match to HYV4FlashEngramLayer (RMSNorm eps = finfo(f32).eps = 1.1920929e-7f):
//   proj[0..3] = key_projs[0..3](emb) + bias[0..3], proj[4] = value_proj(emb) + bias[4]
//   key[s]   = RMSNorm(proj[s], norm_k[s])
//   query[s] = RMSNorm(x[s], norm_q[s])
//   dot[s]   = sum(key[s] * query[s]) / sqrt(3072)
//   g[s]     = sigmoid(sign(dot[s]) * sqrt(max(|dot[s]|, 1e-6)))
//   main_sig = pre_gamma * RMSNorm_noaffine(proj[4])
//   if (ple_mask[t] != 0): x[s] += (g[s] + hc_scales[s]) * main_sig
// Index space: [T].
#include "hy4_math_gaudi2.h"

__local__ bfloat128 hy4_eng_sig[24];
__local__ bfloat128 hy4_eng_k[24];
__local__ bfloat128 hy4_eng_x[24];
__local__ bfloat128 hy4_eng_pg[24];   // hoisted pre_gamma (6 KiB)
__local__ bfloat128 hy4_eng_b4[24];   // hoisted bias[4]   (6 KiB)

void main(tensor x, tensor proj, tensor bias, tensor norm_k, tensor norm_q,
          tensor pre_gamma, tensor hc_scales, tensor ple_mask)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;
    const float eps_f32 = 1.1920929e-7f;
    const float inv_sqrt_h = 0.018042195912175808f;

    int5 gc = {0, 0, 0, 0, 0}, b4c = {12288, 0, 0, 0, 0};
    for (int v = 0; v < 24; ++v) {
        hy4_eng_pg[v] = v_bf16_ld_tnsr_b(gc, pre_gamma, 0); gc[0] += 128;
        hy4_eng_b4[v] = v_bf16_ld_tnsr_b(b4c, bias, 0);     b4c[0] += 128;
    }

    const uint64 l8  = read_lane_id_4b_b() & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);
    const float128 z128 = {0};

    #pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        if (s_i32_ld_g((__global__ int*)gen_addr((int5){t, 0, 0, 0, 0}, ple_mask)) == 0) continue;

        // Step 1: main_sig = pre_gamma * RMSNorm_noaffine(proj[4] + bias[4]) (2-way pipelined!)
        float128 vsq0 = z128, vsq1 = z128;
        int5 pc4 = {12288, t, 0, 0, 0};
        #pragma loop_unroll(1)
        for (int v = 0; v < 24; v += 2) {
            const bfloat128 vb0 = v_bf16_ld_tnsr_b(pc4, proj, SW_L0CS) + hy4_eng_b4[v + 0]; pc4[0] += 128;
            const bfloat128 vb1 = v_bf16_ld_tnsr_b(pc4, proj, SW_L0CS) + hy4_eng_b4[v + 1]; pc4[0] += 128;
            hy4_eng_sig[v + 0] = vb0; hy4_eng_sig[v + 1] = vb1;
            vsq0 = v_bf16_mac_acc32_b(vb0, vb0, vsq0, 0);
            vsq1 = v_bf16_mac_acc32_b(vb1, vb1, vsq1, 0);
        }
        const float64 v_inv = m5_rsqrt64(hy4_r_sum64((vsq0.v1 + vsq0.v2) + (vsq1.v1 + vsq1.v2), c4, c2, c1) * (1.0f / 3072.0f) + eps_f32);
        #pragma loop_unroll(1)
        for (int v = 0; v < 24; v += 2) {
            const float64_pair_t vf0 = v_convert_bf16_to_f32_all_b(hy4_eng_sig[v + 0]);
            const float64_pair_t vf1 = v_convert_bf16_to_f32_all_b(hy4_eng_sig[v + 1]);
            hy4_eng_sig[v + 0] = v_convert_f32_to_bf16_all_b((float64_pair_t){vf0.v1 * v_inv, vf0.v2 * v_inv}) * hy4_eng_pg[v + 0];
            hy4_eng_sig[v + 1] = v_convert_f32_to_bf16_all_b((float64_pair_t){vf1.v1 * v_inv, vf1.v2 * v_inv}) * hy4_eng_pg[v + 1];
        }

        // Step 2: per hyper-connection stream s = 0..3 (2-way pipelined v_bf16_mac_acc32_b!)
        #pragma loop_unroll(1)
        for (int s = 0; s < 4; ++s) {
            const int soff = s * 3072;
            float128 ksq0 = z128, ksq1 = z128, qsq0 = z128, qsq1 = z128;
            int5 pc = {soff, t, 0, 0, 0};
            int5 bc = {soff, 0, 0, 0, 0};
            #pragma loop_unroll(1)
            for (int v = 0; v < 24; v += 2) {
                const bfloat128 kb0 = v_bf16_ld_tnsr_b(pc, proj, SW_L0CS) + v_bf16_ld_tnsr_b(bc, bias, 0);
                const bfloat128 qb0 = v_bf16_ld_tnsr_b(pc, x, SW_L0CS);
                pc[0] += 128; bc[0] += 128;
                const bfloat128 kb1 = v_bf16_ld_tnsr_b(pc, proj, SW_L0CS) + v_bf16_ld_tnsr_b(bc, bias, 0);
                const bfloat128 qb1 = v_bf16_ld_tnsr_b(pc, x, SW_L0CS);
                pc[0] += 128; bc[0] += 128;
                hy4_eng_k[v + 0] = kb0; hy4_eng_k[v + 1] = kb1;
                hy4_eng_x[v + 0] = qb0; hy4_eng_x[v + 1] = qb1;
                ksq0 = v_bf16_mac_acc32_b(kb0, kb0, ksq0, 0); ksq1 = v_bf16_mac_acc32_b(kb1, kb1, ksq1, 0);
                qsq0 = v_bf16_mac_acc32_b(qb0, qb0, qsq0, 0); qsq1 = v_bf16_mac_acc32_b(qb1, qb1, qsq1, 0);
            }
            const float64 k_inv = m5_rsqrt64(hy4_r_sum64((ksq0.v1 + ksq0.v2) + (ksq1.v1 + ksq1.v2), c4, c2, c1) * (1.0f / 3072.0f) + eps_f32);
            const float64 q_inv = m5_rsqrt64(hy4_r_sum64((qsq0.v1 + qsq0.v2) + (qsq1.v1 + qsq1.v2), c4, c2, c1) * (1.0f / 3072.0f) + eps_f32);

            float128 d0 = z128, d1 = z128;
            int5 wc = {soff, 0, 0, 0, 0};
            #pragma loop_unroll(1)
            for (int v = 0; v < 24; v += 2) {
                const float64_pair_t kf0 = v_convert_bf16_to_f32_all_b(hy4_eng_k[v + 0]);
                const float64_pair_t qf0 = v_convert_bf16_to_f32_all_b(hy4_eng_x[v + 0]);
                const bfloat128 kn0 = v_convert_f32_to_bf16_all_b((float64_pair_t){kf0.v1 * k_inv, kf0.v2 * k_inv}) * v_bf16_ld_tnsr_b(wc, norm_k, 0);
                const bfloat128 qn0 = v_convert_f32_to_bf16_all_b((float64_pair_t){qf0.v1 * q_inv, qf0.v2 * q_inv}) * v_bf16_ld_tnsr_b(wc, norm_q, 0);
                wc[0] += 128;
                const float64_pair_t kf1 = v_convert_bf16_to_f32_all_b(hy4_eng_k[v + 1]);
                const float64_pair_t qf1 = v_convert_bf16_to_f32_all_b(hy4_eng_x[v + 1]);
                const bfloat128 kn1 = v_convert_f32_to_bf16_all_b((float64_pair_t){kf1.v1 * k_inv, kf1.v2 * k_inv}) * v_bf16_ld_tnsr_b(wc, norm_k, 0);
                const bfloat128 qn1 = v_convert_f32_to_bf16_all_b((float64_pair_t){qf1.v1 * q_inv, qf1.v2 * q_inv}) * v_bf16_ld_tnsr_b(wc, norm_q, 0);
                wc[0] += 128;
                d0 = v_bf16_mac_acc32_b(kn0, qn0, d0, 0);
                d1 = v_bf16_mac_acc32_b(kn1, qn1, d1, 0);
            }
            const float64 dv = hy4_r_sum64((d0.v1 + d0.v2) + (d1.v1 + d1.v2), c4, c2, c1) * inv_sqrt_h;
            const float64 mag = v_f32_max_b(v_f32_abs_b(dv), 1.0e-6f);
            const float64 rt = mag * m5_rsqrt64(mag);
            const float64 sgn = v_f32_sel_grt_f32_b(dv, 0.0f, 1.0f, v_f32_sel_less_f32_b(dv, 0.0f, -1.0f, 0.0f));
            const float64 gv = ink_sigmoid(sgn * rt);

            pc[0] = soff; wc[0] = soff;
            #pragma loop_unroll(1)
            for (int v = 0; v < 24; v += 2) {
                const float64_pair_t xf0 = v_convert_bf16_to_f32_all_b(hy4_eng_x[v + 0]);
                const float64_pair_t sf0 = v_convert_bf16_to_f32_all_b(hy4_eng_sig[v + 0]);
                const float64_pair_t hf0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, hc_scales, 0)); wc[0] += 128;
                const float64_pair_t xf1 = v_convert_bf16_to_f32_all_b(hy4_eng_x[v + 1]);
                const float64_pair_t sf1 = v_convert_bf16_to_f32_all_b(hy4_eng_sig[v + 1]);
                const float64_pair_t hf1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, hc_scales, 0)); wc[0] += 128;
                v_bf16_st_tnsr(pc, x, v_convert_f32_to_bf16_all_b((float64_pair_t){
                    v_f32_mac_b(gv + hf0.v1, sf0.v1, xf0.v1), v_f32_mac_b(gv + hf0.v2, sf0.v2, xf0.v2)})); pc[0] += 128;
                v_bf16_st_tnsr(pc, x, v_convert_f32_to_bf16_all_b((float64_pair_t){
                    v_f32_mac_b(gv + hf1.v1, sf1.v1, xf1.v1), v_f32_mac_b(gv + hf1.v2, sf1.v2, xf1.v2)})); pc[0] += 128;
            }
        }
    }
}
