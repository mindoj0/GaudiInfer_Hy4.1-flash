// SPDX-License-Identifier: Apache-2.0
// Hy4.1-flash 24-TPC Exact On-Device Full-Vocab Softmax Stats, Sampling & Residual Sampling (V=120832).
// 100% pure-VRF 64-lane inclusive prefix scan (ZERO intra-kernel L0D hazards, ZERO scalar logit re-reads!).
// Eliminates 7.24 MiB/round D2H + 1.81M CPU std::exp() calls on Hy4.1-flash's default T=0.9, top_p=1.0!
//   mode == 0 (grid [24]): Part-Z over logits_p[V, T] using max_p[T] -> part_z[64, T].
//   mode == 1 (grid [T]):  Verify stats reduce: Z, max_p, logits_p[tok_in[t], t] -> out_stats[64, T].
//   mode == 2 (grid [1]):  Exact categorical draw for T=1 (u_draw * Z) -> out_tok[0], out_stats[0..2, 0].
//   mode == 3 (grid [24]): Residual Part-Z for T=1: max(0, p - q) -> part_z[64, 1].
//   mode == 4 (grid [1]):  Exact residual draw for T=1 (u_draw * rsum, fallback tok_in[0]) -> out_tok[0].
#include "hy4_math_gaudi2.h"

static inline float64 hy4_exp_cut64(float64 x, float64 mp, float64 inv_t) {
    const float64 d = (x - mp) * inv_t;
    const bool64 keep = v_f32_cmp_grt_b(d, -30.0f);
    const float64 dc = v_f32_max_b(v_f32_min_b(d, 0.0f), -30.0f);
    return v_f32_mov_vb(ink_exp(dc), 0, (float64)0.0f, keep, 0);
}

static inline int64 hy4_r_min64_i32(int64 mn, uchar256 c4, uchar256 c2, uchar256 c1) {
    mn = v_i32_min_b(mn, v_i32_mov_dual_group_all_b(mn, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    mn = v_i32_min_b(mn, v_i32_mov_dual_group_all_b(mn, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    mn = v_i32_min_b(mn, v_i32_mov_group_b(mn, 0xffffffff, 63, 0));
    mn = v_i32_min_b(mn, v_i32_shuffle_b(mn, c4, 0, mn));
    mn = v_i32_min_b(mn, v_i32_shuffle_b(mn, c2, 0, mn));
    mn = v_i32_min_b(mn, v_i32_shuffle_b(mn, c1, 0, mn));
    return mn;
}

static inline int64 hy4_r_max64_i32(int64 mx, uchar256 c4, uchar256 c2, uchar256 c1) {
    mx = v_i32_max_b(mx, v_i32_mov_dual_group_all_b(mx, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    mx = v_i32_max_b(mx, v_i32_mov_dual_group_all_b(mx, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    mx = v_i32_max_b(mx, v_i32_mov_group_b(mx, 0xffffffff, 63, 0));
    mx = v_i32_max_b(mx, v_i32_shuffle_b(mx, c4, 0, mx));
    mx = v_i32_max_b(mx, v_i32_shuffle_b(mx, c2, 0, mx));
    mx = v_i32_max_b(mx, v_i32_shuffle_b(mx, c1, 0, mx));
    return mx;
}

// Pure-VRF 64-lane inclusive prefix sum: out[l] = sum_{j=0..l} x[j].
static inline float64 hy4_prefix_sum64(float64 x, uint64 ulanes) {
    const uint64 l8      = ulanes & 7u;
    const uint64 grp_bit = v_u32_sel_eq_u32_b(ulanes & 8u, 0u, 0u, 0x20u);
    const uint64 sh1_u   = ((((l8 - 1u) & 7u) | 0x80u) | grp_bit) * 0x01010101u;
    const uint64 sh2_u   = ((((l8 - 2u) & 7u) | 0x80u) | grp_bit) * 0x01010101u;
    const uint64 sh4_u   = ((((l8 - 4u) & 7u) | 0x80u) | grp_bit) * 0x01010101u;
    const uint64 shb7_u  = ((7u | 0x80u) | grp_bit) * 0x01010101u;

    x += v_f32_mov_vb(v_f32_shuffle_b(x, *((uchar256*)&sh1_u), 0, x), 0, (float64)0.0f, v_u32_cmp_geq_b(l8, 1u), 0);
    x += v_f32_mov_vb(v_f32_shuffle_b(x, *((uchar256*)&sh2_u), 0, x), 0, (float64)0.0f, v_u32_cmp_geq_b(l8, 2u), 0);
    x += v_f32_mov_vb(v_f32_shuffle_b(x, *((uchar256*)&sh4_u), 0, x), 0, (float64)0.0f, v_u32_cmp_geq_b(l8, 4u), 0);

    const float64 gs    = v_f32_shuffle_b(x, *((uchar256*)&shb7_u), 0, x);
    const float64 gs_sw = v_f32_mov_group_b(gs, 0xffffffff, 63, 0);
    x += v_f32_mov_vb(gs_sw, 0, (float64)0.0f, v_u32_cmp_neq_b(ulanes & 8u, 0u), 0);

    const float64 ds   = gs + gs_sw;
    const float64 d0_b = v_f32_mov_dual_group_all_b(ds, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    const float64 d1_b = v_f32_mov_dual_group_all_b(ds, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    const float64 d2_b = v_f32_mov_dual_group_all_b(ds, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
    x += v_f32_mov_vb(d0_b, 0, (float64)0.0f, v_u32_cmp_geq_b(ulanes, 16u), 0);
    x += v_f32_mov_vb(d1_b, 0, (float64)0.0f, v_u32_cmp_geq_b(ulanes, 32u), 0);
    x += v_f32_mov_vb(d2_b, 0, (float64)0.0f, v_u32_cmp_geq_b(ulanes, 48u), 0);
    return x;
}

void main(tensor logits_p, tensor logits_q, tensor max_p, tensor tok_in,
          tensor part_z, tensor out_stats, tensor out_tok,
          int mode, float inv_t, float u_draw, float max_q, float inv_zp, float inv_zq)
{
    const int5 start = get_index_space_offset();
    const int5 end   = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    const int V   = get_dim_size(logits_p, 0);
    const int T   = get_dim_size(logits_p, 1);
    const int NV  = V >> 6;
    const int per = (NV + 23) / 24;

    const uint64 ulanes = read_lane_id_4b_b();
    const int64  lanes  = (int64)ulanes;
    const uint64 l8  = ulanes & 7u;
    const uint64 c4u = ((l8 ^ 4u) | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((uchar256*)&c4u);
    const uchar256 c2 = *((uchar256*)&c2u);
    const uchar256 c1 = *((uchar256*)&c1u);
    const float64 inv_tv = (float64)inv_t;

    if (mode == 0) {
        // 24-TPC Part-Z across all T rows
        for (int tid = start[0]; tid < end[0]; ++tid) {
            const int v0 = tid * per;
            int v1 = v0 + per;
            if (v1 > NV) v1 = NV;
            for (int t = 0; t < T; ++t) {
                const float64 mp = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){t, 0, 0, 0, 0}, max_p));
                float64 acc = 0.0f;
                #pragma loop_unroll(1)
                for (int v = v0; v < v1; ++v) {
                    int5 c = {v << 6, t, 0, 0, 0};
                    acc += hy4_exp_cut64(v_f32_ld_tnsr_b(c, logits_p, SW_L0CS), mp, inv_tv);
                }
                const float64 zs = hy4_r_sum64(acc, c4, c2, c1);
                v_f32_st_tnsr_partial((int5){tid, t, 0, 0, 0}, part_z, zs, 0, 0);
            }
        }
        return;
    }

    if (mode == 1) {
        // Verify stats reduce (grid [T]): Z, max_p, logits_p[tok_in[t], t]
        const bool64 valid24 = v_i32_cmp_less_b(lanes, 24);
        for (int t = start[0]; t < end[0]; ++t) {
            const float64 pz = v_f32_mov_vb(v_f32_ld_tnsr_b((int5){0, t, 0, 0, 0}, part_z, 0), 0, (float64)0.0f, valid24, 0);
            const float64 Zv = hy4_r_sum64(pz, c4, c2, c1);
            const float mp = s_f32_ld_g((__global__ float*)gen_addr((int5){t, 0, 0, 0, 0}, max_p));
            const int d = s_i32_ld_g((__global__ int*)gen_addr((int5){t, 0, 0, 0, 0}, tok_in));
            float lp = -3.402823466e+38f;
            if (d >= 0 && d < V) {
                lp = s_f32_ld_g((__global__ float*)gen_addr((int5){d, t, 0, 0, 0}, logits_p));
            }
            float64 st = Zv;
            st = v_f32_sel_eq_i32_b(lanes, 1, (float64)mp, st);
            st = v_f32_sel_eq_i32_b(lanes, 2, (float64)lp, st);
            v_f32_st_tnsr((int5){0, t, 0, 0, 0}, out_stats, st);
        }
        return;
    }

    if (mode == 2) {
        // 100% pure-VRF exact categorical draw for T=1 (grid [1])
        if (start[0] != 0) return;
        float pz[24];
        float Z = 0.0f;
        int last_nz_p = 0;
        for (int p = 0; p < 24; ++p) {
            pz[p] = s_f32_ld_g((__global__ float*)gen_addr((int5){p, 0, 0, 0, 0}, part_z));
            Z += pz[p];
            if (pz[p] > 0.0f) last_nz_p = p;
        }
        const float mp = s_f32_ld_g((__global__ float*)gen_addr((int5){0, 0, 0, 0, 0}, max_p));
        const int fb_tok = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, tok_in));
        int64   picked_v  = (int64)fb_tok;
        float64 picked_lg = (float64)mp;

        if (Z > 0.0f) {
            float rem = u_draw * Z;
            int p_win = last_nz_p;
            for (int p = 0; p < 24; ++p) {
                if (pz[p] > 0.0f && rem <= pz[p]) { p_win = p; break; }
                rem -= pz[p];
            }
            const int v0 = p_win * per;
            int v1 = v0 + per;
            if (v1 > NV) v1 = NV;
            const float64 mpv = (float64)mp;

            float64 rem_v      = (float64)rem;
            float64 rem_at_win = rem_v;
            float64 ev_win     = (float64)0.0f;
            float64 lg_win     = (float64)mp;
            int64   base_win   = (int64)(v0 << 6);
            bool64  found      = v_i32_cmp_less_b((int64)1, 0);

            // Track last non-zero vector too in case float rounding slightly overshoots Z
            float64 ev_last    = (float64)0.0f;
            float64 lg_last    = (float64)mp;
            int64   base_last  = (int64)(v0 << 6);

            #pragma loop_unroll(1)
            for (int v = v0; v < v1; ++v) {
                const int b = v << 6;
                int5 c = {b, 0, 0, 0, 0};
                const float64 lv = v_f32_ld_tnsr_b(c, logits_p, SW_L0CS);
                const float64 ev = hy4_exp_cut64(lv, mpv, inv_tv);
                const float64 sv = hy4_r_sum64(ev, c4, c2, c1);
                const bool64  nz = v_f32_cmp_grt_b(sv, 0.0f);
                ev_last   = v_f32_mov_vb(ev,       0, ev_last,   nz, 0);
                lg_last   = v_f32_mov_vb(lv,       0, lg_last,   nz, 0);
                base_last = v_i32_mov_vb((int64)b, 0, base_last, nz, 0);

                const bool64 hit = (~found) & nz & v_f32_cmp_leq_b(rem_v, sv);
                ev_win     = v_f32_mov_vb(ev,       0, ev_win,     hit, 0);
                lg_win     = v_f32_mov_vb(lv,       0, lg_win,     hit, 0);
                base_win   = v_i32_mov_vb((int64)b, 0, base_win,   hit, 0);
                rem_at_win = v_f32_mov_vb(rem_v,    0, rem_at_win, hit, 0);
                found      = found | hit;
                rem_v      = rem_v - sv;
            }
            // Fallback to last_nz vector if float rounding made rem slightly > sum(sv)
            ev_win     = v_f32_mov_vb(ev_win,     0, ev_last,   found, 0);
            lg_win     = v_f32_mov_vb(lg_win,     0, lg_last,   found, 0);
            base_win   = v_i32_mov_vb(base_win,   0, base_last, found, 0);
            rem_at_win = v_f32_mov_vb(rem_at_win, 0, (float64)1.0e30f, found, 0);

            const float64 pfx = hy4_prefix_sum64(ev_win, ulanes);
            const int64 idx_v = base_win + lanes;
            const bool64 nz_l = v_f32_cmp_grt_b(ev_win, 0.0f);
            const bool64 ok_l = nz_l & v_f32_cmp_geq_b(pfx, rem_at_win);
            const int64 first_ok = hy4_r_min64_i32(v_i32_mov_vb(idx_v, 0, (int64)0x7fffffff, ok_l, 0), c4, c2, c1);
            const int64 last_nz  = hy4_r_max64_i32(v_i32_mov_vb(idx_v, 0, (int64)(-1),       nz_l, 0), c4, c2, c1);
            picked_v = v_i32_sel_less_i32_b(first_ok, 0x7fffffff, first_ok,
                                            v_i32_sel_geq_i32_b(last_nz, 0, last_nz, (int64)fb_tok));
            const float64 lg_sel = v_f32_sel_eq_i32_b(idx_v, picked_v, lg_win, (float64)(-3.402823466e+38f));
            const float64 lg_red = hy4_r_max64(lg_sel, c4, c2, c1);
            picked_lg = v_f32_sel_grt_f32_b(lg_red, -3.0e38f, lg_red, (float64)mp);
        }

        v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, out_tok, picked_v, 0, 0);
        float64 st = (float64)Z;
        st = v_f32_sel_eq_i32_b(lanes, 1, (float64)mp, st);
        st = v_f32_sel_eq_i32_b(lanes, 2, picked_lg, st);
        v_f32_st_tnsr((int5){0, 0, 0, 0, 0}, out_stats, st);
        return;
    }

    if (mode == 3) {
        // 24-TPC Residual Part-Z for T=1: sum max(0, p - q)
        const float64 mpv = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, 0, 0, 0, 0}, max_p));
        const float64 mqv = (float64)max_q;
        const float64 izp = (float64)inv_zp;
        const float64 izq = (float64)inv_zq;
        for (int tid = start[0]; tid < end[0]; ++tid) {
            const int v0 = tid * per;
            int v1 = v0 + per;
            if (v1 > NV) v1 = NV;
            float64 acc = 0.0f;
            #pragma loop_unroll(1)
            for (int v = v0; v < v1; ++v) {
                int5 c = {v << 6, 0, 0, 0, 0};
                const float64 pv = hy4_exp_cut64(v_f32_ld_tnsr_b(c, logits_p, SW_L0CS), mpv, inv_tv) * izp;
                const float64 qv = hy4_exp_cut64(v_f32_ld_tnsr_b(c, logits_q, SW_L0CS), mqv, inv_tv) * izq;
                acc += v_f32_max_b(pv - qv, 0.0f);
            }
            const float64 rs = hy4_r_sum64(acc, c4, c2, c1);
            v_f32_st_tnsr_partial((int5){tid, 0, 0, 0, 0}, part_z, rs, 0, 0);
        }
        return;
    }

    // mode == 4: 100% pure-VRF exact residual draw for T=1 (grid [1])
    if (start[0] != 0) return;
    float pz[24];
    float rsum = 0.0f;
    int last_nz_p = 0;
    for (int p = 0; p < 24; ++p) {
        pz[p] = s_f32_ld_g((__global__ float*)gen_addr((int5){p, 0, 0, 0, 0}, part_z));
        rsum += pz[p];
        if (pz[p] > 0.0f) last_nz_p = p;
    }
    const int fb_tok = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, tok_in));
    int64 picked_v = (int64)fb_tok;

    if (rsum > 1.0e-12f) {
        const float64 mpv = (float64)s_f32_ld_g((__global__ float*)gen_addr((int5){0, 0, 0, 0, 0}, max_p));
        const float64 mqv = (float64)max_q;
        const float64 izp = (float64)inv_zp;
        const float64 izq = (float64)inv_zq;
        float rem = u_draw * rsum;
        int p_win = last_nz_p;
        for (int p = 0; p < 24; ++p) {
            if (pz[p] > 0.0f && rem <= pz[p]) { p_win = p; break; }
            rem -= pz[p];
        }
        const int v0 = p_win * per;
        int v1 = v0 + per;
        if (v1 > NV) v1 = NV;

        float64 rem_v      = (float64)rem;
        float64 rem_at_win = rem_v;
        float64 dv_win     = (float64)0.0f;
        int64   base_win   = (int64)(v0 << 6);
        bool64  found      = v_i32_cmp_less_b((int64)1, 0);
        float64 dv_last    = (float64)0.0f;
        int64   base_last  = (int64)(v0 << 6);

        #pragma loop_unroll(1)
        for (int v = v0; v < v1; ++v) {
            const int b = v << 6;
            int5 c = {b, 0, 0, 0, 0};
            const float64 pv = hy4_exp_cut64(v_f32_ld_tnsr_b(c, logits_p, SW_L0CS), mpv, inv_tv) * izp;
            const float64 qv = hy4_exp_cut64(v_f32_ld_tnsr_b(c, logits_q, SW_L0CS), mqv, inv_tv) * izq;
            const float64 dv = v_f32_max_b(pv - qv, 0.0f);
            const float64 sv = hy4_r_sum64(dv, c4, c2, c1);
            const bool64  nz = v_f32_cmp_grt_b(sv, 0.0f);
            dv_last   = v_f32_mov_vb(dv,       0, dv_last,   nz, 0);
            base_last = v_i32_mov_vb((int64)b, 0, base_last, nz, 0);

            const bool64 hit = (~found) & nz & v_f32_cmp_leq_b(rem_v, sv);
            dv_win     = v_f32_mov_vb(dv,       0, dv_win,     hit, 0);
            base_win   = v_i32_mov_vb((int64)b, 0, base_win,   hit, 0);
            rem_at_win = v_f32_mov_vb(rem_v,    0, rem_at_win, hit, 0);
            found      = found | hit;
            rem_v      = rem_v - sv;
        }
        dv_win     = v_f32_mov_vb(dv_win,     0, dv_last,   found, 0);
        base_win   = v_i32_mov_vb(base_win,   0, base_last, found, 0);
        rem_at_win = v_f32_mov_vb(rem_at_win, 0, (float64)1.0e30f, found, 0);

        const float64 pfx = hy4_prefix_sum64(dv_win, ulanes);
        const int64 idx_v = base_win + lanes;
        const bool64 nz_l = v_f32_cmp_grt_b(dv_win, 0.0f);
        const bool64 ok_l = nz_l & v_f32_cmp_geq_b(pfx, rem_at_win);
        const int64 first_ok = hy4_r_min64_i32(v_i32_mov_vb(idx_v, 0, (int64)0x7fffffff, ok_l, 0), c4, c2, c1);
        const int64 last_nz  = hy4_r_max64_i32(v_i32_mov_vb(idx_v, 0, (int64)(-1),       nz_l, 0), c4, c2, c1);
        picked_v = v_i32_sel_less_i32_b(first_ok, 0x7fffffff, first_ok,
                                        v_i32_sel_geq_i32_b(last_nz, 0, last_nz, (int64)fb_tok));
    }
    v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, out_tok, picked_v, 0, 0);
}
