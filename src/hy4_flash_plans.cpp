// SPDX-License-Identifier: Apache-2.0
// Direct-SCAL hardware plan builders for Tencent Hy4.1-flash (PP-2 Dual-Gaudi2).
// Covers:
//   - Card 1 Group-256 INT8 boundary dequant (T in {1, 8, 16..512})
//   - Card 1 final hc_head + RMSNorm + full-vocab F32 lm_head + argmax (T in {1, 8})
//   - Decode layer plans (T=1 and T=8; Dense L0 / MoE L1..41; SWA dense & ring; Sparse dense & >2048)
//   - Prefill layer plans (T in {16, 32, 64, 128, 256, 512}; split Half A [pre/attn_subs/post] + Half B [DynMme MoE])
#include "hy4_flash_internal.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace g2e {

namespace {

DirectTpcTensor t1d(uint64_t addr, DType dt, uint32_t d0) {
    DirectTpcTensor t;
    t.addr = addr; t.dtype = dt; t.dims = 1;
    t.sizes[0] = d0;
    return t;
}

DirectTpcTensor t2d(uint64_t addr, DType dt, uint32_t d0, uint32_t d1) {
    DirectTpcTensor t;
    t.addr = addr; t.dtype = dt; t.dims = 2;
    t.sizes[0] = d0; t.sizes[1] = d1;
    return t;
}

DirectTpcTensor t3d(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
    DirectTpcTensor t;
    t.addr = addr; t.dtype = dt; t.dims = 3;
    t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2;
    return t;
}

DirectTpcTensor t4d(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
    DirectTpcTensor t;
    t.addr = addr; t.dtype = dt; t.dims = 4;
    t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2; t.sizes[3] = d3;
    return t;
}

std::string mme_prefix(uint32_t T) {
    switch (T) {
        case 1:   return "d1_";
        case 2:   return "d2_";
        case 4:   return "d4_";
        case 7:   return "df7_";
        case 8:   return "v8_";
        case 16:  return "pf16_";
        case 32:  return "pf32_";
        case 64:  return "pf64_";
        case 128: return "pf128_";
        case 256:  return "pf256_";
        case 512:  return "pf512_";
        case 1024: return "pf1024_";
        case 2048: return "pf2048_";
        case 4096: return "pf4096_";
        default: throw std::invalid_argument("hy4: unsupported MME batch T=" + std::to_string(T));
    }
}

uint32_t tpcs_for(uint32_t work) {
    return std::max<uint32_t>(1u, std::min<uint32_t>(24u, work));
}

// Create a DirectPlan with full Gaudi2 ECB merging + lean QMAN enabled (cuts multi-stage dispatch overhead!).
std::unique_ptr<DirectPlan> make_hy4_plan(DirectRuntime& rt, bool mme_merge = true) {
    auto p = std::make_unique<DirectPlan>(rt);
    p->set_tpc_merge(true);
    p->set_tpc_lean(true);
    if (mme_merge) p->set_mme_merge(true);
    return p;
}

// Helper to track SOB indices and expected signal counts cleanly inside one DirectPlan.
struct SobAlloc {
    int next_sob = 0;
    std::array<uint32_t, 128> sigs{};

    int alloc() {
        const int id = next_sob++;
        if (id >= 120) throw std::runtime_error("hy4: DirectPlan SOB limit exceeded");
        sigs[size_t(id)] = 0;
        return id;
    }

    void add_mme(DirectPlan& P, const MmeTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c0,
                 int wait_sob, int sig_sob, std::array<int, 4> tags = {-1, -1, -1, -1}) {
        const uint32_t wt = (wait_sob >= 0) ? sigs[size_t(wait_sob)] : 0u;
        P.add_mme(tmpl, a, b, c0, 0, wait_sob, wt, sig_sob, tags);
        if (sig_sob >= 0) sigs[size_t(sig_sob)] += tmpl.signal_count;
    }

    void add_tpc(DirectPlan& P, uint64_t isa, std::span<const DirectTpcTensor> tensors,
                 std::span<const uint32_t> srfs, uint32_t grid0, int wait_sob, int sig_sob,
                 std::span<const int> t_tags = {}, std::span<const int> s_tags = {}) {
        const uint32_t tpcs = tpcs_for(grid0);
        const uint32_t wt = (wait_sob >= 0) ? sigs[size_t(wait_sob)] : 0u;
        // 0x2 = dcache_invalidate only (preserves L0 ICache/LCache/TCache across layers!)
        P.add_tpc_grid(isa, tensors, srfs, {grid0, 1, 1, 1, 1}, 0, tpcs, wait_sob, wt, sig_sob, 0x2,
                       t_tags, 0, s_tags);
        if (sig_sob >= 0) sigs[size_t(sig_sob)] += tpcs;
    }
};

// Append Engram + Attn HC Pre + MLA projections up to q_abs (+ kv_commit + idx_tk_prep/k_pool + idx_q_rope).
// Strictly monotonic SOB/fence ordering on both MME and TPC queues (ZERO out-of-order fence stealing!).
struct PreAttnSobs {
    int qabs = -1;
    int idx_k = -1;
    int qp = -1;
};

PreAttnSobs emit_pre_attn(Hy4Flash::Impl& st, DirectPlan& P, SobAlloc& sa, uint32_t l, uint32_t T,
                          bool need_idx_q) {
    const auto& cfg = st.cfg;
    const auto& w = st.lw[l];
    const auto& lc = st.lc[l];
    const int c = w.card;
    const auto& S = st.scr[c];
    const auto& K = st.tpc[c];
    const std::string pfx = mme_prefix(T);
    const std::string apfx = w.is_swa ? "sw_" : "sp_";
    const std::string dt_sfx = w.attn_fp8 ? "_f8" : "_bf16";
    const uint32_t H = w.heads;
    const uint32_t kv_cap = w.is_swa ? 2048u : st.cap;
    const uint32_t kvc_cap = 2048u;
    const uint64_t cos_hi = w.is_swa ? S.cos_hi_sw : S.cos_hi_sp;
    const uint64_t sin_hi = w.is_swa ? S.sin_hi_sw : S.sin_hi_sp;
    const uint64_t cos_lo = w.is_swa ? S.cos_lo_sw : S.cos_lo_sp;
    const uint64_t sin_lo = w.is_swa ? S.sin_lo_sw : S.sin_lo_sp;

    int wait_x = -1;
    // 0. Optional Engram layer (applied BEFORE attn_hc!)
    if (w.has_engram) {
        const int s_ep = sa.alloc();
        sa.add_mme(P, st.mme.get(pfx + "eng_kv"), S.eng_emb[w.engram_slot], w.eng_kv_w, S.eng_proj, -1, s_ep);
        const int s_ea = sa.alloc();
        const DirectTpcTensor et[] = {
            t2d(S.x_cur, DType::BF16, 12288, T),
            t2d(S.eng_proj, DType::BF16, 15360, T),
            t1d(w.eng_kv_b, DType::BF16, 15360),
            t1d(w.eng_norm_k, DType::BF16, 12288),
            t1d(w.eng_norm_q, DType::BF16, 12288),
            t1d(w.eng_pre_gamma, DType::BF16, 3072),
            t1d(w.eng_hc_scales, DType::BF16, 12288),
            t1d(S.ple_mask, DType::I32, T),
        };
        sa.add_tpc(P, K.engram_apply, et, {}, T, s_ep, s_ea);
        wait_x = s_ea;
    }

    // 1. Attn 4-stream iHC Pre via MME hc_proj (reads hc_fn ONCE!) + 1-pass VLM hc_pre_norm
    const int s_hcd = sa.alloc();
    sa.add_mme(P, st.mme.get(pfx + "hc_proj"), S.x_cur, w.attn_hc_fn, S.hc_dots, wait_x, s_hcd);
    const int s_hpre = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t2d(S.x_cur, DType::BF16, 12288, T),
            t2d(S.hc_dots, DType::F32, 16, T),
            t1d(w.attn_hc_base, DType::F32, 8),
            t1d(w.attn_hc_sc, DType::F32, 2),
            t1d(w.in_norm, DType::BF16, 3072),
            t2d(S.post_hc, DType::F32, 64, T),
            t2d(S.h_bf16, DType::BF16, 3072, T),
            t2d(S.h_f8, DType::F8, 3072, T),
            t2d(S.h_xsc, DType::F32, 64, T),
            t2d(S.h_f32, DType::F32, 3072, T),
        };
        const uint32_t srfs[] = {
            hy4_f32_bits(cfg.rms_norm_eps), hy4_f32_bits(cfg.hc_eps), hy4_f32_bits(cfg.hc_mag),
            w.attn_fp8 ? 1u : 0u, 0u
        };
        sa.add_tpc(P, K.hc_pre_norm, ts, srfs, T, s_hcd, s_hpre);
    }

    // 2. MME FIFO: q_a -> kv_a -> gate -> [idx_wk] -> [idx_wp] (strict FIFO completion order!)
    const int s_qa = sa.alloc();
    const int s_kva = sa.alloc();
    sa.add_mme(P, st.mme.get(pfx + "q_a"), S.h_bf16, w.q_a, S.q_a_out, s_hpre, s_qa);
    sa.add_mme(P, st.mme.get(pfx + "kv_a"), S.h_bf16, w.kv_a, S.kv_raw, -1, s_kva);
    sa.add_mme(P, st.mme.get(pfx + apfx + "gate" + dt_sfx), w.attn_fp8 ? S.h_f8 : S.h_bf16, w.gate, S.gate_raw, -1, -1);

    int s_idx_wk = -1;
    if (!w.is_swa) {
        s_idx_wk = sa.alloc();
        sa.add_mme(P, st.mme.get(pfx + "idx_wk"), S.h_bf16, w.idx_wk, S.idx_tk_raw, -1, s_idx_wk);
        if (need_idx_q) {
            sa.add_mme(P, st.mme.get(pfx + "idx_wp"), S.h_bf16, w.idx_w_proj, S.idx_iw_bf16, -1, -1);
        }
    }

    // 3. TPC: norm_q8 (wait s_qa) -> MME: q_b (wait s_qan) [+ idx_wq]
    const int s_qan = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t2d(S.q_a_out, DType::BF16, 1024, T),
            t1d(w.q_a_norm, DType::BF16, 1024),
            t2d(S.q_resid_bf16, DType::BF16, 1024, T),
            t2d(S.q_resid_f8, DType::F8, 1024, T),
            t2d(S.q_resid_xsc, DType::F32, 64, T),
        };
        const uint32_t srfs[] = {hy4_f32_bits(cfg.rms_norm_eps), w.attn_fp8 ? (w.is_swa ? 2u : 1u) : 0u};
        sa.add_tpc(P, K.norm_q8, ts, srfs, T, s_qa, s_qan);
    }

    const int s_qb = sa.alloc();
    sa.add_mme(P, st.mme.get(pfx + apfx + "qb" + dt_sfx), w.attn_fp8 ? S.q_resid_f8 : S.q_resid_bf16,
               w.q_b, S.q_raw, s_qan, s_qb);
    int s_iwq = -1;
    if (!w.is_swa && need_idx_q) {
        s_iwq = sa.alloc();
        sa.add_mme(P, st.mme.get(pfx + "idx_wq"), S.q_resid_bf16, w.idx_wq_b, S.idx_q, -1, s_iwq);
    }

    // 4. TPC FIFO strictly monotonic: kv_commit (s_kva) -> [idx_tk_prep (s_idx_wk)] -> mla_q_prep (s_qb)
    {
        const DirectTpcTensor ts[] = {
            t2d(S.kv_raw, DType::BF16, 576, T),
            t1d(w.kv_a_norm, DType::BF16, 512),
            t2d(cos_lo, DType::F32, 64, T),
            t2d(sin_lo, DType::F32, 64, T),
            t1d(S.pos, DType::I32, T),
            t2d(lc.kv_cache, DType::BF16, 576, kv_cap),
            t2d(lc.kv_c_fast, DType::BF16, 512, kvc_cap),
        };
        const uint32_t srfs[] = {hy4_f32_bits(cfg.rms_norm_eps), w.is_swa ? 1u : 0u, T};
        const int t_tags[] = {-1, -1, -1, -1, -1, int(kTagAddrKvCache), int(kTagAddrKvCFast)};
        const int s_tags[] = {-1, -1, int(kTagSrfNTok)};
        sa.add_tpc(P, K.mla_kv_commit, ts, srfs, (T + 1u) >> 1, s_kva, -1, t_tags, s_tags);
    }
    if (!w.is_swa) {
        const uint32_t s_max = T + 4u;
        const uint32_t g_max = (s_max >> 2) + 1u;
        const bool use_v8_tk = ((T == 4u || T == 8u) && lc.idx_v8_tk != 0);
        const uint64_t tk_dst = use_v8_tk ? lc.idx_v8_tk : S.idx_tk_stream;
        const DirectTpcTensor ts[] = {
            t2d(S.idx_tk_raw, DType::BF16, 128, T),
            t1d(w.idx_k_norm, DType::BF16, 128),
            t2d(cos_hi, DType::F32, 64, T),
            t2d(sin_hi, DType::F32, 64, T),
            t2d(lc.idx_tail_tk, DType::BF16, 128, 4),
            t2d(lc.idx_tail_cs, DType::F32, 64, 2),
            t2d(tk_dst, DType::BF16, 128, s_max),
            t2d(S.idx_grp_cos, DType::F32, 64, g_max),
            t2d(S.idx_grp_sin, DType::F32, 64, g_max),
        };
        const uint32_t srfs[] = {0u, T, hy4_f32_bits(cfg.rms_norm_eps)};
        const int t_tags[] = {-1, -1, -1, -1, int(kTagAddrIdxTailTk), int(kTagAddrIdxTailCs),
                              use_v8_tk ? int(kTagAddrIdxV8Tk) : -1, -1, -1};
        const int s_tags[] = {int(kTagSrfPos0), int(kTagSrfNTok), -1};
        sa.add_tpc(P, K.idx_tk_prep, ts, srfs, T, s_idx_wk, -1, t_tags, s_tags);
    }

    const int s_qp = sa.alloc();
    {
        const bool pair_t = ((T & 1u) == 0u);
        const uint32_t t_out = (pair_t && T >= 64u) ? 1u : 0u;
        const DirectTpcTensor ts[] = {
            t2d(S.q_raw, DType::BF16, H * 256u, T),
            t2d(S.q_resid_xsc, DType::F32, 64, T),
            t1d(w.attn_fp8 ? w.q_b_sc : S.q_resid_xsc, DType::F32, H * 256u),
            t2d(cos_hi, DType::F32, 64, T),
            t2d(sin_hi, DType::F32, 64, T),
            pair_t ? t3d(S.q_nope, DType::BF16, 384, T >> 1, H) : t3d(S.q_nope, DType::BF16, 192, T, H),
            pair_t ? t3d(S.q_rope, DType::BF16, 128, T >> 1, H) : t3d(S.q_rope, DType::BF16, 64, T, H),
        };
        const uint32_t srfs[] = {w.attn_fp8 ? 1u : 0u, t_out};
        sa.add_tpc(P, K.mla_q_prep, ts, srfs, t_out ? (T >> 1) : ((T * H) >> 1), s_qb, s_qp);
    }

    // 5. MME: qabs (wait s_qp)
    const int s_qabs = sa.alloc();
    sa.add_mme(P, st.mme.get(pfx + apfx + "qabs"), S.q_nope, w.w_uk, S.q_abs, s_qp, s_qabs);

    // 6. Sparse TPC: [idx_q_rope (wait s_iwq -> s_iqr)] -> idx_k_pool (wait s_iqr or s_qp -> s_idx_k)
    // Note: TPC 0 ran idx_tk_prep BEFORE mla_q_prep, so both s_qp and s_iqr strictly guarantee idx_tk_prep finished!
    int s_idx_k = -1;
    if (!w.is_swa) {
        int wait_kp = s_qp;
        if (need_idx_q) {
            const int s_iqr = sa.alloc();
            const DirectTpcTensor ts[] = {
                t3d(S.idx_q, DType::BF16, 128, 16, T),
                t2d(S.idx_iw_bf16, DType::BF16, 16, T),
                t2d(cos_hi, DType::F32, 64, T),
                t2d(sin_hi, DType::F32, 64, T),
                t2d(S.idx_iw_f32, DType::F32, 64, T),
            };
            sa.add_tpc(P, K.idx_q_rope, ts, {}, T * 16u, s_iwq, s_iqr);
            wait_kp = s_iqr;
        }
        s_idx_k = need_idx_q ? sa.alloc() : -1;
        const uint32_t s_max = T + 4u;
        const uint32_t g_max = (s_max >> 2) + 1u;
        const uint32_t g_grid = std::max<uint32_t>(1u, (T + 3u) >> 2);
        const bool use_v8_tk = ((T == 4u || T == 8u) && lc.idx_v8_tk != 0);
        const uint64_t tk_src = use_v8_tk ? lc.idx_v8_tk : S.idx_tk_stream;
        const DirectTpcTensor ts[] = {
            t2d(tk_src, DType::BF16, 128, s_max),
            t2d(w.idx_val, DType::F32, 128, 128),
            t2d(w.idx_gate, DType::F32, 128, 128),
            t2d(w.idx_pos_bias, DType::F32, 128, 4),
            t1d(w.idx_key_norm, DType::F32, 128),
            t2d(S.idx_grp_cos, DType::F32, 64, g_max),
            t2d(S.idx_grp_sin, DType::F32, 64, g_max),
            t2d(lc.idx_k_cache, DType::BF16, 128, st.g_cap),
        };
        const uint32_t srfs[] = {0u, 0u, hy4_f32_bits(cfg.rms_norm_eps)};
        const int t_tags[] = {use_v8_tk ? int(kTagAddrIdxV8Tk) : -1, -1, -1, -1, -1, -1, -1, int(kTagAddrIdxKCache)};
        const int s_tags[] = {int(kTagSrfGBase), int(kTagSrfNGrp), -1};
        sa.add_tpc(P, K.idx_k_pool, ts, srfs, g_grid, wait_kp, s_idx_k, t_tags, s_tags);
    }

    return {s_qabs, s_idx_k, s_qp};
}

// Append post-attention (v_out -> gate_o -> o_proj -> attn_hc_post) + FFN HC Pre + Dense/MoE-Route!
void emit_post_attn_and_ffn(Hy4Flash::Impl& st, DirectPlan& P, SobAlloc& sa, uint32_t l, uint32_t T,
                            int wait_ctx, bool is_prefill_moe, uint32_t tok_off = 0u) {
    const auto& cfg = st.cfg;
    const auto& w = st.lw[l];
    const int c = w.card;
    const auto& S = st.scr[c];
    const auto& K = st.tpc[c];
    const std::string pfx = mme_prefix(T);
    const std::string apfx = w.is_swa ? "sw_" : "sp_";
    const std::string dt_sfx = w.attn_fp8 ? "_f8" : "_bf16";
    const uint32_t H = w.heads;
    const bool write_pp_i8 = (l == st.split - 1u) && !st.pp_bf16;
    // Macro-chunk slice offsets (zero when tok_off == 0!)
    const uint64_t x_cur_s   = S.x_cur      + uint64_t(tok_off) * 12288ull * 2ull;
    const uint64_t post_hc_s = S.post_hc    + uint64_t(tok_off) * 64ull * 4ull;
    const uint64_t ffn_h_s   = is_prefill_moe ? (S.ffn_h_bf16 + uint64_t(tok_off) * 3072ull * 2ull) : S.h_bf16;
    const uint64_t sh_out_s  = S.sh_out     + uint64_t(tok_off) * 3072ull * 2ull;
    const uint64_t moe_idx_s = S.moe_idx    + uint64_t(tok_off) * 16ull * 4ull;
    const uint64_t moe_rw_s  = S.moe_rw     + uint64_t(tok_off) * 64ull * 4ull;
    const uint64_t moe_lf8_s = S.moe_lat_f8 + uint64_t(tok_off) * 1536ull;
    const uint64_t moe_lsc_s = S.moe_lat_sc + uint64_t(tok_off) * 64ull * 4ull;
    const uint64_t pp_i8_s   = S.pp_i8      + uint64_t(tok_off) * 12288ull;
    const uint64_t pp_sc_s   = S.pp_sc      + uint64_t(tok_off) * 64ull * 4ull;

    // 1. v_out (batch_gemm W_UV)
    const int s_vo = sa.alloc();
    sa.add_mme(P, st.mme.get(pfx + apfx + "vout"), S.ctx_full, w.w_uv, S.v_out, wait_ctx, s_vo);

    // 2. gate_o (all-BF16 LUT sigmoid(gate) * v_out + transpose + 1-cycle HW FP8 quant for o_proj)
    const int s_go = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t3d(S.v_out, DType::BF16, 256, T, H),
            t2d(S.gate_raw, DType::BF16, H * 256u, T),
            t2d(S.h_xsc, DType::F32, 64, T),
            w.attn_fp8 ? t1d(w.gate_sc_bf, DType::BF16, H * 256u) : t1d(S.h_xsc, DType::F32, H * 256u),
            t2d(S.o_in_bf16, DType::BF16, H * 256u, T),
            t2d(S.o_in_f8, DType::F8, H * 256u, T),
            t2d(S.o_in_xsc, DType::F32, 64, T),
        };
        const uint32_t srfs[] = {w.attn_fp8 ? 2u : 0u, w.attn_fp8 ? 1u : 0u};
        sa.add_tpc(P, K.mla_gate_o, ts, srfs, T, s_vo, s_go);
    }

    // 3. o_proj MME
    const int s_o = sa.alloc();
    sa.add_mme(P, st.mme.get(pfx + apfx + "o" + dt_sfx), w.attn_fp8 ? S.o_in_f8 : S.o_in_bf16,
               w.o_proj, S.attn_out, s_go, s_o);

    // 4. Attn Post-Norm + 4-stream iHC residual update
    const int s_apst = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t2d(S.attn_out, DType::BF16, 3072, T),
            t2d(S.attn_out, DType::BF16, 3072, T),
            t2d(S.o_in_xsc, DType::F32, 64, T),
            t1d(w.attn_fp8 ? w.o_sc : S.o_in_xsc, DType::F32, 3072),
            t1d(w.post_proj_norm, DType::BF16, 3072),
            t2d(post_hc_s, DType::F32, 64, T),
            t2d(x_cur_s, DType::BF16, 12288, T),
            t2d(x_cur_s, DType::BF16, 12288, T),
            t2d(pp_i8_s, DType::I8, 12288, T),
            t2d(pp_sc_s, DType::F32, 64, T),
        };
        const uint32_t srfs[] = {hy4_f32_bits(cfg.rms_norm_eps), w.attn_fp8 ? 1u : 0u, 0u, 0u};
        sa.add_tpc(P, K.hc_post_norm, ts, srfs, T, s_o, s_apst);
    }

    // 5. FFN 4-stream iHC Pre via MME hc_proj + 1-pass VLM hc_pre_norm (+ h_f32 for exact F32 MoE router!)
    const int s_fhcd = sa.alloc();
    sa.add_mme(P, st.mme.get(pfx + "hc_proj"), x_cur_s, w.ffn_hc_fn, S.hc_dots, s_apst, s_fhcd);
    const int s_fpre = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t2d(x_cur_s, DType::BF16, 12288, T),
            t2d(S.hc_dots, DType::F32, 16, T),
            t1d(w.ffn_hc_base, DType::F32, 8),
            t1d(w.ffn_hc_sc, DType::F32, 2),
            t1d(w.post_attn_norm, DType::BF16, 3072),
            t2d(post_hc_s, DType::F32, 64, T),
            t2d(ffn_h_s, DType::BF16, 3072, T),
            t2d(S.h_f8, DType::F8, 3072, T),
            t2d(S.h_xsc, DType::F32, 64, T),
            t2d(S.h_f32, DType::F32, 3072, T),
        };
        const uint32_t srfs[] = {
            hy4_f32_bits(cfg.rms_norm_eps), hy4_f32_bits(cfg.hc_eps), hy4_f32_bits(cfg.hc_mag),
            0u, w.is_moe ? 1u : 0u
        };
        sa.add_tpc(P, K.hc_pre_norm, ts, srfs, T, s_fhcd, s_fpre);
    }

    // 6a. Dense FFN (Layer 0)
    if (!w.is_moe) {
        const int s_gu = sa.alloc();
        if (T == 2048u) {
            // Split 648-desc pf2048_dns_gu into 2x 324-desc pf1024_dns_gu stages so MME ECB chunks stay <= 18/stage!
            const auto& tm_gu = st.mme.get("pf1024_dns_gu");
            sa.add_mme(P, tm_gu, S.h_bf16, w.dns_gu, S.dns_gu, s_fpre, s_gu);
            P.end_mme_stage();
            sa.add_mme(P, tm_gu, S.h_bf16 + 1024ull * 3072ull * 2ull, w.dns_gu,
                       S.dns_gu + 1024ull * 27648ull * 2ull, -1, s_gu);
        } else {
            sa.add_mme(P, st.mme.get(pfx + "dns_gu"), S.h_bf16, w.dns_gu, S.dns_gu, s_fpre, s_gu);
        }
        const int s_sw = sa.alloc();
        {
            const DirectTpcTensor ts[] = {
                t2d(S.dns_gu, DType::BF16, 27648, T),
                t2d(S.dns_act, DType::BF16, 13824, T),
            };
            sa.add_tpc(P, K.swiglu, ts, {}, T * 108u, s_gu, s_sw);
        }
        const int s_dn = sa.alloc();
        if (T == 2048u) {
            const auto& tm_dn = st.mme.get("pf1024_dns_dn");
            sa.add_mme(P, tm_dn, S.dns_act, w.dns_dn, S.moe_out, s_sw, s_dn);
            P.end_mme_stage();
            sa.add_mme(P, tm_dn, S.dns_act + 1024ull * 13824ull * 2ull, w.dns_dn,
                       S.moe_out + 1024ull * 3072ull * 2ull, -1, s_dn);
        } else {
            sa.add_mme(P, st.mme.get(pfx + "dns_dn"), S.dns_act, w.dns_dn, S.moe_out, s_sw, s_dn);
        }
        {
            const DirectTpcTensor ts[] = {
                t2d(S.moe_out, DType::BF16, 3072, T),
                t2d(S.moe_out, DType::BF16, 3072, T),
                t2d(S.h_xsc, DType::F32, 64, T),
                t1d(S.h_xsc, DType::F32, 3072),
                t1d(w.post_ffn_norm, DType::BF16, 3072),
                t2d(post_hc_s, DType::F32, 64, T),
                t2d(x_cur_s, DType::BF16, 12288, T),
                t2d(x_cur_s, DType::BF16, 12288, T),
                t2d(pp_i8_s, DType::I8, 12288, T),
                t2d(pp_sc_s, DType::F32, 64, T),
            };
            const uint32_t srfs[] = {hy4_f32_bits(cfg.rms_norm_eps), 0u, 0u, write_pp_i8 ? 1u : 0u};
            sa.add_tpc(P, K.hc_post_norm, ts, srfs, T, s_dn, -1);
        }
        return;
    }

    // 6b. LatentMoE: MME FIFO: moe_gate (s_rtm) -> moe_pre (s_pre) [-> sh_gu (s_shgu)] (strict FIFO order!)
    // For ALL MME-MoE paths (decode T<=8 AND prefill T=16..4096!), defer sh_gu/swiglu/sh_dn into pb(l) so pa(l) releases
    // moe_idx D2H immediately AND sh_gu || gather, swiglu || W1, sh_dn || scatter_add run 100% overlapped for FREE!
    const bool defer_sh_to_pb = is_prefill_moe;
    const int s_rtm = sa.alloc();
    const int s_pre = sa.alloc();
    const int s_shgu = defer_sh_to_pb ? -1 : sa.alloc();
    sa.add_mme(P, st.mme.get(pfx + "moe_gate"), S.h_f32, w.router_w, S.router_logits, s_fpre, s_rtm);
    sa.add_mme(P, st.mme.get(pfx + "moe_pre"), ffn_h_s, w.pre_proj, S.moe_lat, -1, s_pre);
    if (!defer_sh_to_pb) {
        sa.add_mme(P, st.mme.get(pfx + "sh_gu"), S.h_bf16, w.sh_gu, S.sh_gu, -1, s_shgu);
    }

    // TPC FIFO strictly monotonic: route512 (s_rtm) -> quant_f8 (s_pre, quantize-once for BOTH decode & prefill!) [-> swiglu (s_shgu -> s_shsw)]!
    {
        const DirectTpcTensor ts[] = {
            t2d(S.router_logits, DType::F32, 512, T),
            t1d(w.router_bias, DType::F32, 512),
            t2d(moe_idx_s, DType::I32, 16, T),
            t2d(moe_rw_s, DType::F32, 64, T),
        };
        const uint32_t srfs[] = {hy4_f32_bits(cfg.routed_scale)};
        sa.add_tpc(P, K.route512_top16, ts, srfs, T, s_rtm, -1);
    }
    {
        const DirectTpcTensor ts[] = {
            t2d(S.moe_lat, DType::BF16, 1536, T),
            t2d(moe_lf8_s, DType::F8, 1536, T),
            t2d(moe_lsc_s, DType::F32, 64, T),
        };
        sa.add_tpc(P, K.quant_f8, ts, {}, T, s_pre, -1);
    }
    if (defer_sh_to_pb) {
        return;  // Half A finishes right after route512_top16 + quant_f8 -> immediate moe_idx D2H!
    }
    const int s_shsw = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t2d(S.sh_gu, DType::BF16, 3072, T),
            t2d(S.sh_act, DType::BF16, 1536, T),
        };
        sa.add_tpc(P, K.swiglu, ts, {}, T * 12u, s_shgu, s_shsw);
    }

    if (is_prefill_moe) {
        // Half A ends right after sh_dn (MME); route512_top16, quant_f8, and sh_dn all signal done_sob (-1)!
        sa.add_mme(P, st.mme.get(pfx + "sh_dn"), S.sh_act, w.sh_dn, sh_out_s, s_shsw, -1);
        return;
    }

    // Decode MoE (T <= 8): sh_dn runs on MME in parallel with TPC MoE!
    // TPC strict chain: s_shsw -> moe_plan_dec -> moe_up_f8 -> moe_dn_f8 -> moe_combine -> MME moe_post -> hc_post_norm!
    sa.add_mme(P, st.mme.get(pfx + "sh_dn"), S.sh_act, w.sh_dn, S.sh_out, s_shsw, -1);

    const int s_plan = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t2d(S.moe_idx, DType::I32, 16, T),
            t1d(S.u_exp, DType::I32, 129),
            t1d(S.u_cnt, DType::I32, 128),
            t2d(S.u_tok, DType::I32, 4, 128),
            t2d(S.u_slot, DType::I32, 4, 128),
        };
        const uint32_t srfs[] = {T};
        const int s_tags[] = {int(kTagSrfTValid)};
        sa.add_tpc(P, K.moe_plan_dec, ts, srfs, 1u, s_shsw, s_plan, {}, s_tags);
    }

    const int s_up = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t2d(S.moe_lat_f8, DType::F8, 1536, T),
            t2d(S.moe_lat_sc, DType::F32, 64, T),
            t1d(S.u_exp, DType::I32, 129),
            t1d(S.u_cnt, DType::I32, 128),
            t2d(S.u_tok, DType::I32, 4, 128),
            t2d(S.u_slot, DType::I32, 4, 128),
            t3d(w.w1_f8, DType::F8, 3072, 1536, 512),
            t2d(w.w1_sc_tpc, DType::F32, 3072, 512),
            t3d(S.dec_act_f8, DType::F8, 1536, 16, T),
            t4d(S.dec_act_sc, DType::F32, 64, 6, 16, T),
        };
        const uint32_t srfs[] = {hy4_f32_bits(cfg.swiglu_limit)};
        sa.add_tpc(P, K.moe_up_f8, ts, srfs, 24u, s_plan, s_up);
    }

    const int s_dn = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t3d(S.dec_act_f8, DType::F8, 1536, 16, T),
            t4d(S.dec_act_sc, DType::F32, 64, 6, 16, T),
            t1d(S.u_exp, DType::I32, 129),
            t1d(S.u_cnt, DType::I32, 128),
            t2d(S.u_tok, DType::I32, 4, 128),
            t2d(S.u_slot, DType::I32, 4, 128),
            t3d(w.w2_f8, DType::F8, 1536, 1536, 512),
            t2d(w.w2_sc_tpc, DType::F32, 1536, 512),
            t3d(S.dec_ys, DType::BF16, 1536, 16, T),
        };
        sa.add_tpc(P, K.moe_dn_f8, ts, {}, 24u, s_up, s_dn);
    }

    const int s_comb = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t3d(S.dec_ys, DType::BF16, 1536, 16, T),
            t2d(S.moe_rw, DType::F32, 64, T),
            t2d(S.moe_lat_out, DType::BF16, 1536, T),
        };
        sa.add_tpc(P, K.moe_combine, ts, {}, T * 12u, s_dn, s_comb);
    }

    // moe_post is queued AFTER sh_dn on MME FIFO, so s_mpost guarantees BOTH sh_dn AND moe_post finished!
    const int s_mpost = sa.alloc();
    sa.add_mme(P, st.mme.get(pfx + "moe_post"), S.moe_lat_out, w.post_proj, S.moe_out, s_comb, s_mpost);

    // Final FFN Post-Norm + routed+shared add + 4-stream iHC residual update (+ optional PP-2 Group-256 INT8 pack!)
    {
        const DirectTpcTensor ts[] = {
            t2d(S.moe_out, DType::BF16, 3072, T),
            t2d(S.sh_out, DType::BF16, 3072, T),
            t2d(S.h_xsc, DType::F32, 64, T),
            t1d(S.h_xsc, DType::F32, 3072),
            t1d(w.post_ffn_norm, DType::BF16, 3072),
            t2d(S.post_hc, DType::F32, 64, T),
            t2d(S.x_cur, DType::BF16, 12288, T),
            t2d(S.x_cur, DType::BF16, 12288, T),
            t2d(S.pp_i8, DType::I8, 12288, T),
            t2d(S.pp_sc, DType::F32, 64, T),
        };
        const uint32_t srfs[] = {hy4_f32_bits(cfg.rms_norm_eps), 0u, 1u, write_pp_i8 ? 1u : 0u};
        sa.add_tpc(P, K.hc_post_norm, ts, srfs, T, s_mpost, -1);
    }
}

}  // namespace

void Hy4TpcLib::load_all(DirectRuntime& rt) {
    const std::string dir = std::string(G2E_TPC_OBJ_DIR) + "/";
    auto ld = [&](const char* name) { return rt.load_tpc_elf(dir + name + "_gaudi2.o"); };
    hc_pre_norm        = ld("hy4_hc_pre_norm");
    hc_post_norm       = ld("hy4_hc_post_norm");
    hc_dequant_g256_i8 = ld("hy4_hc_dequant_g256_i8");
    hc_head_norm       = ld("hy4_hc_head_norm");
    embed_broadcast4   = ld("hy4_embed_broadcast4");
    engram_apply       = ld("hy4_engram_apply");
    norm_q8            = ld("hy4_norm_q8");
    quant_f8           = ld("hy4_quant_f8");
    mla_q_prep         = ld("hy4_mla_q_prep");
    mla_kv_commit      = ld("hy4_mla_kv_commit");
    mla_q_concat       = ld("hy4_mla_q_concat");
    mla_softmax_sink    = ld("hy4_mla_softmax_sink");
    pf_mla_softmax_sink = ld("hy4_pf_mla_softmax_sink");
    pf_swa_softmax      = ld("hy4_pf_swa_softmax");
    pf_spa_softmax      = ld("hy4_pf_spa_softmax");
    mla_gate_o         = ld("hy4_mla_gate_o");
    mla_gather_kv      = ld("hy4_mla_gather_kv");
    ctx_transpose      = ld("hy4_ctx_transpose");
    idx_q_rope         = ld("hy4_idx_q_rope");
    idx_tk_prep        = ld("hy4_idx_tk_prep");
    idx_k_pool         = ld("hy4_idx_k_pool");
    idx_score_reduce   = ld("hy4_idx_score_reduce");
    idx_topk511        = ld("hy4_idx_topk511");
    swiglu             = ld("hy4_swiglu");
    route512_top16     = ld("hy4_route512_top16");
    argmax_f32         = ld("hy4_argmax_f32");
    moe_plan_dec       = ld("hy4_moe_plan_dec");
    moe_up_f8          = ld("hy4_moe_up_f8");
    moe_dn_f8          = ld("hy4_moe_dn_f8");
    moe_combine        = ld("hy4_moe_combine");
    pf_moe_hist        = ld("hy4_pf_moe_hist");
    pf_moe_gather_q8   = ld("hy4_pf_moe_gather_q8");
    pf_moe_swiglu_q8   = ld("hy4_pf_moe_swiglu_q8");
    pf_moe_scatter_add = ld("hy4_pf_moe_scatter_add");
    dfly_add_argmax    = ld("hy4_dfly_add_argmax");
    dfly_cat_norm      = ld("hy4_dfly_cat_norm");
    dfly_fuse012       = ld("hy4_dfly_fuse012");
    dfly_rmsnorm_resid = ld("hy4_dfly_rmsnorm_resid");
    dfly_kv_build      = ld("hy4_dfly_kv_build");
    dfly_lc_scale      = ld("hy4_dfly_lc_scale");
    dfly_vec_add       = ld("hy4_dfly_vec_add");
    dfly_embed_lookup  = ld("hy4_dfly_embed_lookup");
    idx_tail_rollback  = ld("hy4_idx_tail_rollback");
    softmax_sample_f32 = ld("hy4_softmax_sample_f32");
    logits_topk_f32    = ld("m5_logits_topk_f32");
}

const MmeTemplate& Hy4MmeLib::get(const std::string& name) {
    std::lock_guard<std::mutex> lk(mu);
    auto it = map.find(name);
    if (it != map.end()) return it->second;
    auto tmpl = MmeTemplate::load_dir(dir + "/" + name);
    return map.emplace(name, std::move(tmpl)).first->second;
}

DirectPlan* Hy4Flash::Impl::get_or_build_embed_bcast(uint32_t T) {
    auto& slot = embed_bcast_plans[T];
    if (slot) return slot.get();
    slot = make_hy4_plan(*rt[0]);
    SobAlloc sa;
    const auto& S = scr[0];
    const DirectTpcTensor ts[] = {
        t2d(S.moe_out, DType::BF16, 3072, T),
        t2d(S.x_cur,   DType::BF16, 12288, T),
    };
    sa.add_tpc(*slot, tpc[0].embed_broadcast4, ts, {}, 6u * T, -1, -1);
    slot->prepare();
    return slot.get();
}

DirectPlan* Hy4Flash::Impl::get_or_build_pp_deq(uint32_t T) {
    auto& slot = pp_deq_plans[T];
    if (slot) return slot.get();
    slot = make_hy4_plan(*rt[1]);
    SobAlloc sa;
    const auto& S = scr[1];
    const DirectTpcTensor ts[] = {
        t2d(S.pp_i8, DType::I8, 12288, T),
        t2d(S.pp_sc, DType::F32, 64, T),
        t2d(S.x_cur, DType::BF16, 12288, T),
    };
    sa.add_tpc(*slot, tpc[1].hc_dequant_g256_i8, ts, {}, 48u * T, -1, -1);
    slot->prepare();
    return slot.get();
}

DirectPlan* Hy4Flash::Impl::get_or_build_head(uint32_t T) {
    auto& slot = (T == 1) ? head_t1 : ((T == 4) ? head_t4 : ((T == 8) ? head_t8 : head_t16));
    if (slot) return slot.get();
    slot = make_hy4_plan(*rt[1]);
    SobAlloc sa;
    const auto& S = scr[1];
    const auto& K = tpc[1];
    const int s_hn = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t2d(S.x_cur, DType::BF16, 12288, T),
            t2d(hw.hc_head_fn, DType::F32, 12288, 4),
            t1d(hw.hc_head_base, DType::F32, 4),
            t1d(hw.hc_head_sc, DType::F32, 1),
            t1d(hw.final_norm, DType::BF16, 3072),
            t2d(S.h_fin, DType::BF16, 3072, T),
        };
        const uint32_t srfs[] = {hy4_f32_bits(cfg.rms_norm_eps), hy4_f32_bits(cfg.hc_eps)};
        const int t_tags[] = {int(kTagAddrKvCache), -1, -1, -1, -1, int(kTagAddrHFinOut)};
        sa.add_tpc(*slot, K.hc_head_norm, ts, srfs, T, -1, s_hn, t_tags);
    }
    const int s_lm = sa.alloc();
    const std::string lm_name = (T == 16u) ? "v16_lmhead" : ((T == 32u) ? "v32_lmhead" : (mme_prefix(T) + "lmhead"));
    sa.add_mme(*slot, mme.get(lm_name), S.h_fin, hw.lm_head, S.logits, s_hn, s_lm,
               {int(kTagAddrHFinOut), -1, int(kTagAddrLogitsOut), -1});
    const int s_am0 = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t2d(S.logits, DType::F32, cfg.vocab, T),
            t2d(S.argmax_part_val, DType::F32, 64, T),
            t2d(S.argmax_part_idx, DType::I32, 64, T),
            t1d(S.argmax_idx, DType::I32, T),
            t1d(S.argmax_val, DType::F32, T),
        };
        const uint32_t srf0[] = {0u};
        const uint32_t srf1[] = {1u};
        const int t_tags[] = {int(kTagAddrLogitsOut), -1, -1, int(kTagAddrArgmaxIdxOut), int(kTagAddrArgmaxValOut)};
        sa.add_tpc(*slot, K.argmax_f32, ts, srf0, 24u, s_lm, s_am0, t_tags);
        sa.add_tpc(*slot, K.argmax_f32, ts, srf1, 1u, s_am0, -1, t_tags);
    }
    slot->prepare();
    return slot.get();
}

DirectPlan* Hy4Flash::Impl::get_or_build_dec_layer(uint32_t l, uint32_t T, uint32_t pos_end, uint32_t g_valid) {
    const int ti = (T == 1) ? 0 : ((T == 4) ? 1 : 2);
    auto& lp = dec_plans[ti][l];
    const auto& w = lw[l];
    const auto& lc_l = lc[l];
    const int c = w.card;
    const auto& S = scr[c];
    const auto& K = tpc[c];
    const std::string pfx = mme_prefix(T);
    const uint32_t H = w.heads;

    std::unique_ptr<DirectPlan>* target = nullptr;
    bool is_swa_ring = false;
    bool is_sp_sparse = false;
    uint32_t S_bkt = 256;
    uint32_t G_bkt = 1024;

    if (w.is_swa) {
        if (pos_end <= 512) {
            const uint32_t si = (pos_end <= 256) ? 0u : 1u;
            S_bkt = (si == 0u) ? 256u : 512u;
            target = &lp.swa_dense[si];
        } else {
            is_swa_ring = true;
            S_bkt = (T == 1) ? 512u : 640u;
            target = &lp.swa_ring;
        }
    } else {
        if (pos_end <= 2048) {
            const uint32_t si = hy4_dense_s_idx(pos_end);
            S_bkt = hy4_dense_s_val(si);
            target = &lp.sp_dense[si];
        } else {
            is_sp_sparse = true;
            S_bkt = 2048u;
            G_bkt = hy4_idx_g_key(g_valid);
            if (lp.sp_sparse_g != G_bkt) {
                lp.sp_sparse.reset();  // free old G_bkt SCAL binary_pool bytes immediately!
                lp.sp_sparse_g = G_bkt;
            }
            target = &lp.sp_sparse;
        }
    }
    if (*target) return target->get();

    *target = make_hy4_plan(*rt[c], /*mme_merge=*/true);
    DirectPlan& P = **target;
    SobAlloc sa;

    const auto ps = emit_pre_attn(*this, P, sa, l, T, is_sp_sparse);

    int s_ctx_ready = -1;
    if (w.is_swa) {
        if (is_swa_ring && (T == 4u || T == 8u)) {
            // Fast BF16 SWA ring path (T=4/8):
            //   1. mla_gather_kv (mode=6, ZERO kv_gather_c!) runs IN PARALLEL with qabs MME (waits on ps.qp)!
            //   2. sw_qk_640_bf (BF16) -> 4H in-place pf_swa_softmax -> strided sw_pv_640_s576!
            {
                const DirectTpcTensor ts[] = {
                    t2d(lc_l.kv_cache, DType::BF16, 576, 2048),
                    t2d(S.idx_sel, DType::I32, S_bkt, 1),
                    t3d(S.kv_gather_full, DType::BF16, 576, S_bkt, 1),
                    t3d(S.kv_gather_full, DType::BF16, 576, S_bkt, 1),
                };
                const uint32_t srfs[] = {6u, 0u, S_bkt, 0u};
                const int t_tags[] = {int(kTagAddrKvCache), -1, -1, -1};
                const int s_tags[] = {-1, int(kTagSrfWinBase), int(kTagSrfSValid), -1};
                sa.add_tpc(P, K.mla_gather_kv, ts, srfs, S_bkt >> 1, ps.qp, -1, t_tags, s_tags);
            }
            const int s_qc = sa.alloc();
            {
                const DirectTpcTensor ts[] = {
                    t3d(S.q_abs, DType::BF16, 512, T, H),
                    t3d(S.q_rope, DType::BF16, 64, T, H),
                    t3d(S.q_full_sub, DType::BF16, 576, T, H),
                };
                const uint32_t srfs[] = {0u, 0u};
                sa.add_tpc(P, K.mla_q_concat, ts, srfs, (T * H) >> 1, ps.qabs, s_qc);
            }
            const int s_qk = sa.alloc();
            sa.add_mme(P, mme.get(pfx + "sw_qk_640_bf"), S.q_full_sub, S.kv_gather_full, S.scores, s_qc, s_qk);
            const int s_sm = sa.alloc();
            {
                const DirectTpcTensor ts[] = {
                    t3d(S.scores, DType::BF16, 640, T, H),
                    t1d(w.sinks, DType::F32, H),
                    t1d(S.pos, DType::I32, T),
                    t3d(S.scores, DType::BF16, 640, T, H),
                };
                const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 0u, S_bkt, 0u};
                const int s_tags[] = {-1, int(kTagSrfWinBase), int(kTagSrfSValid), -1};
                sa.add_tpc(P, K.pf_swa_softmax, ts, srfs, T * 16u, s_qk, s_sm, {}, s_tags);
            }
            s_ctx_ready = sa.alloc();
            const auto& tmpl_sw_pv = (T == 4u) ? tmpl_d4_sw_pv_640_s576 : tmpl_v8_sw_pv_640_s576;
            sa.add_mme(P, tmpl_sw_pv, S.scores, S.kv_gather_full, S.ctx_full, s_sm, s_ctx_ready);
        } else {
            uint64_t kv_k = lc_l.kv_cache;
            uint64_t kv_v = lc_l.kv_c_fast;
            if (is_swa_ring) {
                const DirectTpcTensor ts[] = {
                    t2d(lc_l.kv_cache, DType::BF16, 576, 2048),
                    t2d(S.idx_sel, DType::I32, S_bkt, 1),
                    t3d(S.kv_gather_full, DType::BF16, 576, S_bkt, 1),
                    t3d(S.kv_gather_c, DType::BF16, 512, S_bkt, 1),
                };
                const uint32_t srfs[] = {0u, 0u, S_bkt, 0u};
                const int t_tags[] = {int(kTagAddrKvCache), -1, -1, -1};
                const int s_tags[] = {-1, int(kTagSrfWinBase), int(kTagSrfSValid), -1};
                sa.add_tpc(P, K.mla_gather_kv, ts, srfs, S_bkt >> 1, ps.qp, -1, t_tags, s_tags);
                kv_k = S.kv_gather_full;
                kv_v = S.kv_gather_c;
            }
            const int s_qc = sa.alloc();
            {
                const DirectTpcTensor ts[] = {
                    t3d(S.q_abs, DType::BF16, 512, T, H),
                    t3d(S.q_rope, DType::BF16, 64, T, H),
                    t3d(S.q_full_sub, DType::BF16, 576, T, H),
                };
                const uint32_t srfs[] = {0u, 0u};
                sa.add_tpc(P, K.mla_q_concat, ts, srfs, (T * H) >> 1, ps.qabs, s_qc);
            }

            const int s_qk = sa.alloc();
            sa.add_mme(P, mme.get(pfx + "sw_qk_" + std::to_string(S_bkt)), S.q_full_sub, kv_k, S.scores, s_qc, s_qk,
                       {-1, is_swa_ring ? -1 : int(kTagAddrKvCache), -1, -1});

            const int s_sm = sa.alloc();
            {
                const DirectTpcTensor ts[] = {
                    t3d(S.scores, DType::F32, S_bkt, T, H),
                    t3d(S.scores, DType::BF16, S_bkt, T, H),
                    t1d(w.sinks, DType::F32, H),
                    t1d(S.pos, DType::I32, T),
                    t2d(S.idx_sel, DType::I32, S_bkt, T),
                    t3d(S.probs, DType::BF16, S_bkt, T, H),
                };
                const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 1u, 0u, S_bkt, 0u, 0u, 0u};
                const int s_tags[] = {-1, -1, int(kTagSrfWinBase), int(kTagSrfSValid), -1, -1, -1};
                sa.add_tpc(P, K.mla_softmax_sink, ts, srfs, T * H, s_qk, s_sm, {}, s_tags);
            }

            s_ctx_ready = sa.alloc();
            sa.add_mme(P, mme.get(pfx + "sw_pv_" + std::to_string(S_bkt)), S.probs, kv_v, S.ctx_full, s_sm, s_ctx_ready,
                       {-1, is_swa_ring ? -1 : int(kTagAddrKvCFast), -1, -1});
        }
    } else if (!is_sp_sparse) {
        // Dense Sparse (pos_end <= 2048): ps.qabs strictly follows s_qp (where idx_k_pool waited), strict monotonic!
        const int s_qc = sa.alloc();
        {
            const DirectTpcTensor ts[] = {
                t3d(S.q_abs, DType::BF16, 512, T, H),
                t3d(S.q_rope, DType::BF16, 64, T, H),
                t3d(S.q_full_sub, DType::BF16, 576, T, H),
            };
            const uint32_t srfs[] = {0u, 0u};
            sa.add_tpc(P, K.mla_q_concat, ts, srfs, (T * H) >> 1, ps.qabs, s_qc);
        }

        const int s_qk = sa.alloc();
        sa.add_mme(P, mme.get(pfx + "sp_qk_" + std::to_string(S_bkt)), S.q_full_sub, lc_l.kv_cache, S.scores, s_qc, s_qk,
                   {-1, int(kTagAddrKvCache), -1, -1});

        const int s_sm = sa.alloc();
        {
            const DirectTpcTensor ts[] = {
                t3d(S.scores, DType::F32, S_bkt, T, H),
                t3d(S.scores, DType::BF16, S_bkt, T, H),
                t1d(w.sinks, DType::F32, H),
                t1d(S.pos, DType::I32, T),
                t2d(S.idx_sel, DType::I32, S_bkt, T),
                t3d(S.probs, DType::BF16, S_bkt, T, H),
            };
            const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 0u, 0u, S_bkt, 0u, 0u, 0u};
            const int s_tags[] = {-1, -1, -1, int(kTagSrfSValid), -1, -1, -1};
            sa.add_tpc(P, K.mla_softmax_sink, ts, srfs, T * H, s_qk, s_sm, {}, s_tags);
        }

        s_ctx_ready = sa.alloc();
        sa.add_mme(P, mme.get(pfx + "sp_pv_" + std::to_string(S_bkt)), S.probs, lc_l.kv_c_fast, S.ctx_full, s_sm, s_ctx_ready,
                   {-1, int(kTagAddrKvCFast), -1, -1});
    } else {
        // Sparse > 2048: 100% strict linear chain supporting G up to 262144 (1M tokens!) via <=65536 chunks:
        //   loop g_off: idx_sc (wait prev -> s_isc) -> idx_score_reduce (s_red)
        //   -> idx_topk511 (s_tk) -> mla_gather_kv (s_gkv) -> mla_q_concat (s_gath) -> sp_qk -> softmax -> sp_pv!
        int prev_red = ps.idx_k;
        uint32_t ci_dec = 0u;
        for (uint32_t g_off = 0; g_off < G_bkt; ++ci_dec) {
            const uint32_t chunk_g = std::min<uint32_t>(65536u, G_bkt - g_off);
            const int s_isc = sa.alloc();
            sa.add_mme(P, mme.get(pfx + "idx_sc_" + std::to_string(chunk_g)), S.idx_q,
                       lc_l.idx_k_cache + uint64_t(g_off) * 128ull * 2ull, S.idx_raw,
                       prev_red, s_isc, {-1, int(kTagAddrIdxKBase) + int(ci_dec), -1, -1});

            const int s_red = sa.alloc();
            {
                const DirectTpcTensor ts[] = {
                    t3d(S.idx_raw, DType::F32, chunk_g, 16, T),
                    t3d(S.idx_raw, DType::BF16, chunk_g, 16, T),
                    t2d(S.idx_iw_f32, DType::F32, 64, T),
                    t1d(S.pos, DType::I32, T),
                    t2d(S.idx_g_sc, DType::I16, g_cap, T),
                };
                const uint32_t srfs[] = {g_off, 0u, 0u};
                const int t_tags[] = {-1, -1, -1, -1, int(kTagAddrIdxGSc)};
                sa.add_tpc(P, K.idx_score_reduce, ts, srfs, T * (chunk_g >> 7), s_isc, s_red, t_tags);
            }
            prev_red = s_red;
            g_off += chunk_g;
        }

        const bool has_dfly_sel = (lc_l.dfly_sel != 0);
        const uint64_t sel_buf = has_dfly_sel ? lc_l.dfly_sel : S.idx_sel;
        const int sel_tag = has_dfly_sel ? int(kTagAddrDflySel) : -1;
        const int s_tk = sa.alloc();
        {
            const DirectTpcTensor ts[] = {
                t2d(S.idx_g_sc, DType::I16, g_cap, T),
                t1d(S.pos, DType::I32, T),
                t2d(sel_buf, DType::I32, 2048, T),
            };
            const uint32_t srfs[] = {g_valid, 0u};
            const int t_tags[] = {int(kTagAddrIdxGSc), -1, sel_tag};
            const int s_tags[] = {int(kTagSrfGValid), -1};
            sa.add_tpc(P, K.idx_topk511, ts, srfs, T, prev_red, s_tk, t_tags, s_tags);
        }

        const bool use_bf_sp = (T == 4u || T == 8u);
        const uint32_t swap_th = (T == 1) ? 0u : 1u;
        const int s_gkv = sa.alloc();
        {
            // T==4/8 uses mode 4 (ZERO kv_gather_c + strided pf4b/pf8b_sp_pv_s576 -> 2x faster gather!); T==1 uses mode 2!
            const DirectTpcTensor ts[] = {
                t2d(lc_l.kv_cache, DType::BF16, 2304, cap >> 2),
                t2d(sel_buf, DType::I32, 2048, T),
                t3d(S.kv_gather_full, DType::BF16, 2304, 512, T),
                use_bf_sp ? t3d(S.kv_gather_full, DType::BF16, 2304, 512, T) : t3d(S.kv_gather_c, DType::BF16, 512, 2048, T),
            };
            const uint32_t srfs[] = {use_bf_sp ? 4u : 2u, 0u, 2048u, 0u};
            const int t_tags[] = {int(kTagAddrKvCache), sel_tag, -1, -1};
            sa.add_tpc(P, K.mla_gather_kv, ts, srfs, 512u * T, s_tk, s_gkv, t_tags);
        }
        const int s_gath = sa.alloc();
        {
            const DirectTpcTensor ts[] = {
                t3d(S.q_abs, DType::BF16, 512, T, H),
                t3d(S.q_rope, DType::BF16, 64, T, H),
                swap_th ? t3d(S.q_full_sub, DType::BF16, 576, H, T) : t3d(S.q_full_sub, DType::BF16, 576, T, H),
            };
            const uint32_t srfs[] = {swap_th, 0u};
            sa.add_tpc(P, K.mla_q_concat, ts, srfs, (T * H) >> 1, s_gkv, s_gath);
        }

        const int s_qk = sa.alloc();
        if (T == 1u) {
            sa.add_mme(P, mme.get("d1_sp_qk_2048"), S.q_full_sub, S.kv_gather_full, S.scores, s_gath, s_qk);
        } else if (T == 4u) {
            sa.add_mme(P, mme.get("pf4b_sp_qk_2048_bf"), S.q_full_sub, S.kv_gather_full, S.scores, s_gath, s_qk);
        } else {
            sa.add_mme(P, mme.get("pf8b_sp_qk_2048_bf"), S.q_full_sub, S.kv_gather_full, S.scores, s_gath, s_qk);
        }

        const int s_sm = sa.alloc();
        if (T == 1u) {
            const DirectTpcTensor ts[] = {
                t3d(S.scores, DType::F32, 2048, T, H),
                t3d(S.scores, DType::BF16, 2048, T, H),
                t1d(w.sinks, DType::F32, H),
                t1d(S.pos, DType::I32, T),
                t2d(sel_buf, DType::I32, 2048, T),
                t3d(S.probs, DType::BF16, 2048, T, H),
            };
            const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 3u, 0u, 2048u, 0u, 0u, 0u};
            const int t_tags[] = {-1, -1, -1, -1, sel_tag, -1};
            sa.add_tpc(P, K.mla_softmax_sink, ts, srfs, T * H, s_qk, s_sm, t_tags);
        } else {
            const DirectTpcTensor ts[] = {
                t3d(S.scores, DType::BF16, 2048, H, T),
                t1d(w.sinks, DType::F32, H),
                t1d(S.pos, DType::I32, T),
                t3d(S.probs, DType::BF16, 2048, H, T),
            };
            const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 3u, 0u, 2048u, 1u, 0u};
            sa.add_tpc(P, K.pf_mla_softmax_sink, ts, srfs, T * H, s_qk, s_sm);
        }

        if (T == 1) {
            s_ctx_ready = sa.alloc();
            sa.add_mme(P, mme.get("d1_sp_pv_2048"), S.probs, S.kv_gather_c, S.ctx_full, s_sm, s_ctx_ready);
        } else {
            const int s_pv = sa.alloc();
            sa.add_mme(P, (T == 4u) ? tmpl_pf4b_pv_s576 : tmpl_pf8b_pv_s576, S.probs, S.kv_gather_full, S.ctx_sub, s_sm, s_pv);
            s_ctx_ready = sa.alloc();
            const DirectTpcTensor ts[] = {
                t3d(S.ctx_sub, DType::BF16, 512, H, T),
                t3d(S.ctx_full, DType::BF16, 512, T, H),
            };
            const uint32_t srfs[] = {1u, 0u};
            sa.add_tpc(P, K.ctx_transpose, ts, srfs, T * H, s_pv, s_ctx_ready);
        }
    }

    emit_post_attn_and_ffn(*this, P, sa, l, T, s_ctx_ready, /*is_prefill_moe=*/(w.is_moe && dec_mme_moe));
    P.prepare();
    return target->get();
}

void Hy4Flash::Impl::get_or_build_pf_layer_a(uint32_t l, uint32_t T, uint32_t pos_end, uint32_t g_valid,
                                             std::vector<DirectPlan*>& out_plans, uint32_t strip_idx) {
    auto& vec = pf_plans[T];
    if (vec.empty()) vec.resize(cfg.num_layers);
    auto& lp = vec[l];
    const auto& w = lw[l];
    const auto& lc_l = lc[l];
    const int c = w.card;
    const auto& S = scr[c];
    const auto& K = tpc[c];
    const uint32_t H = w.heads;
    const uint32_t tok_off = strip_idx * T;

    // 1. a_pre_s[strip_idx] (reads strip slice of macro x_cur/eng/ple/cos/sin -> strip-level Q/K/V/idx!)
    if (!lp.a_pre_s[strip_idx]) {
        lp.a_pre_s[strip_idx] = make_hy4_plan(*rt[c]);
        SobAlloc sa2;
        const std::string pfx = mme_prefix(T);
        const std::string apfx = w.is_swa ? "sw_" : "sp_";
        const std::string dt_sfx = w.attn_fp8 ? "_f8" : "_bf16";
        const uint32_t kv_cap = w.is_swa ? 2048u : cap;
        const uint32_t kvc_cap = 2048u;
        const uint64_t x_cur_s   = S.x_cur    + uint64_t(tok_off) * 12288ull * 2ull;
        const uint64_t post_hc_s = S.post_hc  + uint64_t(tok_off) * 64ull * 4ull;
        const uint64_t ple_s     = S.ple_mask + uint64_t(tok_off) * 4ull;
        const uint64_t pos_s     = S.pos      + uint64_t(tok_off) * 4ull;
        const uint64_t cos_hi    = (w.is_swa ? S.cos_hi_sw : S.cos_hi_sp) + uint64_t(tok_off) * 64ull * 4ull;
        const uint64_t sin_hi    = (w.is_swa ? S.sin_hi_sw : S.sin_hi_sp) + uint64_t(tok_off) * 64ull * 4ull;
        const uint64_t cos_lo    = (w.is_swa ? S.cos_lo_sw : S.cos_lo_sp) + uint64_t(tok_off) * 64ull * 4ull;
        const uint64_t sin_lo    = (w.is_swa ? S.sin_lo_sw : S.sin_lo_sp) + uint64_t(tok_off) * 64ull * 4ull;
        DirectPlan& P = *lp.a_pre_s[strip_idx];

        int wait_x = -1;
        if (w.has_engram) {
            const uint64_t eng_s = S.eng_emb[w.engram_slot] + uint64_t(tok_off) * 1536ull * 2ull;
            const int s_ep = sa2.alloc();
            sa2.add_mme(P, mme.get(pfx + "eng_kv"), eng_s, w.eng_kv_w, S.eng_proj, -1, s_ep);
            const int s_ea = sa2.alloc();
            const DirectTpcTensor et[] = {
                t2d(x_cur_s, DType::BF16, 12288, T),
                t2d(S.eng_proj, DType::BF16, 15360, T),
                t1d(w.eng_kv_b, DType::BF16, 15360),
                t1d(w.eng_norm_k, DType::BF16, 12288),
                t1d(w.eng_norm_q, DType::BF16, 12288),
                t1d(w.eng_pre_gamma, DType::BF16, 3072),
                t1d(w.eng_hc_scales, DType::BF16, 12288),
                t1d(ple_s, DType::I32, T),
            };
            sa2.add_tpc(P, K.engram_apply, et, {}, T, s_ep, s_ea);
            wait_x = s_ea;
        }
        const int s_hcd = sa2.alloc();
        sa2.add_mme(P, mme.get(pfx + "hc_proj"), x_cur_s, w.attn_hc_fn, S.hc_dots, wait_x, s_hcd);
        const int s_hpre = sa2.alloc();
        {
            const DirectTpcTensor ts[] = {
                t2d(x_cur_s, DType::BF16, 12288, T),
                t2d(S.hc_dots, DType::F32, 16, T),
                t1d(w.attn_hc_base, DType::F32, 8),
                t1d(w.attn_hc_sc, DType::F32, 2),
                t1d(w.in_norm, DType::BF16, 3072),
                t2d(post_hc_s, DType::F32, 64, T),
                t2d(S.h_bf16, DType::BF16, 3072, T),
                t2d(S.h_f8, DType::F8, 3072, T),
                t2d(S.h_xsc, DType::F32, 64, T),
                t2d(S.h_f32, DType::F32, 3072, T),
            };
            const uint32_t srfs[] = {
                hy4_f32_bits(cfg.rms_norm_eps), hy4_f32_bits(cfg.hc_eps), hy4_f32_bits(cfg.hc_mag),
                w.attn_fp8 ? 1u : 0u, 0u
            };
            sa2.add_tpc(P, K.hc_pre_norm, ts, srfs, T, s_hcd, s_hpre);
        }
        const int s_qa = sa2.alloc();
        const int s_kva = sa2.alloc();
        sa2.add_mme(P, mme.get(pfx + "q_a"), S.h_bf16, w.q_a, S.q_a_out, s_hpre, s_qa);
        sa2.add_mme(P, mme.get(pfx + "kv_a"), S.h_bf16, w.kv_a, S.kv_raw, -1, s_kva);
        sa2.add_mme(P, mme.get(pfx + apfx + "gate" + dt_sfx), w.attn_fp8 ? S.h_f8 : S.h_bf16, w.gate, S.gate_raw, -1, -1);

        int s_idx_wk = -1;
        if (!w.is_swa) {
            s_idx_wk = sa2.alloc();
            sa2.add_mme(P, mme.get(pfx + "idx_wk"), S.h_bf16, w.idx_wk, S.idx_tk_raw, -1, s_idx_wk);
            sa2.add_mme(P, mme.get(pfx + "idx_wp"), S.h_bf16, w.idx_w_proj, S.idx_iw_bf16, -1, -1);
        }
        const int s_qan = sa2.alloc();
        {
            const DirectTpcTensor ts[] = {
                t2d(S.q_a_out, DType::BF16, 1024, T),
                t1d(w.q_a_norm, DType::BF16, 1024),
                t2d(S.q_resid_bf16, DType::BF16, 1024, T),
                t2d(S.q_resid_f8, DType::F8, 1024, T),
                t2d(S.q_resid_xsc, DType::F32, 64, T),
            };
            const uint32_t srfs[] = {hy4_f32_bits(cfg.rms_norm_eps), w.attn_fp8 ? (w.is_swa ? 2u : 1u) : 0u};
            sa2.add_tpc(P, K.norm_q8, ts, srfs, T, s_qa, s_qan);
        }
        const int s_qb = sa2.alloc();
        sa2.add_mme(P, mme.get(pfx + apfx + "qb" + dt_sfx), w.attn_fp8 ? S.q_resid_f8 : S.q_resid_bf16,
                    w.q_b, S.q_raw, s_qan, s_qb);
        int s_iwq = -1;
        if (!w.is_swa) {
            s_iwq = sa2.alloc();
            sa2.add_mme(P, mme.get(pfx + "idx_wq"), S.q_resid_bf16, w.idx_wq_b, S.idx_q, -1, s_iwq);
        }
        // Strictly monotonic TPC FIFO: kv_commit (s_kva) -> [idx_tk_prep (s_idx_wk)] -> q_prep (s_qb) -> [idx_q_rope (s_iwq) -> idx_k_pool (s_iqr)]
        {
            const DirectTpcTensor ts[] = {
                t2d(S.kv_raw, DType::BF16, 576, T),
                t1d(w.kv_a_norm, DType::BF16, 512),
                t2d(cos_lo, DType::F32, 64, T),
                t2d(sin_lo, DType::F32, 64, T),
                t1d(pos_s, DType::I32, T),
                t2d(lc_l.kv_cache, DType::BF16, 576, kv_cap),
                t2d(lc_l.kv_c_fast, DType::BF16, 512, kvc_cap),
            };
            const uint32_t srfs[] = {hy4_f32_bits(cfg.rms_norm_eps), w.is_swa ? 1u : 0u, T};
            const int t_tags[] = {-1, -1, -1, -1, -1, int(kTagAddrKvCache), int(kTagAddrKvCFast)};
            const int s_tags[] = {-1, -1, int(kTagSrfNTok)};
            sa2.add_tpc(P, K.mla_kv_commit, ts, srfs, (T + 1u) >> 1, s_kva, -1, t_tags, s_tags);
        }
        if (!w.is_swa) {
            const uint32_t s_max = T + 4u;
            const uint32_t g_max = (s_max >> 2) + 1u;
            const DirectTpcTensor ts[] = {
                t2d(S.idx_tk_raw, DType::BF16, 128, T),
                t1d(w.idx_k_norm, DType::BF16, 128),
                t2d(cos_hi, DType::F32, 64, T),
                t2d(sin_hi, DType::F32, 64, T),
                t2d(lc_l.idx_tail_tk, DType::BF16, 128, 4),
                t2d(lc_l.idx_tail_cs, DType::F32, 64, 2),
                t2d(S.idx_tk_stream, DType::BF16, 128, s_max),
                t2d(S.idx_grp_cos, DType::F32, 64, g_max),
                t2d(S.idx_grp_sin, DType::F32, 64, g_max),
            };
            const uint32_t srfs[] = {0u, T, hy4_f32_bits(cfg.rms_norm_eps)};
            const int t_tags[] = {-1, -1, -1, -1, int(kTagAddrIdxTailTk), int(kTagAddrIdxTailCs), -1, -1, -1};
            const int s_tags[] = {int(kTagSrfPos0), int(kTagSrfNTok), -1};
            sa2.add_tpc(P, K.idx_tk_prep, ts, srfs, T, s_idx_wk, -1, t_tags, s_tags);
        }
        const int s_qp = sa2.alloc();
        {
            const bool pair_t = ((T & 1u) == 0u);
            const uint32_t t_out = (pair_t && T >= 64u) ? 1u : 0u;
            const DirectTpcTensor ts[] = {
                t2d(S.q_raw, DType::BF16, H * 256u, T),
                t2d(S.q_resid_xsc, DType::F32, 64, T),
                t1d(w.attn_fp8 ? w.q_b_sc : S.q_resid_xsc, DType::F32, H * 256u),
                t2d(cos_hi, DType::F32, 64, T),
                t2d(sin_hi, DType::F32, 64, T),
                pair_t ? t3d(S.q_nope, DType::BF16, 384, T >> 1, H) : t3d(S.q_nope, DType::BF16, 192, T, H),
                pair_t ? t3d(S.q_rope, DType::BF16, 128, T >> 1, H) : t3d(S.q_rope, DType::BF16, 64, T, H),
            };
            const uint32_t srfs[] = {w.attn_fp8 ? 1u : 0u, t_out};
            sa2.add_tpc(P, K.mla_q_prep, ts, srfs, t_out ? (T >> 1) : ((T * H) >> 1), s_qb, s_qp);
        }
        sa2.add_mme(P, mme.get(pfx + apfx + "qabs"), S.q_nope, w.w_uk, S.q_abs, s_qp, -1);
        if (!w.is_swa) {
            const int s_iqr = sa2.alloc();
            {
                const DirectTpcTensor ts[] = {
                    t3d(S.idx_q, DType::BF16, 128, 16, T),
                    t2d(S.idx_iw_bf16, DType::BF16, 16, T),
                    t2d(cos_hi, DType::F32, 64, T),
                    t2d(sin_hi, DType::F32, 64, T),
                    t2d(S.idx_iw_f32, DType::F32, 64, T),
                };
                sa2.add_tpc(P, K.idx_q_rope, ts, {}, T * 16u, s_iwq, s_iqr);
            }
            const uint32_t s_max = T + 4u;
            const uint32_t g_max = (s_max >> 2) + 1u;
            const uint32_t g_grid = std::max<uint32_t>(1u, (T + 3u) >> 2);
            const DirectTpcTensor ts[] = {
                t2d(S.idx_tk_stream, DType::BF16, 128, s_max),
                t2d(w.idx_val, DType::F32, 128, 128),
                t2d(w.idx_gate, DType::F32, 128, 128),
                t2d(w.idx_pos_bias, DType::F32, 128, 4),
                t1d(w.idx_key_norm, DType::F32, 128),
                t2d(S.idx_grp_cos, DType::F32, 64, g_max),
                t2d(S.idx_grp_sin, DType::F32, 64, g_max),
                t2d(lc_l.idx_k_cache, DType::BF16, 128, g_cap),
            };
            const uint32_t srfs[] = {0u, 0u, hy4_f32_bits(cfg.rms_norm_eps)};
            const int t_tags[] = {-1, -1, -1, -1, -1, -1, -1, int(kTagAddrIdxKCache)};
            const int s_tags[] = {int(kTagSrfGBase), int(kTagSrfNGrp), -1};
            sa2.add_tpc(P, K.idx_k_pool, ts, srfs, g_grid, s_iqr, -1, t_tags, s_tags);
        }
        P.prepare();
    }
    out_plans.push_back(lp.a_pre_s[strip_idx].get());

    // 2. Card-shared Attention sub-plans (4 strip instances with baked pos_s -> ZERO inter-strip host waits!):
    //    2-Slot ALL-IN-SRAM Ping-Pong + BF16 scores + 4-tok aligned gather + branchless exp2!
    const uint64_t pos_s = S.pos + uint64_t(tok_off) * 4ull;
    auto& sha = pf_shared_attn[c][T][strip_idx & 3u];
    auto emit_pair_pingpong = [&](SobAlloc& sa, uint32_t s0, uint32_t s1,
                                  auto&& emit_prep, auto&& emit_qk, auto&& emit_sm, auto&& emit_pv, auto&& emit_copy) {
        const uint32_t nt = s1 - s0;
        int w_prev = sa.alloc();
        emit_prep(s0, 0, -1, w_prev);
        for (uint32_t p = 0; p < nt; p += 2u) {
            const uint32_t a = s0 + p;
            const uint32_t b = a + 1u;
            const int w_a = sa.alloc();
            emit_qk(a, 0, w_prev, w_a);
            if (p > 0u) {
                emit_copy(a - 1u, 1, w_prev, w_a);
                emit_prep(b, 1, -1, w_a);
            } else {
                emit_prep(b, 1, -1, w_a);
            }
            const int w_b = sa.alloc();
            emit_qk(b, 1, w_a, w_b);
            emit_sm(a, 0, w_a, w_b);
            const int w_c = sa.alloc();
            emit_pv(a, 0, w_b, w_c);
            emit_sm(b, 1, w_b, w_c);
            const int w_d = sa.alloc();
            emit_pv(b, 1, w_c, w_d);
            emit_copy(a, 0, w_c, w_d);
            if (p + 2u < nt) {
                emit_prep(a + 2u, 0, -1, w_d);
            }
            w_prev = w_d;
        }
        emit_copy(s1 - 1u, 1, w_prev, -1);
    };

    if (w.is_swa) {
        const bool ring = (pos_end > 512);
        const uint32_t si = (pos_end <= 256) ? 0u : 1u;
        const uint32_t S_bkt = ring ? 640u : (si == 0u ? 256u : 512u);
        if (!ring && sha.swa_dense_si != si) {
            sha.swa_dense_attn.clear();
            sha.swa_dense_si = si;
        }
        auto* attn_vec = ring ? &sha.swa_ring_attn : &sha.swa_dense_attn;
        if (attn_vec->empty()) {
            const bool swa_ring_128 = ring && (T >= 128u);
            if (swa_ring_128) {
                // ULTRA-FAST QT=128 SWA Ring (half the tiles, mode=6 ZERO kv_c_out, strided pf128_sw_pv_640_s576 -> HBM pf_y_raw, 1-shot ctx_transpose!)
                // 2-slot SRAM layout (20 MiB/slot = 40 MiB <= 46 MiB):
                //   0..1M: sl_kvf [576, 640] BF16 (0.70M) | 1..10M: sl_qf [576, 128, 64] (9.0M) | 10..20M: sl_sc==sl_pr [640, 128, 64] (10.0M)
                const uint32_t QT = 128u;
                const uint32_t n_sub = T / QT;  // 1..8
                const auto& tmpl_qk = mme.get("pf128_sw_qk_640_bf");
                const auto& tmpl_pv = tmpl_pf128_sw_pv_640_s576;
                const uint64_t sb = S.attn_sram_base;
                const uint64_t kCtxStride = 512ull * 128ull * 64ull * 2ull;  // 8 MiB/tile in HBM S.pf_y_raw (disjoint from Half-A!)
                auto sl_kvf = [&](int s) { return sb + uint64_t(s) * (20ull << 20) + 0ull; };
                auto sl_qf  = [&](int s) { return sb + uint64_t(s) * (20ull << 20) + (1ull << 20); };
                auto sl_sc  = [&](int s) { return sb + uint64_t(s) * (20ull << 20) + (10ull << 20); };

                auto P_ptr = make_hy4_plan(*rt[c], /*mme_merge=*/true);
                DirectPlan& P = *P_ptr;
                SobAlloc sa;
                auto emit_prep = [&](uint32_t sk, int sl, int wait_s, int sig_s) {
                    const uint32_t t_off = sk * QT;
                    const DirectTpcTensor tg[] = {
                        t2d(lc_l.kv_cache, DType::BF16, 576, 2048),
                        t2d(S.idx_sel, DType::I32, S_bkt, 1),
                        t3d(sl_kvf(sl), DType::BF16, 576, S_bkt, 1),
                        t3d(sl_kvf(sl), DType::BF16, 576, S_bkt, 1),
                    };
                    const uint32_t srfs_g[] = {6u, 0u, S_bkt, 0u};
                    const int t_tags[] = {int(kTagAddrKvCache), -1, -1, -1};
                    const int s_tags[] = {-1, int(100u + sk), int(200u + sk), -1};
                    sa.add_tpc(P, K.mla_gather_kv, tg, srfs_g, S_bkt >> 1, wait_s, sig_s, t_tags, s_tags);
                    const DirectTpcTensor tq[] = {
                        t3d(S.q_abs, DType::BF16, 512, T, H),
                        t3d(S.q_rope, DType::BF16, 64, T, H),
                        t3d(sl_qf(sl), DType::BF16, 576, QT, H),
                    };
                    const uint32_t srfs_q[] = {0u, t_off};
                    sa.add_tpc(P, K.mla_q_concat, tq, srfs_q, (QT * H) >> 1, -1, sig_s);
                };
                auto emit_qk = [&](uint32_t /*sk*/, int sl, int wait_s, int sig_s) {
                    sa.add_mme(P, tmpl_qk, sl_qf(sl), sl_kvf(sl), sl_sc(sl), wait_s, sig_s);
                };
                auto emit_sm = [&](uint32_t sk, int sl, int wait_s, int sig_s) {
                    const uint32_t t_off = sk * QT;
                    const DirectTpcTensor ts[] = {
                        t3d(sl_sc(sl), DType::BF16, S_bkt, QT, H),
                        t1d(w.sinks, DType::F32, H),
                        t1d(pos_s, DType::I32, T),
                        t3d(sl_sc(sl), DType::BF16, S_bkt, QT, H),
                    };
                    const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 0u, S_bkt, t_off};
                    const int t_tags[] = {-1, int(kTagAddrSinks), -1, -1};
                    const int s_tags[] = {-1, int(100u + sk), int(200u + sk), -1};
                    sa.add_tpc(P, K.pf_swa_softmax, ts, srfs, QT * 16u, wait_s, sig_s, t_tags, s_tags);
                };
                auto emit_pv = [&](uint32_t sk, int sl, int wait_s, int sig_s) {
                    const uint64_t dst = (n_sub == 1u) ? S.ctx_full : (S.pf_y_raw + uint64_t(sk) * kCtxStride);
                    sa.add_mme(P, tmpl_pv, sl_sc(sl), sl_kvf(sl), dst, wait_s, sig_s);
                };

                if (n_sub == 1u) {
                    const int s_p = sa.alloc(), s_q = sa.alloc(), s_m = sa.alloc();
                    emit_prep(0, 0, -1, s_p);
                    emit_qk(0, 0, s_p, s_q);
                    emit_sm(0, 0, s_q, s_m);
                    emit_pv(0, 0, s_m, -1);
                } else {
                    std::vector<int> s_prep(n_sub, -1), s_qk(n_sub, -1), s_sm(n_sub, -1), s_pv(n_sub, -1);
                    for (uint32_t k = 0; k < n_sub; ++k) {
                        s_prep[k] = sa.alloc();
                        s_qk[k]   = sa.alloc();
                        s_sm[k]   = sa.alloc();
                        if (k + 2u < n_sub || k + 1u == n_sub) s_pv[k] = sa.alloc();
                    }
                    emit_prep(0, 0, -1, s_prep[0]);
                    emit_qk  (0, 0, s_prep[0], s_qk[0]);
                    emit_prep(1, 1, -1, s_prep[1]);
                    emit_qk  (1, 1, s_prep[1], s_qk[1]);
                    for (uint32_t p = 0; p < n_sub; p += 2u) {
                        const uint32_t a = p;
                        const uint32_t b = p + 1u;
                        emit_sm(a, 0, s_qk[a], s_sm[a]);
                        emit_pv(a, 0, s_sm[a], s_pv[a]);
                        if (b < n_sub) {
                            emit_sm(b, 1, s_qk[b], s_sm[b]);
                            emit_pv(b, 1, s_sm[b], s_pv[b]);
                        }
                        if (a + 2u < n_sub) {
                            emit_prep(a + 2u, 0, s_pv[a], s_prep[a + 2u]);
                            emit_qk  (a + 2u, 0, s_prep[a + 2u], s_qk[a + 2u]);
                        }
                        if (b + 2u < n_sub) {
                            emit_prep(b + 2u, 1, s_pv[b], s_prep[b + 2u]);
                            emit_qk  (b + 2u, 1, s_prep[b + 2u], s_qk[b + 2u]);
                        }
                    }
                    // 1-shot tiled ctx_transpose -> S.ctx_full[512, T, 64] (waits on final MME PV!)
                    const DirectTpcTensor tc[] = {
                        t3d(S.pf_y_raw, DType::BF16, 512, QT, H * n_sub),
                        t3d(S.ctx_full, DType::BF16, 512, T, H),
                    };
                    const uint32_t srfs_c[] = {2u, H};
                    sa.add_tpc(P, K.ctx_transpose, tc, srfs_c, T * H, s_pv[n_sub - 1u], -1);
                }
                P.prepare();
                attn_vec->push_back(std::move(P_ptr));
            } else {
            const uint32_t QT = (T >= 64u) ? 64u : T;
            const std::string qpfx = mme_prefix(QT);
            const uint32_t n_sub = T / QT;
            const auto& tmpl_qk = mme.get(qpfx + "sw_qk_" + std::to_string(S_bkt) + "_bf");
            const auto& tmpl_pv = mme.get(qpfx + "sw_pv_" + std::to_string(S_bkt));
            const uint64_t sb = S.attn_sram_base;
            // In-place softmax (sl_pr == sl_sc -> 15 MiB/slot = 30 MiB total <= 46 MiB SRAM!)
            auto sl_kvf = [&](int s) { return sb + uint64_t(s) * (16ull << 20) + 0ull; };
            auto sl_kvc = [&](int s) { return sb + uint64_t(s) * (16ull << 20) + (768ull << 10); };
            auto sl_qf  = [&](int s) { return sb + uint64_t(s) * (16ull << 20) + (1536ull << 10); };
            auto sl_sc  = [&](int s) { return sb + uint64_t(s) * (16ull << 20) + (6ull << 20); };
            auto sl_pr  = [&](int s) { return ring ? sl_sc(s) : (sb + uint64_t(s) * (16ull << 20) + (11ull << 20)); };
            auto sl_ctx = [&](int s) { return sb + uint64_t(s) * (16ull << 20) + (11ull << 20); };

            if (n_sub == 1u) {
                auto P_ptr = make_hy4_plan(*rt[c], /*mme_merge=*/ring);
                DirectPlan& P = *P_ptr;
                SobAlloc sa;
                uint64_t kv_k = lc_l.kv_cache, kv_v = lc_l.kv_c_fast;
                int w_qc = -1;
                if (ring) {
                    const int s_gkv = sa.alloc();
                    const DirectTpcTensor ts[] = {
                        t2d(lc_l.kv_cache, DType::BF16, 576, 2048),
                        t2d(S.idx_sel, DType::I32, S_bkt, 1),
                        t3d(sl_kvf(0), DType::BF16, 576, S_bkt, 1),
                        t3d(sl_kvc(0), DType::BF16, 512, S_bkt, 1),
                    };
                    const uint32_t srfs[] = {0u, 0u, S_bkt, 0u};
                    const int t_tags[] = {int(kTagAddrKvCache), -1, -1, -1};
                    const int s_tags[] = {-1, 100, 200, -1};
                    sa.add_tpc(P, K.mla_gather_kv, ts, srfs, S_bkt >> 1, -1, s_gkv, t_tags, s_tags);
                    kv_k = sl_kvf(0); kv_v = sl_kvc(0); w_qc = s_gkv;
                }
                const int s_qc = sa.alloc();
                {
                    const DirectTpcTensor ts[] = {
                        t3d(S.q_abs, DType::BF16, 512, T, H),
                        t3d(S.q_rope, DType::BF16, 64, T, H),
                        t3d(sl_qf(0), DType::BF16, 576, QT, H),
                    };
                    const uint32_t srfs[] = {0u, 0u};
                    sa.add_tpc(P, K.mla_q_concat, ts, srfs, (QT * H) >> 1, w_qc, s_qc);
                }
                const int s_qk = sa.alloc();
                sa.add_mme(P, tmpl_qk, sl_qf(0), kv_k, sl_sc(0), s_qc, s_qk,
                           {-1, ring ? -1 : int(kTagAddrKvCache), -1, -1});
                const int s_sm = sa.alloc();
                if (ring) {
                    const DirectTpcTensor ts[] = {
                        t3d(sl_sc(0), DType::BF16, S_bkt, QT, H),
                        t1d(w.sinks, DType::F32, H),
                        t1d(pos_s, DType::I32, T),
                        t3d(sl_pr(0), DType::BF16, S_bkt, QT, H),
                    };
                    const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 0u, S_bkt, 0u};
                    const int t_tags[] = {-1, int(kTagAddrSinks), -1, -1};
                    const int s_tags[] = {-1, 100, 200, -1};
                    sa.add_tpc(P, K.pf_swa_softmax, ts, srfs, QT * 16u, s_qk, s_sm, t_tags, s_tags);
                } else {
                    const DirectTpcTensor ts[] = {
                        t3d(sl_sc(0), DType::BF16, S_bkt, QT, H),
                        t1d(w.sinks, DType::F32, H),
                        t1d(pos_s, DType::I32, T),
                        t3d(sl_pr(0), DType::BF16, S_bkt, QT, H),
                    };
                    const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 1u, 0u, S_bkt, 0u, 0u};
                    const int t_tags[] = {-1, int(kTagAddrSinks), -1, -1};
                    const int s_tags[] = {-1, -1, -1, int(kTagSrfSValid), -1, -1};
                    sa.add_tpc(P, K.pf_mla_softmax_sink, ts, srfs, QT * H, s_qk, s_sm, t_tags, s_tags);
                }
                sa.add_mme(P, tmpl_pv, sl_pr(0), kv_v, S.ctx_full, s_sm, -1,
                           {-1, ring ? -1 : int(kTagAddrKvCFast), -1, -1});
                P.prepare();
                attn_vec->push_back(std::move(P_ptr));
            } else {
                // Note: dense uses non-aliasing sl_pr (11..15 MiB) & sl_ctx (15..19 MiB) with 20 MiB/slot!
                auto sl_pr_m  = [&](int s) { return ring ? sl_sc(s) : (sb + uint64_t(s) * (20ull << 20) + (11ull << 20)); };
                auto sl_ctx_m = [&](int s) { return ring ? sl_ctx(s) : (sb + uint64_t(s) * (20ull << 20) + (16ull << 20)); };
                auto sl_qf_m  = [&](int s) { return ring ? sl_qf(s)  : (sb + uint64_t(s) * (20ull << 20) + (1536ull << 10)); };
                auto sl_sc_m  = [&](int s) { return ring ? sl_sc(s)  : (sb + uint64_t(s) * (20ull << 20) + (6ull << 20)); };
                for (uint32_t s0 = 0; s0 < n_sub; s0 += 16u) {
                    const uint32_t s1 = std::min(n_sub, s0 + 16u);
                    auto P_ptr = make_hy4_plan(*rt[c], /*mme_merge=*/ring);
                    DirectPlan& P = *P_ptr;
                    SobAlloc sa;
                    auto emit_prep = [&](uint32_t sk, int sl, int wait_s, int sig_s) {
                        const uint32_t t_off = sk * QT;
                        int w_next = wait_s;
                        if (ring) {
                            const DirectTpcTensor ts[] = {
                                t2d(lc_l.kv_cache, DType::BF16, 576, 2048),
                                t2d(S.idx_sel, DType::I32, S_bkt, 1),
                                t3d(sl_kvf(sl), DType::BF16, 576, S_bkt, 1),
                                t3d(sl_kvc(sl), DType::BF16, 512, S_bkt, 1),
                            };
                            const uint32_t srfs[] = {0u, 0u, S_bkt, 0u};
                            const int t_tags[] = {int(kTagAddrKvCache), -1, -1, -1};
                            const int s_tags[] = {-1, int(100u + sk), int(200u + sk), -1};
                            sa.add_tpc(P, K.mla_gather_kv, ts, srfs, S_bkt >> 1, w_next, sig_s, t_tags, s_tags);
                            w_next = -1;
                        }
                        const DirectTpcTensor ts[] = {
                            t3d(S.q_abs, DType::BF16, 512, T, H),
                            t3d(S.q_rope, DType::BF16, 64, T, H),
                            t3d(sl_qf_m(sl), DType::BF16, 576, QT, H),
                        };
                        const uint32_t srfs[] = {0u, t_off};
                        sa.add_tpc(P, K.mla_q_concat, ts, srfs, (QT * H) >> 1, w_next, sig_s);
                    };
                    auto emit_qk = [&](uint32_t /*sk*/, int sl, int wait_s, int sig_s) {
                        sa.add_mme(P, tmpl_qk, sl_qf_m(sl), ring ? sl_kvf(sl) : lc_l.kv_cache, sl_sc_m(sl), wait_s, sig_s,
                                   {-1, ring ? -1 : int(kTagAddrKvCache), -1, -1});
                    };
                    auto emit_sm = [&](uint32_t sk, int sl, int wait_s, int sig_s) {
                        const uint32_t t_off = sk * QT;
                        if (ring) {
                            const DirectTpcTensor ts[] = {
                                t3d(sl_sc_m(sl), DType::BF16, S_bkt, QT, H),
                                t1d(w.sinks, DType::F32, H),
                                t1d(pos_s, DType::I32, T),
                                t3d(sl_pr_m(sl), DType::BF16, S_bkt, QT, H),
                            };
                            const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 0u, S_bkt, t_off};
                            const int t_tags[] = {-1, int(kTagAddrSinks), -1, -1};
                            const int s_tags[] = {-1, int(100u + sk), int(200u + sk), -1};
                            sa.add_tpc(P, K.pf_swa_softmax, ts, srfs, QT * 16u, wait_s, sig_s, t_tags, s_tags);
                        } else {
                            const DirectTpcTensor ts[] = {
                                t3d(sl_sc_m(sl), DType::BF16, S_bkt, QT, H),
                                t1d(w.sinks, DType::F32, H),
                                t1d(pos_s, DType::I32, T),
                                t3d(sl_pr_m(sl), DType::BF16, S_bkt, QT, H),
                            };
                            const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 1u, 0u, S_bkt, 0u, t_off};
                            const int t_tags[] = {-1, int(kTagAddrSinks), -1, -1};
                            const int s_tags[] = {-1, -1, -1, int(kTagSrfSValid), -1, -1};
                            sa.add_tpc(P, K.pf_mla_softmax_sink, ts, srfs, QT * H, wait_s, sig_s, t_tags, s_tags);
                        }
                    };
                    auto emit_pv = [&](uint32_t /*sk*/, int sl, int wait_s, int sig_s) {
                        sa.add_mme(P, tmpl_pv, sl_pr_m(sl), ring ? sl_kvc(sl) : lc_l.kv_c_fast, sl_ctx_m(sl), wait_s, sig_s,
                                   {-1, ring ? -1 : int(kTagAddrKvCFast), -1, -1});
                    };
                    auto emit_copy = [&](uint32_t sk, int sl, int wait_s, int sig_s) {
                        const uint32_t t_off = sk * QT;
                        const DirectTpcTensor ts[] = {
                            t3d(sl_ctx_m(sl), DType::BF16, 512, QT, H),
                            t3d(S.ctx_full, DType::BF16, 512, T, H),
                        };
                        const uint32_t srfs[] = {0u, t_off};
                        sa.add_tpc(P, K.ctx_transpose, ts, srfs, QT * H, wait_s, sig_s);
                    };
                    emit_pair_pingpong(sa, s0, s1, emit_prep, emit_qk, emit_sm, emit_pv, emit_copy);
                    P.prepare();
                    attn_vec->push_back(std::move(P_ptr));
                }
            }
            }
        }
        for (auto& up : *attn_vec) {
            up->patch_addr(kTagAddrKvCache, lc_l.kv_cache);
            if (!ring) up->patch_addr(kTagAddrKvCFast, lc_l.kv_c_fast);
            up->patch_addr(kTagAddrSinks, w.sinks);
            out_plans.push_back(up.get());
        }
    } else if (pos_end <= 2048) {
        const uint32_t si = hy4_dense_s_idx(pos_end);
        const uint32_t S_bkt = hy4_dense_s_val(si);
        if (sha.sp_dense_si != si) {
            sha.sp_dense_attn.clear();
            sha.sp_dense_si = si;
        }
        auto* attn_vec = &sha.sp_dense_attn;
        if (attn_vec->empty()) {
            const uint32_t QT = (T >= 64u) ? 64u : T;
            const std::string qpfx = mme_prefix(QT);
            const uint32_t n_sub = T / QT;
            const auto& tmpl_qk = mme.get(qpfx + "sp_qk_" + std::to_string(S_bkt) + "_bf");
            const auto& tmpl_pv = mme.get(qpfx + "sp_pv_" + std::to_string(S_bkt));
            const uint64_t sb = S.attn_sram_base;
            auto sl_qf  = [&](int s) { return sb + uint64_t(s) * (21ull << 20) + 0ull; };
            auto sl_sc  = [&](int s) { return sb + uint64_t(s) * (21ull << 20) + (2560ull << 10); };
            auto sl_pr  = [&](int s) { return sb + uint64_t(s) * (21ull << 20) + (10752ull << 10); };
            auto sl_ctx = [&](int s) { return sb + uint64_t(s) * (21ull << 20) + (18944ull << 10); };

            if (n_sub == 1u) {
                auto P_ptr = make_hy4_plan(*rt[c], /*mme_merge=*/false);
                DirectPlan& P = *P_ptr;
                SobAlloc sa;
                const int s_qc = sa.alloc();
                {
                    const DirectTpcTensor ts[] = {
                        t3d(S.q_abs, DType::BF16, 512, T, H),
                        t3d(S.q_rope, DType::BF16, 64, T, H),
                        t3d(sl_qf(0), DType::BF16, 576, QT, H),
                    };
                    const uint32_t srfs[] = {0u, 0u};
                    sa.add_tpc(P, K.mla_q_concat, ts, srfs, (QT * H) >> 1, -1, s_qc);
                }
                const int s_qk = sa.alloc();
                sa.add_mme(P, tmpl_qk, sl_qf(0), lc_l.kv_cache, sl_sc(0), s_qc, s_qk, {-1, int(kTagAddrKvCache), -1, -1});
                const int s_sm = sa.alloc();
                {
                    const DirectTpcTensor ts[] = {
                        t3d(sl_sc(0), DType::BF16, S_bkt, QT, H),
                        t1d(w.sinks, DType::F32, H),
                        t1d(pos_s, DType::I32, T),
                        t3d(sl_pr(0), DType::BF16, S_bkt, QT, H),
                    };
                    const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 0u, 0u, S_bkt, 0u, 0u};
                    const int t_tags[] = {-1, int(kTagAddrSinks), -1, -1};
                    const int s_tags[] = {-1, -1, -1, int(kTagSrfSValid), -1, -1};
                    sa.add_tpc(P, K.pf_mla_softmax_sink, ts, srfs, QT * H, s_qk, s_sm, t_tags, s_tags);
                }
                sa.add_mme(P, tmpl_pv, sl_pr(0), lc_l.kv_c_fast, S.ctx_full, s_sm, -1,
                           {-1, int(kTagAddrKvCFast), -1, -1});
                P.prepare();
                attn_vec->push_back(std::move(P_ptr));
            } else {
                for (uint32_t s0 = 0; s0 < n_sub; s0 += 16u) {
                    const uint32_t s1 = std::min(n_sub, s0 + 16u);
                    auto P_ptr = make_hy4_plan(*rt[c], /*mme_merge=*/false);
                    DirectPlan& P = *P_ptr;
                    SobAlloc sa;
                    auto emit_prep = [&](uint32_t sk, int sl, int wait_s, int sig_s) {
                        const uint32_t t_off = sk * QT;
                        const DirectTpcTensor ts[] = {
                            t3d(S.q_abs, DType::BF16, 512, T, H),
                            t3d(S.q_rope, DType::BF16, 64, T, H),
                            t3d(sl_qf(sl), DType::BF16, 576, QT, H),
                        };
                        const uint32_t srfs[] = {0u, t_off};
                        sa.add_tpc(P, K.mla_q_concat, ts, srfs, (QT * H) >> 1, wait_s, sig_s);
                    };
                    auto emit_qk = [&](uint32_t /*sk*/, int sl, int wait_s, int sig_s) {
                        sa.add_mme(P, tmpl_qk, sl_qf(sl), lc_l.kv_cache, sl_sc(sl), wait_s, sig_s, {-1, int(kTagAddrKvCache), -1, -1});
                    };
                    auto emit_sm = [&](uint32_t sk, int sl, int wait_s, int sig_s) {
                        const uint32_t t_off = sk * QT;
                        const DirectTpcTensor ts[] = {
                            t3d(sl_sc(sl), DType::BF16, S_bkt, QT, H),
                            t1d(w.sinks, DType::F32, H),
                            t1d(pos_s, DType::I32, T),
                            t3d(sl_pr(sl), DType::BF16, S_bkt, QT, H),
                        };
                        const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 0u, 0u, S_bkt, 0u, t_off};
                        const int t_tags[] = {-1, int(kTagAddrSinks), -1, -1};
                        const int s_tags[] = {-1, -1, -1, int(kTagSrfSValid), -1, -1};
                        sa.add_tpc(P, K.pf_mla_softmax_sink, ts, srfs, QT * H, wait_s, sig_s, t_tags, s_tags);
                    };
                    auto emit_pv = [&](uint32_t /*sk*/, int sl, int wait_s, int sig_s) {
                        sa.add_mme(P, tmpl_pv, sl_pr(sl), lc_l.kv_c_fast, sl_ctx(sl), wait_s, sig_s,
                                   {-1, int(kTagAddrKvCFast), -1, -1});
                    };
                    auto emit_copy = [&](uint32_t sk, int sl, int wait_s, int sig_s) {
                        const uint32_t t_off = sk * QT;
                        const DirectTpcTensor ts[] = {
                            t3d(sl_ctx(sl), DType::BF16, 512, QT, H),
                            t3d(S.ctx_full, DType::BF16, 512, T, H),
                        };
                        const uint32_t srfs[] = {0u, t_off};
                        sa.add_tpc(P, K.ctx_transpose, ts, srfs, QT * H, wait_s, sig_s);
                    };
                    emit_pair_pingpong(sa, s0, s1, emit_prep, emit_qk, emit_sm, emit_pv, emit_copy);
                    P.prepare();
                    attn_vec->push_back(std::move(P_ptr));
                }
            }
        }
        for (auto& up : *attn_vec) {
            up->patch_addr(kTagAddrKvCache, lc_l.kv_cache);
            up->patch_addr(kTagAddrKvCFast, lc_l.kv_c_fast);
            up->patch_addr(kTagAddrSinks, w.sinks);
            out_plans.push_back(up.get());
        }
    } else {
        // Sparse > 2048 Prefill (shared across ALL 6 Sparse layers on card c!):
        //   Default (sparse_tile16): QT=16 Tile-Max Compressed Indexer (16x fewer topks + 16x less HBM gather + full M=512 MME!)
        //   Exact fallback (G2E_HY4_EXACT_SPARSE=1): per-token Top-511 + B=8 2-slot SRAM ping-pong.
        const uint32_t G_bkt = hy4_idx_g_key(g_valid);
        const bool use_tile16 = sparse_tile16 && (T >= 16u);
        const uint32_t QT_idx_sel = (use_tile16 && T >= 64u) ? 64u : ((T == 16u) ? 16u : 32u);
        const uint32_t idx_chunk_cap = (QT_idx_sel == 64u) ? 8192u : 16384u;
        if (sha.sp_sparse_idx_g != G_bkt) {
            sha.sp_sparse_idx.clear();
            sha.sp_sparse_idx_g = G_bkt;
        }
        if (sha.sp_sparse_idx.empty()) {
            const uint32_t QT_idx = QT_idx_sel;
            const std::string ipfx = mme_prefix(QT_idx);
            const uint32_t n_isub = T / QT_idx;
            const uint32_t chunk_cap = idx_chunk_cap;
            const uint32_t n_chunks = (G_bkt + chunk_cap - 1u) / chunk_cap;
            const uint64_t sb = S.attn_sram_base;
            auto sl_iraw = [&](uint32_t s) { return sb + uint64_t(s) * (16ull << 20); };

            if (use_tile16) {
                const uint32_t n_tiles = T / 16u;
                const uint32_t sub_tiles = QT_idx / 16u;
                struct IJob { uint32_t m, ci; };
                std::vector<IJob> jobs;
                jobs.reserve(size_t(n_isub) * n_chunks);
                for (uint32_t m = 0; m < n_isub; ++m)
                    for (uint32_t ci = 0; ci < n_chunks; ++ci)
                        jobs.push_back({m, ci});

                // 2-slot 16 MiB SRAM ping-pong across all (m, ci) jobs (<= 20 jobs/plan -> <= 480 TPC mons < 576!)
                for (size_t j0 = 0; j0 < jobs.size(); j0 += 20u) {
                    const size_t j1 = std::min(jobs.size(), j0 + 20u);
                    const size_t nj = j1 - j0;
                    auto P_ptr = make_hy4_plan(*rt[c], /*mme_merge=*/false);
                    DirectPlan& P = *P_ptr;
                    SobAlloc sa;
                    std::vector<int> s_isc(nj, -1), s_red(nj, -1);
                    for (size_t idx = 0; idx < nj; ++idx) {
                        s_isc[idx] = sa.alloc();
                        if (idx + 2u < nj) s_red[idx] = sa.alloc();
                    }
                    for (size_t idx = 0; idx < nj; ++idx) {
                        const auto& jb = jobs[j0 + idx];
                        const uint32_t t_off = jb.m * QT_idx;
                        const uint32_t ti_out = jb.m * sub_tiles;
                        const uint32_t g_off = jb.ci * chunk_cap;
                        const uint32_t chunk_g = std::min<uint32_t>(chunk_cap, G_bkt - g_off);
                        const uint64_t iq_sub  = S.idx_q + uint64_t(t_off) * 16ull * 128ull * 2ull;
                        const uint64_t iw_sub  = S.idx_iw_f32 + uint64_t(t_off) * 64ull * 4ull;
                        const uint64_t pos_sub = pos_s + uint64_t(t_off) * 4ull;
                        const uint64_t raw_addr = sl_iraw(uint32_t(idx & 1u));
                        const int w_mme = (idx >= 2u) ? s_red[idx - 2u] : -1;
                        sa.add_mme(P, mme.get(ipfx + "idx_sc_" + std::to_string(chunk_g)), iq_sub,
                                   lc_l.idx_k_cache + uint64_t(g_off) * 128ull * 2ull, raw_addr, w_mme, s_isc[idx],
                                   {-1, int(kTagAddrIdxKBase) + int(jb.ci), -1, -1});
                        const DirectTpcTensor ts[] = {
                            t3d(raw_addr, DType::F32, chunk_g, 16, QT_idx),
                            t3d(raw_addr, DType::BF16, chunk_g, 16, QT_idx),
                            t2d(iw_sub, DType::F32, 64, QT_idx),
                            t1d(pos_sub, DType::I32, QT_idx),
                            t2d(S.idx_g_sc, DType::I16, g_cap, n_tiles),
                        };
                        const uint32_t srfs[] = {g_off, 2u, ti_out};
                        sa.add_tpc(P, K.idx_score_reduce, ts, srfs, sub_tiles * (chunk_g >> 7), s_isc[idx], s_red[idx]);
                    }
                    P.prepare();
                    sha.sp_sparse_idx.push_back(std::move(P_ptr));
                }
                // 1-shot Top-K across ALL n_tiles <= 64 tiles (16x fewer topk runs -> ~0.045 ms!)
                {
                    auto P_ptr = make_hy4_plan(*rt[c]);
                    DirectPlan& P = *P_ptr;
                    SobAlloc sa;
                    const DirectTpcTensor ts[] = {
                        t2d(S.idx_g_sc, DType::I16, g_cap, n_tiles),
                        t1d(pos_s, DType::I32, T),
                        t2d(S.idx_sel, DType::I32, 2048, n_tiles),
                    };
                    const uint32_t srfs[] = {g_valid, 16u};
                    const int s_tags[] = {int(kTagSrfGValid), -1};
                    sa.add_tpc(P, K.idx_topk511, ts, srfs, n_tiles, -1, -1, {}, s_tags);
                    P.prepare();
                    sha.sp_sparse_idx.push_back(std::move(P_ptr));
                }
            } else {
            const uint32_t n_pairs  = (n_chunks + 1u) >> 1;
            const uint32_t isub_step = std::max<uint32_t>(1u, std::min<uint32_t>(n_isub, 24u / (n_chunks + 1u)));
            auto sl_gsc  = [&](uint32_t m) { return S.idx_g_sc + uint64_t(m & 1u) * 32ull * uint64_t(g_cap) * 2ull; };

            for (uint32_t s0 = 0; s0 < n_isub; s0 += isub_step) {
                const uint32_t s1 = std::min(n_isub, s0 + isub_step);
                const uint32_t M  = s1 - s0;
                auto P_ptr = make_hy4_plan(*rt[c], /*mme_merge=*/false);
                DirectPlan& P = *P_ptr;
                SobAlloc sa;
                if (n_chunks == 1u) {
                    std::vector<int> s_isc(M, -1), s_red(M, -1), s_tk(M, -1);
                    for (uint32_t m = 0; m < M; ++m) {
                        s_isc[m] = sa.alloc();
                        s_red[m] = sa.alloc();
                        if (m + 2u < M) s_tk[m] = sa.alloc();
                    }
                    for (uint32_t m = 0; m < M; ++m) {
                        const uint32_t k = s0 + m;
                        const uint32_t t_off = k * QT_idx;
                        const uint64_t iq_sub  = S.idx_q + uint64_t(t_off) * 16ull * 128ull * 2ull;
                        const uint64_t iw_sub  = S.idx_iw_f32 + uint64_t(t_off) * 64ull * 4ull;
                        const uint64_t pos_sub = pos_s + uint64_t(t_off) * 4ull;
                        const uint64_t sel_sub = S.idx_sel + uint64_t(t_off) * 2048ull * 4ull;
                        const uint64_t raw_addr = sl_iraw(m & 1u);
                        const uint64_t gsc_addr = sl_gsc(m);
                        const int w_mme = (m >= 2u) ? s_tk[m - 2u] : -1;
                        sa.add_mme(P, mme.get(ipfx + "idx_sc_" + std::to_string(G_bkt)), iq_sub,
                                   lc_l.idx_k_cache, raw_addr, w_mme, s_isc[m],
                                   {-1, int(kTagAddrIdxKBase), -1, -1});
                        {
                            const DirectTpcTensor ts[] = {
                                t3d(raw_addr, DType::F32, G_bkt, 16, QT_idx),
                                t3d(raw_addr, DType::BF16, G_bkt, 16, QT_idx),
                                t2d(iw_sub, DType::F32, 64, QT_idx),
                                t1d(pos_sub, DType::I32, QT_idx),
                                t2d(gsc_addr, DType::I16, g_cap, QT_idx),
                            };
                            const uint32_t srfs[] = {0u, 1u, 0u};
                            sa.add_tpc(P, K.idx_score_reduce, ts, srfs, QT_idx * (G_bkt >> 7), s_isc[m], s_red[m]);
                        }
                        {
                            const DirectTpcTensor ts[] = {
                                t2d(gsc_addr, DType::I16, g_cap, QT_idx),
                                t1d(pos_sub, DType::I32, QT_idx),
                                t2d(sel_sub, DType::I32, 2048, QT_idx),
                            };
                            const uint32_t srfs[] = {g_valid, 0u};
                            const int s_tags[] = {int(kTagSrfGValid), -1};
                            sa.add_tpc(P, K.idx_topk511, ts, srfs, QT_idx, s_red[m], s_tk[m], {}, s_tags);
                        }
                    }
                } else {
                    std::vector<int> s_isc(M * n_chunks, -1);
                    std::vector<int> s_pair(M * n_pairs, -1);
                    for (uint32_t i = 0; i < M * n_chunks; ++i) s_isc[i] = sa.alloc();
                    for (uint32_t i = 0; i < M * n_pairs; ++i)  s_pair[i] = sa.alloc();
                    for (uint32_t m = 0; m < M; ++m) {
                        const uint32_t k = s0 + m;
                        const uint32_t t_off = k * QT_idx;
                        const uint64_t iq_sub  = S.idx_q + uint64_t(t_off) * 16ull * 128ull * 2ull;
                        const uint64_t iw_sub  = S.idx_iw_f32 + uint64_t(t_off) * 64ull * 4ull;
                        const uint64_t pos_sub = pos_s + uint64_t(t_off) * 4ull;
                        const uint64_t sel_sub = S.idx_sel + uint64_t(t_off) * 2048ull * 4ull;
                        const uint64_t gsc_addr = sl_gsc(m);
                        for (uint32_t p = 0; p < n_pairs; ++p) {
                            const int w_pair = (p > 0u) ? s_pair[m * n_pairs + (p - 1u)]
                                                        : ((m > 0u) ? s_pair[(m - 1u) * n_pairs + (n_pairs - 1u)] : -1);
                            const int sig_pair = s_pair[m * n_pairs + p];
                            for (uint32_t sub = 0; sub < 2u; ++sub) {
                                const uint32_t ci = 2u * p + sub;
                                if (ci >= n_chunks) break;
                                const uint32_t g_off = ci * chunk_cap;
                                const uint32_t chunk_g = std::min<uint32_t>(chunk_cap, G_bkt - g_off);
                                const uint32_t j = m * n_chunks + ci;
                                const uint64_t raw_addr = sl_iraw(sub);
                                sa.add_mme(P, mme.get(ipfx + "idx_sc_" + std::to_string(chunk_g)), iq_sub,
                                           lc_l.idx_k_cache + uint64_t(g_off) * 128ull * 2ull, raw_addr,
                                           (sub == 0u) ? w_pair : -1, s_isc[j],
                                           {-1, int(kTagAddrIdxKBase) + int(ci), -1, -1});
                                const DirectTpcTensor ts[] = {
                                    t3d(raw_addr, DType::F32, chunk_g, 16, QT_idx),
                                    t3d(raw_addr, DType::BF16, chunk_g, 16, QT_idx),
                                    t2d(iw_sub, DType::F32, 64, QT_idx),
                                    t1d(pos_sub, DType::I32, QT_idx),
                                    t2d(gsc_addr, DType::I16, g_cap, QT_idx),
                                };
                                const uint32_t srfs[] = {g_off, 1u, 0u};
                                sa.add_tpc(P, K.idx_score_reduce, ts, srfs, QT_idx * (chunk_g >> 7), s_isc[j], sig_pair);
                            }
                        }
                        {
                            const DirectTpcTensor ts[] = {
                                t2d(gsc_addr, DType::I16, g_cap, QT_idx),
                                t1d(pos_sub, DType::I32, QT_idx),
                                t2d(sel_sub, DType::I32, 2048, QT_idx),
                            };
                            const uint32_t srfs[] = {g_valid, 0u};
                            const int s_tags[] = {int(kTagSrfGValid), -1};
                            const int sig_tk = (m + 2u < M) ? s_pair[(m + 1u) * n_pairs + (n_pairs - 1u)] : -1;
                            sa.add_tpc(P, K.idx_topk511, ts, srfs, QT_idx, s_pair[m * n_pairs + (n_pairs - 1u)], sig_tk, {}, s_tags);
                        }
                    }
                }
                P.prepare();
                sha.sp_sparse_idx.push_back(std::move(P_ptr));
            }
            }
        }
        if (sha.sp_sparse_part2.empty()) {
            const uint64_t sb = S.attn_sram_base;
            if (use_tile16) {
                // ULTRA-FAST QT=16 Quad-Tile 2-Group In-Place SRAM Ping-Pong + 1-Shot q_concat/ctx_copy!
                //   - 1-shot q_concat (swap_th=2 -> S.q_full_sp[576, 16, 32*n_tiles], 0.059 ms) -> 0 q_concat in loop!
                //   - 2 Quad-Slot-Groups in SRAM (18 MiB/group = 36 MiB total <= 46 MiB):
                //       0.00.. 9.00 MiB: kvf [2304, 512, 4] BF16 (1 gather launch for 4 tiles!)
                //       9.25..17.25 MiB: sc  [2048, 16, 128] BF16 (in-place 4H zero-spill softmax -> 1 launch for 4 tiles!)
                //   - pf16_sp_qk/pv read q_full_sp & write ctx_sp directly in HBM (0.000 ms penalty vs SRAM!) with mme_merge=true!
                //   - ALL 64 tiles (=16 quads) finish in ONLY 2 plans (down from 8 -> kills ~0.70 ms plan-drain overhead!)
                //   - 1-shot ctx_transpose (swap_th=2 -> S.ctx_full[512, T, 32], 0.050 ms) -> 0 ctx_copy in loop!
                const uint32_t n_tiles = T / 16u;
                const auto& tmpl_qk = mme.get("pf16_sp_qk_2048_bf");
                const auto& tmpl_pv = tmpl_pf16_pv_s576;
                const uint64_t kKvfStride = 2304ull * 512ull * 2ull;         // 2.25 MiB
                const uint64_t kScStride  = 2048ull * 16ull * 32ull * 2ull;  // 2.00 MiB
                const uint64_t kQfStride  = 576ull  * 16ull * 32ull * 2ull;  // 576 KiB
                const uint64_t kCtxStride = 512ull  * 16ull * 32ull * 2ull;  // 512 KiB
                auto sg_kvf = [&](int sg) { return sb + uint64_t(sg) * (18ull << 20); };
                auto sg_sc  = [&](int sg) { return sb + uint64_t(sg) * (18ull << 20) + (9472ull << 10); };

                // Plan 0: 1-shot tiled q_concat -> S.q_full_sp[576, 16, 32 * n_tiles]
                {
                    auto P_ptr = make_hy4_plan(*rt[c]);
                    DirectPlan& P = *P_ptr;
                    SobAlloc sa;
                    const DirectTpcTensor ts[] = {
                        t3d(S.q_abs, DType::BF16, 512, T, H),
                        t3d(S.q_rope, DType::BF16, 64, T, H),
                        t3d(S.q_full_sp, DType::BF16, 576, 16, H * n_tiles),
                    };
                    const uint32_t srfs[] = {2u, H};
                    sa.add_tpc(P, K.mla_q_concat, ts, srfs, (T * H) >> 1, -1, -1);
                    P.prepare();
                    sha.sp_sparse_part2.push_back(std::move(P_ptr));
                }

                // Plans 1..N: Quad-Tile 2-Group Ping-Pong (up to 8 quads = 32 tiles per plan!)
                const uint32_t n_quads = (n_tiles + 3u) >> 2;
                for (uint32_t q0 = 0; q0 < n_quads; q0 += 8u) {
                    const uint32_t q1 = std::min(n_quads, q0 + 8u);
                    const uint32_t nq = q1 - q0;
                    auto P_ptr = make_hy4_plan(*rt[c], /*mme_merge=*/true);
                    DirectPlan& P = *P_ptr;
                    SobAlloc sa;

                    auto q_nt = [&](uint32_t qi) { return std::min<uint32_t>(4u, n_tiles - qi * 4u); };
                    auto emit_g = [&](uint32_t qi, int sg, int wait_s, int sig_s) {
                        const uint32_t u_base = qi * 4u;
                        const uint32_t nt_q   = q_nt(qi);
                        const DirectTpcTensor tg[] = {
                            t2d(lc_l.kv_cache, DType::BF16, 2304, cap >> 2),
                            t2d(S.idx_sel, DType::I32, 2048, n_tiles),
                            t3d(sg_kvf(sg), DType::BF16, 2304, 512, nt_q),
                            t3d(sg_kvf(sg), DType::BF16, 2304, 512, nt_q),
                        };
                        const uint32_t srfs_g[] = {5u, 0u, 2048u, u_base};
                        const int t_tags[] = {int(kTagAddrKvCache), -1, -1, -1};
                        sa.add_tpc(P, K.mla_gather_kv, tg, srfs_g, nt_q * 512u, wait_s, sig_s, t_tags);
                    };
                    auto emit_qk = [&](uint32_t qi, int sg, int wait_s, int sig_s) {
                        const uint32_t u_base = qi * 4u;
                        const uint32_t nt_q   = q_nt(qi);
                        for (uint32_t k = 0; k < nt_q; ++k) {
                            sa.add_mme(P, tmpl_qk,
                                       S.q_full_sp + uint64_t(u_base + k) * kQfStride,
                                       sg_kvf(sg)  + uint64_t(k) * kKvfStride,
                                       sg_sc(sg)   + uint64_t(k) * kScStride,
                                       (k == 0u) ? wait_s : -1,
                                       (k + 1u == nt_q) ? sig_s : -1);
                        }
                    };
                    auto emit_sm = [&](uint32_t qi, int sg, int wait_s, int sig_s) {
                        const uint32_t u_base = qi * 4u;
                        const uint32_t nt_q   = q_nt(qi);
                        const DirectTpcTensor ts[] = {
                            t3d(sg_sc(sg), DType::BF16, 2048, 16, nt_q * H),
                            t1d(w.sinks, DType::F32, H),
                            t1d(pos_s, DType::I32, T),
                            t3d(sg_sc(sg), DType::BF16, 2048, 16, nt_q * H),
                        };
                        const uint32_t srfs[] = {hy4_f32_bits(0.0625f), u_base * 16u};
                        const int t_tags[] = {-1, int(kTagAddrSinks), -1, -1};
                        sa.add_tpc(P, K.pf_spa_softmax, ts, srfs, nt_q * 16u * 8u, wait_s, sig_s, t_tags);
                    };
                    auto emit_pv = [&](uint32_t qi, int sg, int wait_s, int sig_s) {
                        const uint32_t u_base = qi * 4u;
                        const uint32_t nt_q   = q_nt(qi);
                        for (uint32_t k = 0; k < nt_q; ++k) {
                            sa.add_mme(P, tmpl_pv,
                                       sg_sc(sg)  + uint64_t(k) * kScStride,
                                       sg_kvf(sg) + uint64_t(k) * kKvfStride,
                                       S.ctx_sp   + uint64_t(u_base + k) * kCtxStride,
                                       (k == 0u) ? wait_s : -1,
                                       (k + 1u == nt_q) ? sig_s : -1);
                        }
                    };

                    std::vector<int> s_g(nq, -1), s_qk(nq, -1), s_sm(nq, -1), s_pv(nq, -1);
                    for (uint32_t k = 0; k < nq; ++k) {
                        s_g[k]  = sa.alloc();
                        s_qk[k] = sa.alloc();
                        s_sm[k] = sa.alloc();
                        if (k + 2u < nq) s_pv[k] = sa.alloc();
                    }
                    emit_g (q0, 0, -1, s_g[0]);
                    emit_qk(q0, 0, s_g[0], s_qk[0]);
                    if (nq >= 2u) {
                        emit_g (q0 + 1u, 1, -1, s_g[1]);
                        emit_qk(q0 + 1u, 1, s_g[1], s_qk[1]);
                    }
                    for (uint32_t p = 0; p < nq; p += 2u) {
                        const uint32_t a = q0 + p;
                        const uint32_t b = a + 1u;
                        emit_sm(a, 0, s_qk[p], s_sm[p]);
                        emit_pv(a, 0, s_sm[p], s_pv[p]);
                        if (p + 1u < nq) {
                            emit_sm(b, 1, s_qk[p + 1u], s_sm[p + 1u]);
                            emit_pv(b, 1, s_sm[p + 1u], s_pv[p + 1u]);
                        }
                        if (p + 2u < nq) {
                            emit_g (a + 2u, 0, s_pv[p], s_g[p + 2u]);
                            emit_qk(a + 2u, 0, s_g[p + 2u], s_qk[p + 2u]);
                        }
                        if (p + 3u < nq) {
                            emit_g (b + 2u, 1, s_pv[p + 1u], s_g[p + 3u]);
                            emit_qk(b + 2u, 1, s_g[p + 3u], s_qk[p + 3u]);
                        }
                    }
                    P.prepare();
                    sha.sp_sparse_part2.push_back(std::move(P_ptr));
                }

                // Final plan: 1-shot tiled ctx_transpose -> S.ctx_full[512, T, 32]
                {
                    auto P_ptr = make_hy4_plan(*rt[c]);
                    DirectPlan& P = *P_ptr;
                    SobAlloc sa;
                    const DirectTpcTensor ts[] = {
                        t3d(S.ctx_sp, DType::BF16, 512, 16, H * n_tiles),
                        t3d(S.ctx_full, DType::BF16, 512, T, H),
                    };
                    const uint32_t srfs[] = {2u, H};
                    sa.add_tpc(P, K.ctx_transpose, ts, srfs, T * H, -1, -1);
                    P.prepare();
                    sha.sp_sparse_part2.push_back(std::move(P_ptr));
                }
            } else {
            const uint32_t n_b8 = T / 8u;
            const auto& tmpl_qk = mme.get("pf8b_sp_qk_2048_bf");
            const auto& tmpl_pv = tmpl_pf8b_pv_s576;
            auto sl_kvf = [&](int s) { return sb + uint64_t(s) * (20ull << 20) + 0ull; };
            auto sl_sc  = [&](int s) { return sb + uint64_t(s) * (20ull << 20) + (18ull << 20); };
            auto sl_pr  = [&](int s) { return sb + uint64_t(s) * (20ull << 20) + (19ull << 20); };

            {
                auto P_ptr = make_hy4_plan(*rt[c]);
                DirectPlan& P = *P_ptr;
                SobAlloc sa;
                const DirectTpcTensor ts[] = {
                    t3d(S.q_abs, DType::BF16, 512, T, H),
                    t3d(S.q_rope, DType::BF16, 64, T, H),
                    t3d(S.q_full_sp, DType::BF16, 576, H, T),
                };
                const uint32_t srfs[] = {1u, 0u};
                sa.add_tpc(P, K.mla_q_concat, ts, srfs, (T * H) >> 1, -1, -1);
                P.prepare();
                sha.sp_sparse_part2.push_back(std::move(P_ptr));
            }

            for (uint32_t b0 = 0; b0 < n_b8; b0 += 16u) {
                const uint32_t b1 = std::min(n_b8, b0 + 16u);
                auto P_ptr = make_hy4_plan(*rt[c]);
                DirectPlan& P = *P_ptr;
                SobAlloc sa;
                auto emit_prep = [&](uint32_t bi, int sl, int wait_s, int sig_s) {
                    const uint32_t t_off = bi * 8u;
                    const DirectTpcTensor ts[] = {
                        t2d(lc_l.kv_cache, DType::BF16, 2304, cap >> 2),
                        t2d(S.idx_sel, DType::I32, 2048, T),
                        t3d(sl_kvf(sl), DType::BF16, 2304, 512, 8),
                        t3d(sl_kvf(sl), DType::BF16, 2304, 512, 8),
                    };
                    const uint32_t srfs[] = {4u, 0u, 2048u, t_off};
                    const int t_tags[] = {int(kTagAddrKvCache), -1, -1, -1};
                    sa.add_tpc(P, K.mla_gather_kv, ts, srfs, 512u * 8u, wait_s, sig_s, t_tags);
                };
                auto emit_qk = [&](uint32_t bi, int sl, int wait_s, int sig_s) {
                    const uint64_t qf_addr = S.q_full_sp + uint64_t(bi) * 8ull * 32ull * 576ull * 2ull;
                    sa.add_mme(P, tmpl_qk, qf_addr, sl_kvf(sl), sl_sc(sl), wait_s, sig_s);
                };
                auto emit_sm = [&](uint32_t bi, int sl, int wait_s, int sig_s) {
                    const uint32_t t_off = bi * 8u;
                    const DirectTpcTensor ts[] = {
                        t3d(sl_sc(sl), DType::BF16, 2048, H, 8),
                        t1d(w.sinks, DType::F32, H),
                        t1d(pos_s, DType::I32, T),
                        t3d(sl_pr(sl), DType::BF16, 2048, H, 8),
                    };
                    const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 3u, 0u, 2048u, 1u, t_off};
                    const int t_tags[] = {-1, int(kTagAddrSinks), -1, -1};
                    sa.add_tpc(P, K.pf_mla_softmax_sink, ts, srfs, 8u * H, wait_s, sig_s, t_tags);
                };
                auto emit_pv = [&](uint32_t bi, int sl, int wait_s, int sig_s) {
                    const uint64_t ctx_addr = S.ctx_sp + uint64_t(bi) * 8ull * 32ull * 512ull * 2ull;
                    sa.add_mme(P, tmpl_pv, sl_pr(sl), sl_kvf(sl), ctx_addr, wait_s, sig_s);
                };
                const uint32_t nt = b1 - b0;
                std::vector<int> s_prep(nt, -1), s_qk(nt, -1), s_sm(nt, -1), s_pv(nt, -1);
                for (uint32_t k = 0; k < nt; ++k) {
                    s_prep[k] = sa.alloc();
                    s_qk[k]   = sa.alloc();
                    s_sm[k]   = sa.alloc();
                    if (k + 2u < nt) s_pv[k] = sa.alloc();
                }
                emit_prep(b0, 0, -1, s_prep[0]);
                emit_qk  (b0, 0, s_prep[0], s_qk[0]);
                if (nt >= 2u) {
                    emit_prep(b0 + 1u, 1, -1, s_prep[1]);
                    emit_qk  (b0 + 1u, 1, s_prep[1], s_qk[1]);
                }
                for (uint32_t p = 0; p < nt; p += 2u) {
                    const uint32_t a = b0 + p;
                    const uint32_t b = a + 1u;
                    emit_sm(a, 0, s_qk[p], s_sm[p]);
                    emit_pv(a, 0, s_sm[p], s_pv[p]);
                    if (p + 1u < nt) {
                        emit_sm(b, 1, s_qk[p + 1u], s_sm[p + 1u]);
                        emit_pv(b, 1, s_sm[p + 1u], s_pv[p + 1u]);
                    }
                    if (p + 2u < nt) {
                        emit_prep(a + 2u, 0, s_pv[p], s_prep[p + 2u]);
                        emit_qk  (a + 2u, 0, s_prep[p + 2u], s_qk[p + 2u]);
                    }
                    if (p + 3u < nt) {
                        emit_prep(b + 2u, 1, s_pv[p + 1u], s_prep[p + 3u]);
                        emit_qk  (b + 2u, 1, s_prep[p + 3u], s_qk[p + 3u]);
                    }
                }
                P.prepare();
                sha.sp_sparse_part2.push_back(std::move(P_ptr));
            }

            {
                auto P_ptr = make_hy4_plan(*rt[c]);
                DirectPlan& P = *P_ptr;
                SobAlloc sa;
                const DirectTpcTensor ts[] = {
                    t3d(S.ctx_sp, DType::BF16, 512, H, T),
                    t3d(S.ctx_full, DType::BF16, 512, T, H),
                };
                const uint32_t srfs[] = {1u, 0u};
                sa.add_tpc(P, K.ctx_transpose, ts, srfs, T * H, -1, -1);
                P.prepare();
                sha.sp_sparse_part2.push_back(std::move(P_ptr));
            }
            }
        }
        for (auto& up : sha.sp_sparse_idx) {
            uint32_t ci = 0;
            for (uint32_t g_off = 0; g_off < G_bkt; g_off += idx_chunk_cap, ++ci) {
                up->patch_addr(int(kTagAddrIdxKBase) + int(ci), lc_l.idx_k_cache + uint64_t(g_off) * 128ull * 2ull);
            }
            out_plans.push_back(up.get());
        }
        for (auto& up : sha.sp_sparse_part2) {
            up->patch_addr(kTagAddrKvCache, lc_l.kv_cache);
            up->patch_addr(kTagAddrSinks, w.sinks);
            out_plans.push_back(up.get());
        }
    }

    // 3. a_post_s[strip_idx] (v_out -> gate_o -> o_proj -> attn_hc_post -> ffn_hc_pre -> Dense FFN OR MoE Router+Sh)
    if (!lp.a_post_s[strip_idx]) {
        lp.a_post_s[strip_idx] = make_hy4_plan(*rt[c], /*mme_merge=*/w.is_moe);
        SobAlloc sa;
        emit_post_attn_and_ffn(*this, *lp.a_post_s[strip_idx], sa, l, T, -1, /*is_prefill_moe=*/w.is_moe, tok_off);
        lp.a_post_s[strip_idx]->prepare();
    }
    out_plans.push_back(lp.a_post_s[strip_idx].get());
}

DirectPlan* Hy4Flash::Impl::get_or_build_pf_layer_b(uint32_t l, uint32_t T, bool use_4g) {
    auto& vec = pf_plans[T];
    if (vec.empty()) vec.resize(cfg.num_layers);
    auto& lp = vec[l];
    auto& target = use_4g ? lp.moe_b_4g : lp.moe_b;
    if (target) return target.get();

    const auto& w = lw[l];
    const int c = w.card;
    const auto& S = scr[c];
    const auto& K = tpc[c];
    const bool write_pp_i8 = (l == split - 1u) && !pp_bf16;

    target = make_hy4_plan(*rt[c]);
    DirectPlan& P = *target;
    SobAlloc sa;

    const uint32_t r_dim    = (T <= 8u) ? Hy4CardScratch::kDecMaxR : Hy4CardScratch::kMaxR;
    const uint64_t lat_f8_b = (T <= 8u) ? S.dec_pf_lat_f8 : S.pf_lat_f8;
    const uint64_t gu_raw_b = (T <= 8u) ? S.dec_pf_gu_raw : S.pf_gu_raw;
    const uint64_t act_f8_b = (T <= 8u) ? S.dec_pf_act_f8 : S.pf_act_f8;
    const uint64_t y_raw_b  = (T <= 8u) ? S.dec_pf_y_raw  : S.pf_y_raw;

    const DirectTpcTensor ts_gath[] = {
        t2d(S.moe_lat_f8, DType::F8, 1536, T),
        t2d(S.moe_lat_sc, DType::F32, 64, T),
        t2d(S.pf_tok_rows, DType::I32, 16, T),
        t1d(S.pf_exp_off, DType::I32, 1040),
        t2d(lat_f8_b, DType::F8, 1536, r_dim),
        t2d(S.pf_lat_sc, DType::F32, 64, r_dim),
    };
    const DirectTpcTensor ts_swi[] = {
        t2d(gu_raw_b, DType::BF16, 3072, r_dim),
        t2d(S.pf_lat_sc, DType::F32, 64, r_dim),
        t2d(w.w1_sc_bf, DType::BF16, 3072, 512),
        t1d(S.pf_exp_off, DType::I32, 1040),
        t2d(act_f8_b, DType::F8, 1536, r_dim),
        t2d(S.pf_act_sc, DType::F32, 64, r_dim),
    };
    const DirectTpcTensor ts_scat[] = {
        t2d(y_raw_b, DType::BF16, 1536, r_dim),
        t2d(S.pf_act_sc, DType::F32, 64, r_dim),
        t2d(w.w2_sc_bf, DType::BF16, 1536, 512),
        t2d(S.pf_tok_rows, DType::I32, 16, T),
        t2d(S.moe_idx, DType::I32, 16, T),
        t2d(S.moe_rw, DType::F32, 64, T),
        t2d(S.moe_lat_out, DType::BF16, 1536, T),
    };

    // Run Shared Expert (sh_gu || gather, sh_swiglu || W1, sh_dn || scatter_add) overlapped inside pb(l) for ALL T!
    const bool run_sh_here = true;
    const std::string pfx = mme_prefix(T);
    const DirectTpcTensor ts_shsw[] = {
        t2d(S.sh_gu, DType::BF16, 3072, T),
        t2d(S.sh_act, DType::BF16, 1536, T),
    };
    const uint32_t scat_grid = (T >= 24u) ? T : (T * 12u);
    auto emit_sh_gu = [&](int wait_s, int sig_s) {
        if (T == 4096u) {
            const auto& tm = mme.get("pf2048_sh_gu");
            sa.add_mme(P, tm, S.ffn_h_bf16, w.sh_gu, S.sh_gu, wait_s, sig_s);
            sa.add_mme(P, tm, S.ffn_h_bf16 + 2048ull * 3072ull * 2ull, w.sh_gu,
                       S.sh_gu + 2048ull * 3072ull * 2ull, -1, sig_s);
        } else {
            sa.add_mme(P, mme.get(pfx + "sh_gu"), S.ffn_h_bf16, w.sh_gu, S.sh_gu, wait_s, sig_s);
        }
    };
    auto emit_sh_dn = [&](int wait_s, int sig_s) {
        if (T == 4096u) {
            const auto& tm = mme.get("pf2048_sh_dn");
            sa.add_mme(P, tm, S.sh_act, w.sh_dn, S.sh_out, wait_s, sig_s);
            sa.add_mme(P, tm, S.sh_act + 2048ull * 1536ull * 2ull, w.sh_dn,
                       S.sh_out + 2048ull * 3072ull * 2ull, -1, sig_s);
        } else {
            sa.add_mme(P, mme.get(pfx + "sh_dn"), S.sh_act, w.sh_dn, S.sh_out, wait_s, sig_s);
        }
    };

    int s_scat = -1;
    int s_post = -1;
    if (!use_4g) {
        // 2-stage fallback (small T / single-expert edge case)
        // Fixed SOBs: gath=0, w1=1 (dyn 0), swi=2, w2=3 (dyn 1), scat=4, post=5; optional shgu=6!
        // Strictly monotonic wait chains on BOTH engines:
        //   MME waits: s_gath < s_swi < s_scat (sh_dn needs NO wait: sh_swiglu < pf_swiglu -> s_swi -> W2 -> sh_dn!)
        //   TPC waits: s_shgu < s_w1 < s_w2 < s_post (sh_dn + moe_post both signal s_post!)
        const int s_gath = sa.alloc();  // 0
        const int s_w1   = sa.alloc();  // 1
        const int s_swi  = sa.alloc();  // 2
        const int s_w2   = sa.alloc();  // 3
        s_scat           = sa.alloc();  // 4
        s_post           = sa.alloc();  // 5
        const int s_shgu = run_sh_here ? sa.alloc() : -1;

        // Overlap sh_gu (MME) behind gather (TPC)!
        if (run_sh_here) emit_sh_gu(-1, s_shgu);
        const uint32_t srf_g[] = {0xFFFFFFFFu};
        sa.add_tpc(P, K.pf_moe_gather_q8, ts_gath, srf_g, 24u, -1, s_gath);

        P.add_dyn_mme(dyn_moe[c].get(), 0u, s_gath, s_w1);

        // Overlap sh_swiglu (TPC) behind W1 (MME)!
        if (run_sh_here) sa.add_tpc(P, K.swiglu, ts_shsw, {}, T * 12u, s_shgu, -1);
        P.set_next_dyn_wait(0);
        const uint32_t srf_s[] = {hy4_f32_bits(cfg.swiglu_limit), 0xFFFFFFFFu};
        sa.add_tpc(P, K.pf_moe_swiglu_q8, ts_swi, srf_s, 24u, s_w1, s_swi);

        P.add_dyn_mme(dyn_moe[c].get(), 1u, s_swi, s_w2);

        // Overlap sh_dn (MME) behind scatter_add (TPC); signals s_post alongside moe_post!
        if (run_sh_here) emit_sh_dn(-1, s_post);
        P.set_next_dyn_wait(1);
        sa.add_tpc(P, K.pf_moe_scatter_add, ts_scat, {}, scat_grid, s_w2, s_scat);
    } else {
        // True 4-Group MME||TPC Pipelined MoE (overlaps W1[0..3], SwiGLU[0..3], W2[0..2], AND shared expert for ALL T!):
        //   Fixed SOB map: g[0..3]=0..3, w1[0..3]=4..7, sw[0..3]=8..11, w2[0..3]=12..15, scat=16, post=17; optional shgu=18!
        const int s_g[4]  = {sa.alloc(), sa.alloc(), sa.alloc(), sa.alloc()};  // 0..3
        const int s_w1[4] = {sa.alloc(), sa.alloc(), sa.alloc(), sa.alloc()};  // 4..7
        const int s_sw[4] = {sa.alloc(), sa.alloc(), sa.alloc(), sa.alloc()};  // 8..11
        const int s_w2[4] = {sa.alloc(), sa.alloc(), sa.alloc(), sa.alloc()};  // 12..15
        s_scat            = sa.alloc();  // 16
        s_post            = sa.alloc();  // 17
        const int s_shgu  = run_sh_here ? sa.alloc() : -1;

        // Overlap sh_gu (MME) behind gather[0..3] (TPC)!
        if (run_sh_here) emit_sh_gu(-1, s_shgu);

        // TPC FIFO 1..4: gather(0..3) -> s_g[0..3]
        for (uint32_t g = 0; g < 4u; ++g) {
            const uint32_t srf_g[] = {g};
            sa.add_tpc(P, K.pf_moe_gather_q8, ts_gath, srf_g, 24u, -1, s_g[g]);
        }
        // MME FIFO 1..4: W1(0..3) wait s_g[0..3] -> sig s_w1[0..3] (dyn stages 2..5)
        for (uint32_t g = 0; g < 4u; ++g) {
            P.add_dyn_mme(dyn_moe[c].get(), 2u + g, s_g[g], s_w1[g]);
        }
        // Overlap sh_swiglu (TPC) behind W1[0..3] (MME) before pf_moe_swiglu_q8[0]!
        if (run_sh_here) sa.add_tpc(P, K.swiglu, ts_shsw, {}, T * 12u, s_shgu, -1);

        // TPC FIFO 5..8: SwiGLU(0..3) wait s_w1[0..3] (dyn waits 0..3) -> sig s_sw[0..3]
        for (uint32_t g = 0; g < 4u; ++g) {
            P.set_next_dyn_wait(int(g));
            const uint32_t srf_s[] = {hy4_f32_bits(cfg.swiglu_limit), g};
            sa.add_tpc(P, K.pf_moe_swiglu_q8, ts_swi, srf_s, 24u, s_w1[g], s_sw[g]);
        }
        // MME FIFO 5..8: W2(0..3) wait s_sw[0..3] -> sig s_w2[0..3] (dyn stages 6..9; MME FIFO guarantees W2[0..2] done before W2[3]!)
        for (uint32_t g = 0; g < 4u; ++g) {
            P.add_dyn_mme(dyn_moe[c].get(), 6u + g, s_sw[g], s_w2[g]);
        }
        // Overlap sh_dn (MME) behind scatter_add (TPC); signals s_post alongside moe_post!
        if (run_sh_here) emit_sh_dn(-1, s_post);

        // TPC FIFO 9: scatter_add wait s_w2[3] (dyn wait 4) -> s_scat
        P.set_next_dyn_wait(4);
        sa.add_tpc(P, K.pf_moe_scatter_add, ts_scat, {}, scat_grid, s_w2[3], s_scat);
    }

    // Post-MoE MME -> FFN Post-Norm + routed+shared add + 4-stream iHC residual update (+ optional PP-2 INT8 pack!)
    sa.add_mme(P, mme.get(pfx + "moe_post"), S.moe_lat_out, w.post_proj, S.moe_out, s_scat, s_post);

    {
        const DirectTpcTensor ts[] = {
            t2d(S.moe_out, DType::BF16, 3072, T),
            t2d(S.sh_out, DType::BF16, 3072, T),
            t2d(S.h_xsc, DType::F32, 64, T),
            t1d(S.h_xsc, DType::F32, 3072),
            t1d(w.post_ffn_norm, DType::BF16, 3072),
            t2d(S.post_hc, DType::F32, 64, T),
            t2d(S.x_cur, DType::BF16, 12288, T),
            t2d(S.x_cur, DType::BF16, 12288, T),
            t2d(S.pp_i8, DType::I8, 12288, T),
            t2d(S.pp_sc, DType::F32, 64, T),
        };
        const uint32_t srfs[] = {hy4_f32_bits(cfg.rms_norm_eps), 0u, 1u, write_pp_i8 ? 1u : 0u};
        sa.add_tpc(P, K.hc_post_norm, ts, srfs, T, s_post, -1);
    }

    P.prepare();
    return target.get();
}

// ========================= Unified Multi-Slot & Mixed P+D MicroBatch Plans =========================

DirectPlan* Hy4Flash::Impl::get_or_build_mb_pre(uint32_t l, uint32_t T_pad) {
    auto& vec = mb_plans[T_pad];
    if (vec.empty()) vec.resize(cfg.num_layers);
    auto& slot = vec[l].mb_pre;
    if (slot) return slot.get();

    const auto& w = lw[l];
    const int c = w.card;
    const auto& S = scr[c];
    const auto& K = tpc[c];
    const std::string pfx = mme_prefix(T_pad);
    const std::string apfx = w.is_swa ? "sw_" : "sp_";
    const std::string dt_sfx = w.attn_fp8 ? "_f8" : "_bf16";
    const uint32_t H = w.heads;
    const uint64_t cos_hi = w.is_swa ? S.cos_hi_sw : S.cos_hi_sp;
    const uint64_t sin_hi = w.is_swa ? S.sin_hi_sw : S.sin_hi_sp;

    slot = make_hy4_plan(*rt[c]);
    DirectPlan& P = *slot;
    SobAlloc sa;

    int wait_x = -1;
    if (w.has_engram) {
        const int s_ep = sa.alloc();
        sa.add_mme(P, mme.get(pfx + "eng_kv"), S.eng_emb[w.engram_slot], w.eng_kv_w, S.eng_proj, -1, s_ep);
        const int s_ea = sa.alloc();
        const DirectTpcTensor et[] = {
            t2d(S.x_cur, DType::BF16, 12288, T_pad),
            t2d(S.eng_proj, DType::BF16, 15360, T_pad),
            t1d(w.eng_kv_b, DType::BF16, 15360),
            t1d(w.eng_norm_k, DType::BF16, 12288),
            t1d(w.eng_norm_q, DType::BF16, 12288),
            t1d(w.eng_pre_gamma, DType::BF16, 3072),
            t1d(w.eng_hc_scales, DType::BF16, 12288),
            t1d(S.ple_mask, DType::I32, T_pad),
        };
        sa.add_tpc(P, K.engram_apply, et, {}, T_pad, s_ep, s_ea);
        wait_x = s_ea;
    }

    const int s_hcd = sa.alloc();
    sa.add_mme(P, mme.get(pfx + "hc_proj"), S.x_cur, w.attn_hc_fn, S.hc_dots, wait_x, s_hcd);
    const int s_hpre = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t2d(S.x_cur, DType::BF16, 12288, T_pad),
            t2d(S.hc_dots, DType::F32, 16, T_pad),
            t1d(w.attn_hc_base, DType::F32, 8),
            t1d(w.attn_hc_sc, DType::F32, 2),
            t1d(w.in_norm, DType::BF16, 3072),
            t2d(S.post_hc, DType::F32, 64, T_pad),
            t2d(S.h_bf16, DType::BF16, 3072, T_pad),
            t2d(S.h_f8, DType::F8, 3072, T_pad),
            t2d(S.h_xsc, DType::F32, 64, T_pad),
            t2d(S.h_f32, DType::F32, 3072, T_pad),
        };
        const uint32_t srfs[] = {
            hy4_f32_bits(cfg.rms_norm_eps), hy4_f32_bits(cfg.hc_eps), hy4_f32_bits(cfg.hc_mag),
            w.attn_fp8 ? 1u : 0u, 0u
        };
        sa.add_tpc(P, K.hc_pre_norm, ts, srfs, T_pad, s_hcd, s_hpre);
    }

    const int s_qa = sa.alloc();
    sa.add_mme(P, mme.get(pfx + "q_a"), S.h_bf16, w.q_a, S.q_a_out, s_hpre, s_qa);
    sa.add_mme(P, mme.get(pfx + "kv_a"), S.h_bf16, w.kv_a, S.kv_raw, -1, -1);
    sa.add_mme(P, mme.get(pfx + apfx + "gate" + dt_sfx), w.attn_fp8 ? S.h_f8 : S.h_bf16, w.gate, S.gate_raw, -1, -1);
    if (!w.is_swa) {
        sa.add_mme(P, mme.get(pfx + "idx_wk"), S.h_bf16, w.idx_wk, S.idx_tk_raw, -1, -1);
        sa.add_mme(P, mme.get(pfx + "idx_wp"), S.h_bf16, w.idx_w_proj, S.idx_iw_bf16, -1, -1);
    }

    const int s_qan = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t2d(S.q_a_out, DType::BF16, 1024, T_pad),
            t1d(w.q_a_norm, DType::BF16, 1024),
            t2d(S.q_resid_bf16, DType::BF16, 1024, T_pad),
            t2d(S.q_resid_f8, DType::F8, 1024, T_pad),
            t2d(S.q_resid_xsc, DType::F32, 64, T_pad),
        };
        const uint32_t srfs[] = {hy4_f32_bits(cfg.rms_norm_eps), w.attn_fp8 ? (w.is_swa ? 2u : 1u) : 0u};
        sa.add_tpc(P, K.norm_q8, ts, srfs, T_pad, s_qa, s_qan);
    }

    const int s_qb = sa.alloc();
    sa.add_mme(P, mme.get(pfx + apfx + "qb" + dt_sfx), w.attn_fp8 ? S.q_resid_f8 : S.q_resid_bf16,
               w.q_b, S.q_raw, s_qan, s_qb);
    int s_iwq = -1;
    if (!w.is_swa) {
        s_iwq = sa.alloc();
        sa.add_mme(P, mme.get(pfx + "idx_wq"), S.q_resid_bf16, w.idx_wq_b, S.idx_q, -1, s_iwq);
    }

    const int s_qp = sa.alloc();
    {
        const bool pair_t = ((T_pad & 1u) == 0u);
        const uint32_t t_out = (pair_t && T_pad >= 64u) ? 1u : 0u;
        const DirectTpcTensor ts[] = {
            t2d(S.q_raw, DType::BF16, H * 256u, T_pad),
            t2d(S.q_resid_xsc, DType::F32, 64, T_pad),
            t1d(w.attn_fp8 ? w.q_b_sc : S.q_resid_xsc, DType::F32, H * 256u),
            t2d(cos_hi, DType::F32, 64, T_pad),
            t2d(sin_hi, DType::F32, 64, T_pad),
            pair_t ? t3d(S.q_nope, DType::BF16, 384, T_pad >> 1, H) : t3d(S.q_nope, DType::BF16, 192, T_pad, H),
            pair_t ? t3d(S.q_rope, DType::BF16, 128, T_pad >> 1, H) : t3d(S.q_rope, DType::BF16, 64, T_pad, H),
        };
        const uint32_t srfs[] = {w.attn_fp8 ? 1u : 0u, t_out};
        sa.add_tpc(P, K.mla_q_prep, ts, srfs, t_out ? (T_pad >> 1) : ((T_pad * H) >> 1), s_qb, s_qp);
    }
    sa.add_mme(P, mme.get(pfx + apfx + "qabs"), S.q_nope, w.w_uk, S.q_abs, s_qp, -1);

    if (!w.is_swa) {
        const DirectTpcTensor ts[] = {
            t3d(S.idx_q, DType::BF16, 128, 16, T_pad),
            t2d(S.idx_iw_bf16, DType::BF16, 16, T_pad),
            t2d(cos_hi, DType::F32, 64, T_pad),
            t2d(sin_hi, DType::F32, 64, T_pad),
            t2d(S.idx_iw_f32, DType::F32, 64, T_pad),
        };
        sa.add_tpc(P, K.idx_q_rope, ts, {}, T_pad * 16u, s_iwq, -1);
    }

    P.prepare();
    return slot.get();
}

DirectPlan* Hy4Flash::Impl::get_or_build_mb_post(uint32_t l, uint32_t T_pad) {
    auto& vec = mb_plans[T_pad];
    if (vec.empty()) vec.resize(cfg.num_layers);
    auto& slot = vec[l].mb_post;
    if (slot) return slot.get();

    const auto& w = lw[l];
    slot = make_hy4_plan(*rt[w.card]);
    SobAlloc sa;
    emit_post_attn_and_ffn(*this, *slot, sa, l, T_pad, -1, /*is_prefill_moe=*/w.is_moe, /*tok_off=*/0u);
    slot->prepare();
    return slot.get();
}

DirectPlan* Hy4Flash::Impl::get_or_build_mb_commit(int card, bool is_swa, uint32_t C_bkt, uint32_t inst) {
    auto& cmap = is_swa ? mb_commit_swa[card] : mb_commit_sp[card];
    auto& slot = cmap[(C_bkt << 2) | (inst & 3u)];
    if (slot) return slot.get();

    const auto& S = scr[card];
    const auto& K = tpc[card];
    const uint32_t kv_cap = is_swa ? 2048u : cap;
    slot = make_hy4_plan(*rt[card]);
    DirectPlan& P = *slot;
    SobAlloc sa;

    // 1. mla_kv_commit for slice [0 .. n_tok - 1]
    {
        const DirectTpcTensor ts[] = {
            t2d(S.kv_raw, DType::BF16, 576, C_bkt),
            t1d(S.h_bf16, DType::BF16, 512),  // patched via kTagAddrW_KvANorm
            t2d(is_swa ? S.cos_lo_sw : S.cos_lo_sp, DType::F32, 64, C_bkt),
            t2d(is_swa ? S.sin_lo_sw : S.sin_lo_sp, DType::F32, 64, C_bkt),
            t1d(S.pos, DType::I32, C_bkt),
            t2d(S.x_cur, DType::BF16, 576, kv_cap),
            t2d(S.x_cur, DType::BF16, 512, 2048u),
        };
        const uint32_t srfs[] = {hy4_f32_bits(cfg.rms_norm_eps), is_swa ? 1u : 0u, C_bkt};
        const int t_tags[] = {
            int(kTagAddrSliceKvRaw), int(kTagAddrW_KvANorm), int(kTagAddrSliceCosLo),
            int(kTagAddrSliceSinLo), int(kTagAddrSlicePos), int(kTagAddrKvCache), int(kTagAddrKvCFast)
        };
        const int s_tags[] = {-1, -1, int(kTagSrfNTok)};
        sa.add_tpc(P, K.mla_kv_commit, ts, srfs, (C_bkt + 1u) >> 1, -1, -1, t_tags, s_tags);
    }

    // 2. Sparse only: idx_tk_prep -> s_tkp -> idx_k_pool
    if (!is_swa) {
        const uint32_t s_max = C_bkt + 4u;
        const uint32_t g_max = (s_max >> 2) + 1u;
        const int s_tkp = sa.alloc();
        {
            const DirectTpcTensor ts[] = {
                t2d(S.idx_tk_raw, DType::BF16, 128, C_bkt),
                t1d(S.h_bf16, DType::BF16, 128),  // kTagAddrW_IdxKNorm
                t2d(S.cos_hi_sp, DType::F32, 64, C_bkt),
                t2d(S.sin_hi_sp, DType::F32, 64, C_bkt),
                t2d(S.idx_tk_stream, DType::BF16, 128, 4),  // kTagAddrIdxTailTk
                t2d(S.idx_grp_cos, DType::F32, 64, 2),      // kTagAddrIdxTailCs
                t2d(S.idx_tk_stream, DType::BF16, 128, s_max),  // kTagAddrSliceTkStream
                t2d(S.idx_grp_cos, DType::F32, 64, g_max),
                t2d(S.idx_grp_sin, DType::F32, 64, g_max),
            };
            const uint32_t srfs[] = {0u, C_bkt, hy4_f32_bits(cfg.rms_norm_eps)};
            const int t_tags[] = {
                int(kTagAddrSliceIdxTkRaw), int(kTagAddrW_IdxKNorm), int(kTagAddrSliceCosHi),
                int(kTagAddrSliceSinHi), int(kTagAddrIdxTailTk), int(kTagAddrIdxTailCs),
                int(kTagAddrSliceTkStream), -1, -1
            };
            const int s_tags[] = {int(kTagSrfPos0), int(kTagSrfNTok), -1};
            sa.add_tpc(P, K.idx_tk_prep, ts, srfs, C_bkt, -1, s_tkp, t_tags, s_tags);
        }
        {
            const uint32_t g_grid = std::max<uint32_t>(1u, (C_bkt + 3u) >> 2);
            const DirectTpcTensor ts[] = {
                t2d(S.idx_tk_stream, DType::BF16, 128, s_max),  // kTagAddrSliceTkStream
                t2d(S.h_f32, DType::F32, 128, 128),  // kTagAddrW_IdxVal
                t2d(S.h_f32, DType::F32, 128, 128),  // kTagAddrW_IdxGate
                t2d(S.h_f32, DType::F32, 128, 4),    // kTagAddrW_IdxPosBias
                t1d(S.h_f32, DType::F32, 128),       // kTagAddrW_IdxKeyNorm
                t2d(S.idx_grp_cos, DType::F32, 64, g_max),
                t2d(S.idx_grp_sin, DType::F32, 64, g_max),
                t2d(S.x_cur, DType::BF16, 128, g_cap),  // kTagAddrIdxKCache
            };
            const uint32_t srfs[] = {0u, 0u, hy4_f32_bits(cfg.rms_norm_eps)};
            const int t_tags[] = {
                int(kTagAddrSliceTkStream), int(kTagAddrW_IdxVal), int(kTagAddrW_IdxGate),
                int(kTagAddrW_IdxPosBias), int(kTagAddrW_IdxKeyNorm), -1, -1, int(kTagAddrIdxKCache)
            };
            const int s_tags[] = {int(kTagSrfGBase), int(kTagSrfNGrp), -1};
            sa.add_tpc(P, K.idx_k_pool, ts, srfs, g_grid, s_tkp, -1, t_tags, s_tags);
        }
    }

    P.prepare();
    return slot.get();
}

DirectPlan* Hy4Flash::Impl::get_or_build_mb_attn_tile(int card, const Hy4MbAttnKey& key) {
    auto& cache = mb_attn_cache[card];
    auto it = cache.find(key);
    if (it != cache.end()) {
        it->second.tick = ++mb_attn_tick[card];
        return it->second.plan.get();
    }
    // Strict LRU cap at 128 shared attention plans per card (4-way slice pool -> zero mid-layer SCAL chain flushes!)
    while (cache.size() >= 128u) {
        auto vic = cache.begin();
        for (auto j = cache.begin(); j != cache.end(); ++j)
            if (j->second.tick < vic->second.tick) vic = j;
        cache.erase(vic);
    }

    const auto& S = scr[card];
    const auto& K = tpc[card];
    const uint32_t T_pad = key.T_pad;
    const uint32_t QT = key.QT;
    const bool is_swa = (key.is_swa != 0);
    const uint32_t H = is_swa ? cfg.swa_heads : cfg.sparse_heads;
    const std::string qpfx = mme_prefix(QT);
    const uint64_t sb = S.attn_sram_base;

    auto P_ptr = make_hy4_plan(*rt[card], /*mme_merge=*/true);
    DirectPlan& P = *P_ptr;
    SobAlloc sa;

    if (key.mode == 0u) {
        // Dense SWA (S<=512) or Dense Sparse (S<=2048), QT in {1, 4, 8, 16, 32, 64}
        const uint32_t S_bkt = key.bkt;
        const std::string apfx = is_swa ? "sw_" : "sp_";
        const bool use_bf = (QT >= 4u);
        const uint64_t sl_qf  = sb + 0ull;
        const uint64_t sl_sc  = sb + (5ull << 20);
        const uint64_t sl_pr  = sb + (15ull << 20);
        const uint64_t sl_ctx = sb + (25ull << 20);

        const int s_qc = sa.alloc();
        {
            const DirectTpcTensor ts[] = {
                t3d(S.q_abs, DType::BF16, 512, T_pad, H),
                t3d(S.q_rope, DType::BF16, 64, T_pad, H),
                t3d(sl_qf, DType::BF16, 576, QT, H),
            };
            const uint32_t srfs[] = {0u, 0u};
            const int s_tags[] = {-1, int(kTagSrfTOff)};
            sa.add_tpc(P, K.mla_q_concat, ts, srfs, (QT * H) >> 1, -1, s_qc, {}, s_tags);
        }
        const int s_qk = sa.alloc();
        sa.add_mme(P, mme.get(qpfx + apfx + "qk_" + std::to_string(S_bkt) + (use_bf ? "_bf" : "")),
                   sl_qf, S.x_cur, sl_sc, s_qc, s_qk, {-1, int(kTagAddrKvCache), -1, -1});
        const int s_sm = sa.alloc();
        if (use_bf) {
            const DirectTpcTensor ts[] = {
                t3d(sl_sc, DType::BF16, S_bkt, QT, H),
                t1d(S.h_f32, DType::F32, H),
                t1d(S.pos, DType::I32, QT),
                t3d(sl_pr, DType::BF16, S_bkt, QT, H),
            };
            const uint32_t srfs[] = {hy4_f32_bits(0.0625f), is_swa ? 1u : 0u, 0u, S_bkt, 0u, 0u};
            const int t_tags[] = {-1, int(kTagAddrSinks), int(kTagAddrSlicePos), -1};
            const int s_tags[] = {-1, -1, -1, int(kTagSrfSValid), -1, -1};
            sa.add_tpc(P, K.pf_mla_softmax_sink, ts, srfs, QT * H, s_qk, s_sm, t_tags, s_tags);
        } else {
            const DirectTpcTensor ts[] = {
                t3d(sl_sc, DType::F32, S_bkt, QT, H),
                t3d(sl_sc, DType::BF16, S_bkt, QT, H),
                t1d(S.h_f32, DType::F32, H),
                t1d(S.pos, DType::I32, QT),
                t2d(S.idx_sel, DType::I32, S_bkt, QT),
                t3d(sl_pr, DType::BF16, S_bkt, QT, H),
            };
            const uint32_t srfs[] = {hy4_f32_bits(0.0625f), is_swa ? 1u : 0u, 0u, S_bkt, 0u, 0u, 0u};
            const int t_tags[] = {-1, -1, int(kTagAddrSinks), int(kTagAddrSlicePos), -1, -1};
            const int s_tags[] = {-1, -1, -1, int(kTagSrfSValid), -1, -1, -1};
            sa.add_tpc(P, K.mla_softmax_sink, ts, srfs, QT * H, s_qk, s_sm, t_tags, s_tags);
        }
        const int s_pv = sa.alloc();
        sa.add_mme(P, mme.get(qpfx + apfx + "pv_" + std::to_string(S_bkt)),
                   sl_pr, S.x_cur, sl_ctx, s_sm, s_pv, {-1, int(kTagAddrKvCFast), -1, -1});
        {
            const DirectTpcTensor ts[] = {
                t3d(sl_ctx, DType::BF16, 512, QT, H),
                t3d(S.ctx_full, DType::BF16, 512, T_pad, H),
            };
            const uint32_t srfs[] = {0u, 0u};
            const int s_tags[] = {-1, int(kTagSrfTOff)};
            sa.add_tpc(P, K.ctx_transpose, ts, srfs, QT * H, s_pv, -1, {}, s_tags);
        }
    } else if (key.mode == 1u) {
        // SWA Ring (S=512 for QT=1, S=640 for QT in {4, 8, 16, 32, 64})
        const uint32_t S_bkt = (QT == 1u) ? 512u : 640u;
        const bool fast_s576 = (QT == 4u || QT == 8u);
        const bool use_bf = (QT >= 4u);
        const uint64_t sl_kvf = sb + 0ull;
        const uint64_t sl_kvc = sb + (768ull << 10);
        const uint64_t sl_qf  = sb + (1536ull << 10);
        const uint64_t sl_sc  = sb + (6ull << 20);
        const uint64_t sl_pr  = use_bf ? sl_sc : (sb + (12ull << 20));
        const uint64_t sl_ctx = sb + (16ull << 20);

        const int s_gkv = sa.alloc();
        {
            const DirectTpcTensor ts[] = {
                t2d(S.x_cur, DType::BF16, 576, 2048),
                t2d(S.idx_sel, DType::I32, S_bkt, 1),
                t3d(sl_kvf, DType::BF16, 576, S_bkt, 1),
                t3d(fast_s576 ? sl_kvf : sl_kvc, DType::BF16, fast_s576 ? 576u : 512u, S_bkt, 1),
            };
            const uint32_t srfs[] = {fast_s576 ? 6u : 0u, 0u, S_bkt, 0u};
            const int t_tags[] = {int(kTagAddrKvCache), -1, -1, -1};
            const int s_tags[] = {-1, int(kTagSrfWinBase), int(kTagSrfSValid), -1};
            sa.add_tpc(P, K.mla_gather_kv, ts, srfs, S_bkt >> 1, -1, s_gkv, t_tags, s_tags);
        }
        const int s_qc = sa.alloc();
        {
            const DirectTpcTensor ts[] = {
                t3d(S.q_abs, DType::BF16, 512, T_pad, H),
                t3d(S.q_rope, DType::BF16, 64, T_pad, H),
                t3d(sl_qf, DType::BF16, 576, QT, H),
            };
            const uint32_t srfs[] = {0u, 0u};
            const int s_tags[] = {-1, int(kTagSrfTOff)};
            sa.add_tpc(P, K.mla_q_concat, ts, srfs, (QT * H) >> 1, s_gkv, s_qc, {}, s_tags);
        }
        const int s_qk = sa.alloc();
        sa.add_mme(P, mme.get(qpfx + "sw_qk_" + std::to_string(S_bkt) + (use_bf ? "_bf" : "")),
                   sl_qf, sl_kvf, sl_sc, s_qc, s_qk);
        const int s_sm = sa.alloc();
        if (use_bf) {
            const DirectTpcTensor ts[] = {
                t3d(sl_sc, DType::BF16, 640, QT, H),
                t1d(S.h_f32, DType::F32, H),
                t1d(S.pos, DType::I32, QT),
                t3d(sl_pr, DType::BF16, 640, QT, H),
            };
            const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 0u, S_bkt, 0u};
            const int t_tags[] = {-1, int(kTagAddrSinks), int(kTagAddrSlicePos), -1};
            const int s_tags[] = {-1, int(kTagSrfWinBase), int(kTagSrfSValid), -1};
            sa.add_tpc(P, K.pf_swa_softmax, ts, srfs, QT * 16u, s_qk, s_sm, t_tags, s_tags);
        } else {
            const DirectTpcTensor ts[] = {
                t3d(sl_sc, DType::F32, S_bkt, QT, H),
                t3d(sl_sc, DType::BF16, S_bkt, QT, H),
                t1d(S.h_f32, DType::F32, H),
                t1d(S.pos, DType::I32, QT),
                t2d(S.idx_sel, DType::I32, S_bkt, QT),
                t3d(sl_pr, DType::BF16, S_bkt, QT, H),
            };
            const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 1u, 0u, S_bkt, 0u, 0u, 0u};
            const int t_tags[] = {-1, -1, int(kTagAddrSinks), int(kTagAddrSlicePos), -1, -1};
            const int s_tags[] = {-1, -1, int(kTagSrfWinBase), int(kTagSrfSValid), -1, -1, -1};
            sa.add_tpc(P, K.mla_softmax_sink, ts, srfs, QT * H, s_qk, s_sm, t_tags, s_tags);
        }
        const int s_pv = sa.alloc();
        if (fast_s576) {
            sa.add_mme(P, (QT == 4u) ? tmpl_d4_sw_pv_640_s576 : tmpl_v8_sw_pv_640_s576,
                       sl_pr, sl_kvf, sl_ctx, s_sm, s_pv);
        } else {
            sa.add_mme(P, mme.get(qpfx + "sw_pv_" + std::to_string(S_bkt)),
                       sl_pr, sl_kvc, sl_ctx, s_sm, s_pv);
        }
        {
            const DirectTpcTensor ts[] = {
                t3d(sl_ctx, DType::BF16, 512, QT, H),
                t3d(S.ctx_full, DType::BF16, 512, T_pad, H),
            };
            const uint32_t srfs[] = {0u, 0u};
            const int s_tags[] = {-1, int(kTagSrfTOff)};
            sa.add_tpc(P, K.ctx_transpose, ts, srfs, QT * H, s_pv, -1, {}, s_tags);
        }
    } else if (key.mode == 2u) {
        // Sparse > 2048 Decode/Verify (QT in {1, 4, 8}, BIT-EXACT match to dec_layer!)
        const uint32_t G_bkt = key.bkt;
        int prev_red = -1;
        uint32_t ci = 0u;
        for (uint32_t g_off = 0; g_off < G_bkt; ++ci) {
            const uint32_t chunk_g = std::min<uint32_t>(65536u, G_bkt - g_off);
            const int s_isc = sa.alloc();
            sa.add_mme(P, mme.get(qpfx + "idx_sc_" + std::to_string(chunk_g)),
                       S.idx_q, S.x_cur, S.idx_raw, prev_red, s_isc,
                       {int(kTagAddrSliceIdxQ), int(kTagAddrIdxKBase) + int(ci), -1, -1});
            const int s_red = sa.alloc();
            {
                const DirectTpcTensor ts[] = {
                    t3d(S.idx_raw, DType::F32, chunk_g, 16, QT),
                    t3d(S.idx_raw, DType::BF16, chunk_g, 16, QT),
                    t2d(S.idx_iw_f32, DType::F32, 64, QT),
                    t1d(S.pos, DType::I32, QT),
                    t2d(S.idx_g_sc, DType::I16, g_cap, QT),
                };
                const uint32_t srfs[] = {g_off, 0u, 0u};
                const int t_tags[] = {-1, -1, int(kTagAddrSliceIdxIw), int(kTagAddrSlicePos), int(kTagAddrIdxGSc)};
                sa.add_tpc(P, K.idx_score_reduce, ts, srfs, QT * (chunk_g >> 7), s_isc, s_red, t_tags);
            }
            prev_red = s_red;
            g_off += chunk_g;
        }
        const int s_tk = sa.alloc();
        {
            const DirectTpcTensor ts[] = {
                t2d(S.idx_g_sc, DType::I16, g_cap, QT),
                t1d(S.pos, DType::I32, QT),
                t2d(S.idx_sel, DType::I32, 2048, QT),
            };
            const uint32_t srfs[] = {1024u, 0u};
            const int t_tags[] = {int(kTagAddrIdxGSc), int(kTagAddrSlicePos), int(kTagAddrDflySel)};
            const int s_tags[] = {int(kTagSrfGValid), -1};
            sa.add_tpc(P, K.idx_topk511, ts, srfs, QT, prev_red, s_tk, t_tags, s_tags);
        }
        const bool use_bf_sp = (QT == 4u || QT == 8u);
        const uint32_t swap_th = (QT == 1u) ? 0u : 1u;
        const int s_gkv = sa.alloc();
        {
            const DirectTpcTensor ts[] = {
                t2d(S.x_cur, DType::BF16, 2304, cap >> 2),
                t2d(S.idx_sel, DType::I32, 2048, QT),
                t3d(S.kv_gather_full, DType::BF16, 2304, 512, QT),
                use_bf_sp ? t3d(S.kv_gather_full, DType::BF16, 2304, 512, QT)
                          : t3d(S.kv_gather_c, DType::BF16, 512, 2048, QT),
            };
            const uint32_t srfs[] = {use_bf_sp ? 4u : 2u, 0u, 2048u, 0u};
            const int t_tags[] = {int(kTagAddrKvCache), int(kTagAddrDflySel), -1, -1};
            sa.add_tpc(P, K.mla_gather_kv, ts, srfs, 512u * QT, s_tk, s_gkv, t_tags);
        }
        const int s_gath = sa.alloc();
        {
            const DirectTpcTensor ts[] = {
                t3d(S.q_abs, DType::BF16, 512, T_pad, H),
                t3d(S.q_rope, DType::BF16, 64, T_pad, H),
                swap_th ? t3d(S.q_full_sub, DType::BF16, 576, H, QT)
                        : t3d(S.q_full_sub, DType::BF16, 576, QT, H),
            };
            const uint32_t srfs[] = {swap_th, 0u};
            const int s_tags[] = {-1, int(kTagSrfTOff)};
            sa.add_tpc(P, K.mla_q_concat, ts, srfs, (QT * H) >> 1, s_gkv, s_gath, {}, s_tags);
        }
        const int s_qk = sa.alloc();
        if (QT == 1u)      sa.add_mme(P, mme.get("d1_sp_qk_2048"), S.q_full_sub, S.kv_gather_full, S.scores, s_gath, s_qk);
        else if (QT == 4u) sa.add_mme(P, mme.get("pf4b_sp_qk_2048_bf"), S.q_full_sub, S.kv_gather_full, S.scores, s_gath, s_qk);
        else               sa.add_mme(P, mme.get("pf8b_sp_qk_2048_bf"), S.q_full_sub, S.kv_gather_full, S.scores, s_gath, s_qk);
        const int s_sm = sa.alloc();
        if (QT == 1u) {
            const DirectTpcTensor ts[] = {
                t3d(S.scores, DType::F32, 2048, 1, H),
                t3d(S.scores, DType::BF16, 2048, 1, H),
                t1d(S.h_f32, DType::F32, H),
                t1d(S.pos, DType::I32, 1),
                t2d(S.idx_sel, DType::I32, 2048, 1),
                t3d(S.probs, DType::BF16, 2048, 1, H),
            };
            const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 3u, 0u, 2048u, 0u, 0u, 0u};
            const int t_tags[] = {-1, -1, int(kTagAddrSinks), int(kTagAddrSlicePos), int(kTagAddrDflySel), -1};
            sa.add_tpc(P, K.mla_softmax_sink, ts, srfs, H, s_qk, s_sm, t_tags);
        } else {
            const DirectTpcTensor ts[] = {
                t3d(S.scores, DType::BF16, 2048, H, QT),
                t1d(S.h_f32, DType::F32, H),
                t1d(S.pos, DType::I32, QT),
                t3d(S.probs, DType::BF16, 2048, H, QT),
            };
            const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 3u, 0u, 2048u, 1u, 0u};
            const int t_tags[] = {-1, int(kTagAddrSinks), int(kTagAddrSlicePos), -1};
            sa.add_tpc(P, K.pf_mla_softmax_sink, ts, srfs, QT * H, s_qk, s_sm, t_tags);
        }
        const int s_pv = sa.alloc();
        if (QT == 1u) {
            sa.add_mme(P, mme.get("d1_sp_pv_2048"), S.probs, S.kv_gather_c, S.ctx_sub, s_sm, s_pv);
        } else {
            sa.add_mme(P, (QT == 4u) ? tmpl_pf4b_pv_s576 : tmpl_pf8b_pv_s576,
                       S.probs, S.kv_gather_full, S.ctx_sub, s_sm, s_pv);
        }
        {
            const DirectTpcTensor ts[] = {
                swap_th ? t3d(S.ctx_sub, DType::BF16, 512, H, QT)
                        : t3d(S.ctx_sub, DType::BF16, 512, QT, H),
                t3d(S.ctx_full, DType::BF16, 512, T_pad, H),
            };
            const uint32_t srfs[] = {swap_th, 0u};
            const int s_tags[] = {-1, int(kTagSrfTOff)};
            sa.add_tpc(P, K.ctx_transpose, ts, srfs, QT * H, s_pv, -1, {}, s_tags);
        }
    } else {
        // mode == 3: Sparse > 2048 Prefill Tile-16 (QT in {16, 32, 64} -> n_tiles in {1, 2, 4}!)
        const uint32_t G_bkt = key.bkt;
        const uint32_t n_tiles = QT / 16u;
        int prev_red = -1;
        uint32_t ci = 0u;
        for (uint32_t g_off = 0; g_off < G_bkt; ++ci) {
            const uint32_t chunk_g = std::min<uint32_t>(16384u, G_bkt - g_off);
            const int s_isc = sa.alloc();
            sa.add_mme(P, mme.get(qpfx + "idx_sc_" + std::to_string(chunk_g)),
                       S.idx_q, S.x_cur, sb, prev_red, s_isc,
                       {int(kTagAddrSliceIdxQ), int(kTagAddrIdxKBase) + int(ci), -1, -1});
            const int s_red = sa.alloc();
            {
                const DirectTpcTensor ts[] = {
                    t3d(sb, DType::F32, chunk_g, 16, QT),
                    t3d(sb, DType::BF16, chunk_g, 16, QT),
                    t2d(S.idx_iw_f32, DType::F32, 64, QT),
                    t1d(S.pos, DType::I32, QT),
                    t2d(S.idx_g_sc, DType::I16, g_cap, n_tiles),
                };
                const uint32_t srfs[] = {g_off, 2u, 0u};
                const int t_tags[] = {-1, -1, int(kTagAddrSliceIdxIw), int(kTagAddrSlicePos), int(kTagAddrIdxGSc)};
                sa.add_tpc(P, K.idx_score_reduce, ts, srfs, n_tiles * (chunk_g >> 7), s_isc, s_red, t_tags);
            }
            prev_red = s_red;
            g_off += chunk_g;
        }
        int prev_t = sa.alloc();
        {
            const DirectTpcTensor ts[] = {
                t2d(S.idx_g_sc, DType::I16, g_cap, n_tiles),
                t1d(S.pos, DType::I32, QT),
                t2d(S.idx_sel, DType::I32, 2048, n_tiles),
            };
            const uint32_t srfs[] = {1024u, 16u};
            const int t_tags[] = {int(kTagAddrIdxGSc), int(kTagAddrSlicePos), -1};
            const int s_tags[] = {int(kTagSrfGValid), -1};
            sa.add_tpc(P, K.idx_topk511, ts, srfs, n_tiles, prev_red, prev_t, t_tags, s_tags);
        }
        // Compact per-tile SRAM layout (<8 MiB total, strictly sequential across 1..4 tiles!)
        const uint64_t sl_kvf = sb + 0ull;
        const uint64_t sl_qf  = sb + (3ull << 20);
        const uint64_t sl_sc  = sb + (4ull << 20);
        const uint64_t sl_ctx = sb + (7ull << 20);
        const auto& tmpl_qk = mme.get("pf16_sp_qk_2048_bf");
        for (uint32_t tk = 0; tk < n_tiles; ++tk) {
            const int s_g = sa.alloc();
            {
                const DirectTpcTensor ts[] = {
                    t2d(S.x_cur, DType::BF16, 2304, cap >> 2),
                    t2d(S.idx_sel, DType::I32, 2048, n_tiles),
                    t3d(sl_kvf, DType::BF16, 2304, 512, 1),
                    t3d(sl_kvf, DType::BF16, 2304, 512, 1),
                };
                const uint32_t srfs[] = {5u, 0u, 2048u, tk};
                const int t_tags[] = {int(kTagAddrKvCache), -1, -1, -1};
                sa.add_tpc(P, K.mla_gather_kv, ts, srfs, 512u, prev_t, s_g, t_tags);
            }
            const int s_qc = sa.alloc();
            {
                const DirectTpcTensor ts[] = {
                    t3d(S.q_abs, DType::BF16, 512, T_pad, H),
                    t3d(S.q_rope, DType::BF16, 64, T_pad, H),
                    t3d(sl_qf, DType::BF16, 576, 16, H),
                };
                const uint32_t srfs[] = {0u, 0u};
                const int s_tags[] = {-1, int(kTagSrfTOff) + int(tk)};
                sa.add_tpc(P, K.mla_q_concat, ts, srfs, (16u * H) >> 1, s_g, s_qc, {}, s_tags);
            }
            const int s_qk = sa.alloc();
            sa.add_mme(P, tmpl_qk, sl_qf, sl_kvf, sl_sc, s_qc, s_qk);
            const int s_sm = sa.alloc();
            {
                const DirectTpcTensor ts[] = {
                    t3d(sl_sc, DType::BF16, 2048, 16, H),
                    t1d(S.h_f32, DType::F32, H),
                    t1d(S.pos, DType::I32, QT),
                    t3d(sl_sc, DType::BF16, 2048, 16, H),
                };
                const uint32_t srfs[] = {hy4_f32_bits(0.0625f), tk * 16u};
                const int t_tags[] = {-1, int(kTagAddrSinks), int(kTagAddrSlicePos), -1};
                sa.add_tpc(P, K.pf_spa_softmax, ts, srfs, 16u * 8u, s_qk, s_sm, t_tags);
            }
            const int s_pv = sa.alloc();
            sa.add_mme(P, tmpl_pf16_pv_s576, sl_sc, sl_kvf, sl_ctx, s_sm, s_pv);
            const int s_ct = (tk + 1u < n_tiles) ? sa.alloc() : -1;
            {
                const DirectTpcTensor ts[] = {
                    t3d(sl_ctx, DType::BF16, 512, 16, H),
                    t3d(S.ctx_full, DType::BF16, 512, T_pad, H),
                };
                const uint32_t srfs[] = {0u, 0u};
                const int s_tags[] = {-1, int(kTagSrfTOff) + int(tk)};
                sa.add_tpc(P, K.ctx_transpose, ts, srfs, 16u * H, s_pv, s_ct, {}, s_tags);
            }
            prev_t = s_ct;
        }
    }

    P.prepare();
    DirectPlan* raw = P_ptr.get();
    cache.emplace(key, Hy4MbAttnEntry{std::move(P_ptr), ++mb_attn_tick[card]});
    return raw;
}

// ========================= Card-1-Local DFly2.1 Plans =========================

DirectPlan* Hy4Flash::Impl::get_or_build_dfly_fuse() {
    if (dfly_fuse_plan) return dfly_fuse_plan.get();
    dfly_fuse_plan = make_hy4_plan(*rt[1]);
    DirectPlan& P = *dfly_fuse_plan;
    SobAlloc sa;
    const auto& S = scr[1];
    const auto& K = tpc[1];

    // 1. cat(rmsnorm(dfly_x[0], enorm), rmsnorm(target_h, hnorm)) -> dfly_eh_in[6144]
    const int s_cn = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t1d(S.dfly_x, DType::BF16, 3072),
            t1d(S.h_fin, DType::BF16, 3072),
            t1d(dfw.fus_enorm, DType::BF16, 3072),
            t1d(dfw.fus_hnorm, DType::BF16, 3072),
            t1d(S.dfly_eh_in, DType::BF16, 6144),
        };
        const uint32_t srfs[] = {hy4_f32_bits(cfg.rms_norm_eps)};
        const int t_tags[] = {-1, int(kTagAddrDflyTargetH), -1, -1, -1};
        sa.add_tpc(P, K.dfly_cat_norm, ts, srfs, 2u, -1, s_cn, t_tags);
    }
    // 2. df1_eh_proj: [1, 6144] @ [3072, 6144].T -> dfly_fused[3072]
    const int s_eh = sa.alloc();
    sa.add_mme(P, mme.get("df1_eh_proj"), S.dfly_eh_in, dfw.fus_eh_proj, S.dfly_fused, s_cn, s_eh);
    // 3. fuse012: dfly_x[0..2] += gates[0..2] * dfly_fused
    const int s_f0 = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t1d(S.dfly_fused, DType::BF16, 3072),
            t2d(dfw.fus_gates, DType::BF16, 3072, 3),
            t2d(S.dfly_x, DType::BF16, 3072, 7),
        };
        sa.add_tpc(P, K.dfly_fuse012, ts, {}, 24u, s_eh, s_f0);
    }
    // 4. Layer 0 pre-norm: dfly_h = rmsnorm(dfly_x, dfly.0.in_norm)
    {
        const DirectTpcTensor ts[] = {
            t2d(S.dfly_x, DType::BF16, 3072, 7),
            t2d(S.dfly_x, DType::BF16, 3072, 7),
            t1d(dfw.layers[0].in_norm, DType::BF16, 3072),
            t1d(dfw.layers[0].in_norm, DType::BF16, 3072),
            t2d(S.dfly_h, DType::BF16, 3072, 7),
        };
        const uint32_t srfs[] = {hy4_f32_bits(cfg.rms_norm_eps), 0u, 0u};
        sa.add_tpc(P, K.dfly_rmsnorm_resid, ts, srfs, 7u, s_f0, -1);
    }
    P.prepare();
    return dfly_fuse_plan.get();
}

DirectPlan* Hy4Flash::Impl::get_or_build_dfly_layer(uint32_t dl, uint32_t s_idx) {
    static constexpr uint32_t kDflyS[5] = {256, 512, 1024, 2048, 2176};
    auto& slot = dfly_layer_plans[dl][s_idx];
    if (slot) return slot.get();

    const uint32_t S_bkt = kDflyS[s_idx];
    const uint32_t H = 32u;
    const uint32_t T = 7u;
    const uint32_t tgt_l = cfg.dfly_target_kv_layers[dl];
    const auto& dw = dfw.layers[dl];
    const auto& tlc = lc[tgt_l];
    const auto& S = scr[1];
    const auto& K = tpc[1];

    slot = make_hy4_plan(*rt[1]);
    DirectPlan& P = *slot;
    SobAlloc sa;

    // 1. MME FIFO: q_a -> gate -> kv_a (strict FIFO; s_kva guarantees gate + kv_a finished!)
    const int s_qa = sa.alloc();
    const int s_kva = sa.alloc();
    sa.add_mme(P, mme.get("df7_q_a"), S.dfly_h, dw.q_a, S.q_a_out, -1, s_qa);
    sa.add_mme(P, mme.get("df7_sp_gate_bf16"), S.dfly_h, dw.gate, S.gate_raw, -1, -1);
    sa.add_mme(P, mme.get("df7_kv_a"), S.dfly_h, dw.kv_a, S.kv_raw, -1, s_kva);

    // 2. TPC: q_a_norm (wait s_qa -> s_qan) -> MME: q_b (wait s_qan -> s_qb) -> TPC: mla_q_prep (wait s_qb -> s_qp) -> MME: qabs (wait s_qp -> s_qabs)
    const int s_qan = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t2d(S.q_a_out, DType::BF16, 1024, T),
            t1d(dw.q_a_norm, DType::BF16, 1024),
            t2d(S.q_resid_bf16, DType::BF16, 1024, T),
            t2d(S.q_resid_f8, DType::F8, 1024, T),
            t2d(S.q_resid_xsc, DType::F32, 64, T),
        };
        const uint32_t srfs[] = {hy4_f32_bits(cfg.rms_norm_eps), 0u};
        sa.add_tpc(P, K.norm_q8, ts, srfs, T, s_qa, s_qan);
    }
    const int s_qb = sa.alloc();
    sa.add_mme(P, mme.get("df7_sp_qb_bf16"), S.q_resid_bf16, dw.q_b, S.q_raw, s_qan, s_qb);

    const int s_qp = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t2d(S.q_raw, DType::BF16, H * 256u, T),
            t2d(S.q_resid_xsc, DType::F32, 64, T),
            t1d(S.q_resid_xsc, DType::F32, H * 256u),
            t2d(S.cos_hi_sp, DType::F32, 64, T),
            t2d(S.sin_hi_sp, DType::F32, 64, T),
            t3d(S.q_nope, DType::BF16, 192, T, H),
            t3d(S.q_rope, DType::BF16, 64, T, H),
        };
        const uint32_t srfs[] = {0u, 0u};
        sa.add_tpc(P, K.mla_q_prep, ts, srfs, (T * H) >> 1, s_qb, s_qp);
    }

    const int s_qabs = sa.alloc();
    sa.add_mme(P, mme.get("df7_sp_qabs"), S.q_nope, dw.w_uk, S.q_abs, s_qp, s_qabs);

    // 3. TPC: dfly_kv_build runs IN PARALLEL with qabs MME (waits on s_qp, which strictly follows s_qb > s_kva!)
    //    -> mla_q_concat waits on s_qabs (TPC FIFO guarantees dfly_kv_build already finished!) -> strided df7_sp_pv_s576!
    {
        const DirectTpcTensor ts[] = {
            t2d(tlc.kv_cache, DType::BF16, 576, cap),
            t2d(tlc.kv_cache, DType::BF16, 2304, cap >> 2),
            t2d(tlc.dfly_sel ? tlc.dfly_sel : S.idx_sel, DType::I32, 2048, 8),
            t2d(S.kv_raw, DType::BF16, 576, T),
            t1d(dw.kv_a_norm, DType::BF16, 512),
            t2d(S.cos_lo_sp, DType::F32, 64, T),
            t2d(S.sin_lo_sp, DType::F32, 64, T),
            t2d(S.dfly_kv_full, DType::BF16, 576, S_bkt),
            t2d(S.dfly_kv_full, DType::BF16, 2304, S_bkt >> 2),
            t2d(S.dfly_kv_full, DType::BF16, 576, S_bkt),
            t2d(S.dfly_sel, DType::I32, S_bkt, T),
        };
        const uint32_t srfs[] = {0u, 0u, 0u, hy4_f32_bits(cfg.rms_norm_eps)};
        const int t_tags[] = {int(kTagAddrKvCache), int(kTagAddrKvCache), int(kTagAddrDflyTargetSel), -1, -1, -1, -1, -1, -1, -1, -1};
        const int s_tags[] = {int(kTagSrfDflyAnchor), int(kTagSrfDflySrcRow), int(kTagSrfDflyIsSparse), -1};
        sa.add_tpc(P, K.dfly_kv_build, ts, srfs, S_bkt >> 6, s_qp, -1, t_tags, s_tags);
    }

    const int s_qc = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t3d(S.q_abs, DType::BF16, 512, T, H),
            t3d(S.q_rope, DType::BF16, 64, T, H),
            t3d(S.q_full_sub, DType::BF16, 576, T, H),
        };
        const uint32_t srfs[] = {0u, 0u};
        sa.add_tpc(P, K.mla_q_concat, ts, srfs, (T * H) >> 1, s_qabs, s_qc);
    }

    const int s_qk = sa.alloc();
    sa.add_mme(P, mme.get("df7_sp_qk_" + std::to_string(S_bkt)), S.q_full_sub, S.dfly_kv_full, S.scores, s_qc, s_qk);

    const int s_sm = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t3d(S.scores, DType::F32, S_bkt, T, H),
            t3d(S.scores, DType::BF16, S_bkt, T, H),
            t1d(dw.sinks, DType::F32, H),
            t1d(S.pos, DType::I32, T),
            t2d(S.dfly_sel, DType::I32, S_bkt, T),
            t3d(S.probs, DType::BF16, S_bkt, T, H),
        };
        const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 2u, 0u, S_bkt, 0u, 0u, 0u};
        sa.add_tpc(P, K.mla_softmax_sink, ts, srfs, T * H, s_qk, s_sm);
    }

    const int s_pv = sa.alloc();
    sa.add_mme(P, tmpl_df7_pv_s576[s_idx], S.probs, S.dfly_kv_full, S.ctx_full, s_sm, s_pv);
    const int s_vo = sa.alloc();
    sa.add_mme(P, mme.get("df7_sp_vout"), S.ctx_full, dw.w_uv, S.v_out, s_pv, s_vo);

    const int s_go = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t3d(S.v_out, DType::BF16, 256, T, H),
            t2d(S.gate_raw, DType::BF16, H * 256u, T),
            t2d(S.h_xsc, DType::F32, 64, T),
            t1d(S.h_xsc, DType::F32, H * 256u),
            t2d(S.o_in_bf16, DType::BF16, H * 256u, T),
            t2d(S.o_in_f8, DType::F8, H * 256u, T),
            t2d(S.o_in_xsc, DType::F32, 64, T),
        };
        const uint32_t srfs[] = {0u, 0u};
        sa.add_tpc(P, K.mla_gate_o, ts, srfs, T, s_vo, s_go);
    }

    const int s_o = sa.alloc();
    sa.add_mme(P, mme.get("df7_sp_o_bf16"), S.o_in_bf16, dw.o_proj, S.attn_out, s_go, s_o);

    // 5. Post-proj norm + residual add + post_attn_norm -> Dense MLP (9216) -> residual add + next norm (or final_norm!)
    const int s_ap = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t2d(S.dfly_x, DType::BF16, 3072, T),
            t2d(S.attn_out, DType::BF16, 3072, T),
            t1d(dw.post_proj_norm, DType::BF16, 3072),
            t1d(dw.post_attn_norm, DType::BF16, 3072),
            t2d(S.dfly_h, DType::BF16, 3072, T),
        };
        const uint32_t srfs[] = {hy4_f32_bits(cfg.rms_norm_eps), 1u, 1u};
        sa.add_tpc(P, K.dfly_rmsnorm_resid, ts, srfs, T, s_o, s_ap);
    }

    const int s_gu = sa.alloc();
    sa.add_mme(P, mme.get("df7_mlp_gu"), S.dfly_h, dw.mlp_gu, S.dfly_mlp_gu, s_ap, s_gu);

    const int s_sw = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t2d(S.dfly_mlp_gu, DType::BF16, 18432, T),
            t2d(S.dfly_mlp_act, DType::BF16, 9216, T),
        };
        sa.add_tpc(P, K.swiglu, ts, {}, T * 72u, s_gu, s_sw);
    }

    const int s_dn = sa.alloc();
    sa.add_mme(P, mme.get("df7_mlp_dn"), S.dfly_mlp_act, dw.mlp_dn, S.attn_out, s_sw, s_dn);

    const uint64_t next_norm = (dl + 1u < cfg.dfly_num_layers) ? dfw.layers[dl + 1u].in_norm : dfw.final_norm;
    {
        const DirectTpcTensor ts[] = {
            t2d(S.dfly_x, DType::BF16, 3072, T),
            t2d(S.attn_out, DType::BF16, 3072, T),
            t1d(next_norm, DType::BF16, 3072),
            t1d(next_norm, DType::BF16, 3072),
            t2d(S.dfly_h, DType::BF16, 3072, T),
        };
        const uint32_t srfs[] = {hy4_f32_bits(cfg.rms_norm_eps), 1u, 0u};
        sa.add_tpc(P, K.dfly_rmsnorm_resid, ts, srfs, T, s_dn, -1);
    }

    P.prepare();
    return slot.get();
}

DirectPlan* Hy4Flash::Impl::get_or_build_dfly_lmhead() {
    if (dfly_lmhead_plan) return dfly_lmhead_plan.get();
    dfly_lmhead_plan = make_hy4_plan(*rt[1]);
    SobAlloc sa;
    const auto& S = scr[1];
    sa.add_mme(*dfly_lmhead_plan, mme.get("df7_lmhead"), S.dfly_h, hw.lm_head, S.dfly_base_lg, -1, -1);
    dfly_lmhead_plan->prepare();
    return dfly_lmhead_plan.get();
}

DirectPlan* Hy4Flash::Impl::get_or_build_dfly_lc_step() {
    if (dfly_lc_plan) return dfly_lc_plan.get();
    dfly_lc_plan = make_hy4_plan(*rt[1]);
    DirectPlan& P = *dfly_lc_plan;
    SobAlloc sa;
    const auto& S = scr[1];
    const auto& K = tpc[1];

    // 1. cat(rmsnorm(slot_hidden, lc_hnorm), rmsnorm(prev_emb, lc_enorm)) -> dfly_eh_in[6144]
    const int s_cn = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t1d(S.dfly_h, DType::BF16, 3072),
            t1d(S.dfly_prev, DType::BF16, 3072),
            t1d(dfw.lc_hnorm, DType::BF16, 3072),
            t1d(dfw.lc_enorm, DType::BF16, 3072),
            t1d(S.dfly_eh_in, DType::BF16, 6144),
        };
        const uint32_t srfs[] = {hy4_f32_bits(cfg.rms_norm_eps)};
        const int t_tags[] = {int(kTagAddrDflySlotH), -1, -1, -1, -1};
        sa.add_tpc(P, K.dfly_cat_norm, ts, srfs, 2u, -1, s_cn, t_tags);
    }
    // 2. df1_lc_gu -> swiglu -> df1_lc_dn -> dfly_lc_scale(+conf) -> df1_lc_out -> dfly_vec_add -> argmax_f32
    const int s_gu = sa.alloc();
    sa.add_mme(P, mme.get("df1_lc_gu"), S.dfly_eh_in, dfw.lc_gu, S.dfly_lc_gu, s_cn, s_gu);

    const int s_sw = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t2d(S.dfly_lc_gu, DType::BF16, 6144, 1),
            t2d(S.dfly_lc_act, DType::BF16, 3072, 1),
        };
        sa.add_tpc(P, K.swiglu, ts, {}, 24u, s_gu, s_sw);
    }

    const int s_dn = sa.alloc();
    sa.add_mme(P, mme.get("df1_lc_dn"), S.dfly_lc_act, dfw.lc_dn, S.dfly_lc_low, s_sw, s_dn);

    const int s_sc = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t1d(S.dfly_lc_low, DType::BF16, 128),
            t1d(dfw.lc_slot_sc, DType::F32, 7),
            t1d(S.dfly_h, DType::BF16, 3072),
            t1d(dfw.conf_w, DType::BF16, 3200),
            t1d(dfw.conf_b, DType::BF16, 1),
            t1d(S.dfly_conf, DType::F32, 64),
        };
        const uint32_t srfs[] = {0u};
        const int t_tags[] = {-1, -1, int(kTagAddrDflySlotH), -1, -1, -1};
        const int s_tags[] = {int(kTagSrfDflyStep)};
        sa.add_tpc(P, K.dfly_lc_scale, ts, srfs, 1u, s_dn, s_sc, t_tags, s_tags);
    }

    const int s_lo = sa.alloc();
    sa.add_mme(P, mme.get("df1_lc_out"), S.dfly_lc_low, dfw.lc_out, S.dfly_lc_delta, s_sc, s_lo);

    // Fused base + delta + 24-TPC Stage-0 Argmax (skips 483 KiB corr_lg write on greedy steps!)
    const int s_am0 = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t1d(S.dfly_base_lg, DType::F32, cfg.vocab),
            t1d(S.dfly_lc_delta, DType::F32, cfg.vocab),
            t1d(S.dfly_corr_lg, DType::F32, cfg.vocab),
            t2d(S.argmax_part_val, DType::F32, 64, 1),
            t2d(S.argmax_part_idx, DType::I32, 64, 1),
        };
        const uint32_t srfs[] = {0u};
        const int t_tags[] = {int(kTagAddrDflyBaseLg), -1, int(kTagAddrDflyCorrDst), -1, -1};
        const int s_tags[] = {int(kTagSrfDflyWriteDst)};
        sa.add_tpc(P, K.dfly_add_argmax, ts, srfs, 24u, s_lo, s_am0, t_tags, s_tags);
    }

    {
        const DirectTpcTensor ts[] = {
            t2d(S.dfly_corr_lg, DType::F32, cfg.vocab, 1),
            t2d(S.argmax_part_val, DType::F32, 64, 1),
            t2d(S.argmax_part_idx, DType::I32, 64, 1),
            t1d(S.argmax_idx, DType::I32, 1),
            t1d(S.argmax_val, DType::F32, 1),
        };
        const uint32_t srf1[] = {1u};
        sa.add_tpc(P, K.argmax_f32, ts, srf1, 1u, s_am0, -1);
    }

    P.prepare();
    return dfly_lc_plan.get();
}

DirectPlan* Hy4Flash::Impl::get_or_build_dfly_lc_step_i(uint32_t step) {
    auto& slot = dfly_lc_step_plans[step];
    if (slot) return slot.get();
    slot = make_hy4_plan(*rt[1]);
    DirectPlan& P = *slot;
    SobAlloc sa;
    const auto& S = scr[1];
    const auto& K = tpc[1];
    const uint64_t slot_h  = S.dfly_h + uint64_t(step) * 3072ull * 2ull;
    const uint64_t base_lg = S.dfly_base_lg + uint64_t(step) * uint64_t(cfg.vocab) * 4ull;

    const int s_cn = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t1d(slot_h, DType::BF16, 3072),
            t1d(S.dfly_prev, DType::BF16, 3072),
            t1d(dfw.lc_hnorm, DType::BF16, 3072),
            t1d(dfw.lc_enorm, DType::BF16, 3072),
            t1d(S.dfly_eh_in, DType::BF16, 6144),
        };
        const uint32_t srfs[] = {hy4_f32_bits(cfg.rms_norm_eps)};
        sa.add_tpc(P, K.dfly_cat_norm, ts, srfs, 2u, -1, s_cn);
    }
    const int s_gu = sa.alloc();
    sa.add_mme(P, mme.get("df1_lc_gu"), S.dfly_eh_in, dfw.lc_gu, S.dfly_lc_gu, s_cn, s_gu);

    const int s_sw = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t2d(S.dfly_lc_gu, DType::BF16, 6144, 1),
            t2d(S.dfly_lc_act, DType::BF16, 3072, 1),
        };
        sa.add_tpc(P, K.swiglu, ts, {}, 24u, s_gu, s_sw);
    }

    const int s_dn = sa.alloc();
    sa.add_mme(P, mme.get("df1_lc_dn"), S.dfly_lc_act, dfw.lc_dn, S.dfly_lc_low, s_sw, s_dn);

    const int s_sc = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t1d(S.dfly_lc_low, DType::BF16, 128),
            t1d(dfw.lc_slot_sc, DType::F32, 7),
            t1d(slot_h, DType::BF16, 3072),
            t1d(dfw.conf_w, DType::BF16, 3200),
            t1d(dfw.conf_b, DType::BF16, 1),
            t1d(S.dfly_conf, DType::F32, 64),
        };
        const uint32_t srfs[] = {step};
        sa.add_tpc(P, K.dfly_lc_scale, ts, srfs, 1u, s_dn, s_sc);
    }

    const int s_lo = sa.alloc();
    sa.add_mme(P, mme.get("df1_lc_out"), S.dfly_lc_low, dfw.lc_out, S.dfly_lc_delta, s_sc, s_lo);

    const int s_am0 = sa.alloc();
    {
        const DirectTpcTensor ts[] = {
            t1d(base_lg, DType::F32, cfg.vocab),
            t1d(S.dfly_lc_delta, DType::F32, cfg.vocab),
            t1d(S.dfly_corr_lg, DType::F32, cfg.vocab),
            t2d(S.argmax_part_val, DType::F32, 64, 1),
            t2d(S.argmax_part_idx, DType::I32, 64, 1),
        };
        const uint32_t srfs[] = {0u};
        const int t_tags[] = {-1, -1, int(kTagAddrDflyCorrDst), -1, -1};
        const int s_tags[] = {int(kTagSrfDflyWriteDst)};
        sa.add_tpc(P, K.dfly_add_argmax, ts, srfs, 24u, s_lo, s_am0, t_tags, s_tags);
    }

    {
        const DirectTpcTensor ts[] = {
            t2d(S.dfly_corr_lg, DType::F32, cfg.vocab, 1),
            t2d(S.argmax_part_val, DType::F32, 64, 1),
            t2d(S.argmax_part_idx, DType::I32, 64, 1),
            t1d(S.argmax_idx + uint64_t(step) * 4ull, DType::I32, 1),
            t1d(S.argmax_val + uint64_t(step) * 4ull, DType::F32, 1),
        };
        const uint32_t srf1[] = {1u};
        sa.add_tpc(P, K.argmax_f32, ts, srf1, 1u, s_am0, -1);
    }

    P.prepare();
    return slot.get();
}

DirectPlan* Hy4Flash::Impl::get_or_build_dfly_sm_step_i(uint32_t step) {
    auto& slot = dfly_sm_step_plans[step];
    if (slot) return slot.get();
    slot = make_hy4_plan(*rt[1]);
    DirectPlan& P = *slot;
    SobAlloc sa;
    const auto& S = scr[1];
    const auto& K = tpc[1];

    const DirectTpcTensor ts[] = {
        t2d(S.dfly_corr_all + uint64_t(step) * uint64_t(cfg.vocab) * 4ull, DType::F32, cfg.vocab, 1),
        t2d(S.dfly_corr_all + uint64_t(step) * uint64_t(cfg.vocab) * 4ull, DType::F32, cfg.vocab, 1),
        t1d(S.argmax_val + uint64_t(step) * 4ull, DType::F32, 1),
        t1d(S.argmax_idx + uint64_t(step) * 4ull, DType::I32, 1),
        t2d(S.sm_part_z, DType::F32, 64, 1),
        t2d(S.sm_out_stats + uint64_t(step) * 64ull * 4ull, DType::F32, 64, 1),
        t1d(S.sm_out_tok + uint64_t(step) * 4ull, DType::I32, 1),
    };
    const int t_tags[] = {int(kTagAddrSmLogitsP), -1, -1, -1, -1, -1, -1};
    const uint32_t srf0[] = {0u, hy4_f32_bits(1.0f), 0u, 0u, 0u, 0u};
    const uint32_t srf2[] = {2u, hy4_f32_bits(1.0f), 0u, 0u, 0u, 0u};
    const int st0[] = {-1, int(kTagSrfSmInvT), -1, -1, -1, -1};
    const int st2[] = {-1, int(kTagSrfSmInvT), int(kTagSrfSmU), -1, -1, -1};

    const int s0 = sa.alloc();
    sa.add_tpc(P, K.softmax_sample_f32, ts, srf0, 24u, -1, s0, t_tags, st0);
    sa.add_tpc(P, K.softmax_sample_f32, ts, srf2, 1u,  s0, -1, t_tags, st2);
    P.prepare();
    return slot.get();
}

DirectPlan* Hy4Flash::Impl::get_or_build_dfly_emb_step(bool is_stoch, uint32_t prev_step) {
    auto& slot = dfly_emb_step_plans[is_stoch ? 1 : 0][prev_step];
    if (slot) return slot.get();
    slot = make_hy4_plan(*rt[1]);
    DirectPlan& P = *slot;
    SobAlloc sa;
    const auto& S = scr[1];
    const auto& K = tpc[1];

    const DirectTpcTensor ts[] = {
        t1d(is_stoch ? S.sm_out_tok : S.argmax_idx, DType::I32, 32),
        t2d(hw.embed_c1, DType::BF16, 3072, cfg.vocab),
        t1d(S.dfly_prev, DType::BF16, 3072),
    };
    const uint32_t srfs[] = {prev_step, cfg.vocab};
    sa.add_tpc(P, K.dfly_embed_lookup, ts, srfs, 24u, -1, -1);
    P.prepare();
    return slot.get();
}

DirectPlan* Hy4Flash::Impl::get_or_build_idx_rollback(int card) {
    auto& slot = idx_rb_plans[card];
    if (slot) return slot.get();
    slot = make_hy4_plan(*rt[card]);
    DirectPlan& P = *slot;
    SobAlloc sa;
    const auto& S = scr[card];
    const auto& K = tpc[card];
    const uint32_t l0 = (card == 0) ? 0u : split;
    const uint32_t l1 = (card == 0) ? split : cfg.num_layers;
    int sp_i = 0;
    for (uint32_t l = l0; l < l1; ++l) {
        if (cfg.is_swa[l]) continue;
        const auto& cl = lc[l];
        const DirectTpcTensor ts[] = {
            t2d(cl.idx_v8_tk,   DType::BF16, 128, 12),
            t2d(S.rb_cs_buf,    DType::F32,  64,  2),
            t2d(cl.idx_tail_tk, DType::BF16, 128, 4),
            t2d(cl.idx_tail_cs, DType::F32,  64,  2),
        };
        const uint32_t srfs[] = {0u, 1u};
        const int t_tags[] = {int(kTagAddrRbSrcBase) + sp_i, -1,
                              int(kTagAddrRbDstTkBase) + sp_i, int(kTagAddrRbDstCsBase) + sp_i};
        const int s_tags[] = {int(kTagSrfRbStreamOff), int(kTagSrfRbNewRem)};
        sa.add_tpc(P, K.idx_tail_rollback, ts, srfs, 1u, -1, -1, t_tags, s_tags);
        ++sp_i;
    }
    if (sp_i == 0) { slot.reset(); return nullptr; }
    P.prepare();
    return slot.get();
}

// ========================= Card-1 On-Device Exact Softmax Sampling Plans =========================

DirectPlan* Hy4Flash::Impl::get_or_build_sm_sample_1() {
    if (sm_sample_1_plan) return sm_sample_1_plan.get();
    sm_sample_1_plan = make_hy4_plan(*rt[1]);
    DirectPlan& P = *sm_sample_1_plan;
    SobAlloc sa;
    const auto& S = scr[1];
    const auto& K = tpc[1];

    const DirectTpcTensor ts[] = {
        t2d(S.logits, DType::F32, cfg.vocab, 1),
        t2d(S.logits, DType::F32, cfg.vocab, 1),
        t1d(S.argmax_val, DType::F32, 1),
        t1d(S.argmax_idx, DType::I32, 1),
        t2d(S.sm_part_z, DType::F32, 64, 1),
        t2d(S.sm_out_stats, DType::F32, 64, 1),
        t1d(S.sm_out_tok, DType::I32, 1),
    };
    const int t_tags[] = {int(kTagAddrSmLogitsP), -1, int(kTagAddrSmMaxP), int(kTagAddrSmTokIn), -1, -1, -1};
    const uint32_t srf0[] = {0u, hy4_f32_bits(1.0f), 0u, 0u, 0u, 0u};
    const uint32_t srf2[] = {2u, hy4_f32_bits(1.0f), 0u, 0u, 0u, 0u};
    const int st0[] = {-1, int(kTagSrfSmInvT), -1, -1, -1, -1};
    const int st2[] = {-1, int(kTagSrfSmInvT), int(kTagSrfSmU), -1, -1, -1};

    const int s0 = sa.alloc();
    sa.add_tpc(P, K.softmax_sample_f32, ts, srf0, 24u, -1, s0, t_tags, st0);
    sa.add_tpc(P, K.softmax_sample_f32, ts, srf2, 1u,  s0, -1, t_tags, st2);
    P.prepare();
    return sm_sample_1_plan.get();
}

DirectPlan* Hy4Flash::Impl::get_or_build_sm_verify_stats(uint32_t T) {
    auto& slot = (T == 4u) ? sm_verify_stats_t4 : ((T == 8u) ? sm_verify_stats_t8 : sm_verify_stats_t16);
    if (slot) return slot.get();
    slot = make_hy4_plan(*rt[1]);
    DirectPlan& P = *slot;
    SobAlloc sa;
    const auto& S = scr[1];
    const auto& K = tpc[1];

    const DirectTpcTensor ts[] = {
        t2d(S.logits, DType::F32, cfg.vocab, T),
        t2d(S.logits, DType::F32, cfg.vocab, 1),
        t1d(S.argmax_val, DType::F32, T),
        t1d(S.sm_tok_in, DType::I32, T),
        t2d(S.sm_part_z, DType::F32, 64, T),
        t2d(S.sm_out_stats, DType::F32, 64, T),
        t1d(S.sm_out_tok, DType::I32, T),
    };
    const int t_tags[] = {int(kTagAddrSmLogitsP), -1, int(kTagAddrSmMaxP), int(kTagAddrSmTokIn), -1, -1, -1};
    const uint32_t srf0[] = {0u, hy4_f32_bits(1.0f), 0u, 0u, 0u, 0u};
    const uint32_t srf1[] = {1u, hy4_f32_bits(1.0f), 0u, 0u, 0u, 0u};
    const int st0[] = {-1, int(kTagSrfSmInvT), -1, -1, -1, -1};
    const int st1[] = {-1, int(kTagSrfSmInvT), -1, -1, -1, -1};

    const int s0 = sa.alloc();
    sa.add_tpc(P, K.softmax_sample_f32, ts, srf0, 24u, -1, s0, t_tags, st0);
    sa.add_tpc(P, K.softmax_sample_f32, ts, srf1, T,   s0, -1, t_tags, st1);
    P.prepare();
    return slot.get();
}

DirectPlan* Hy4Flash::Impl::get_or_build_sm_residual() {
    if (sm_residual_plan) return sm_residual_plan.get();
    sm_residual_plan = make_hy4_plan(*rt[1]);
    DirectPlan& P = *sm_residual_plan;
    SobAlloc sa;
    const auto& S = scr[1];
    const auto& K = tpc[1];

    const DirectTpcTensor ts[] = {
        t2d(S.logits, DType::F32, cfg.vocab, 1),
        t2d(S.dfly_corr_all, DType::F32, cfg.vocab, 1),
        t1d(S.argmax_val, DType::F32, 1),
        t1d(S.argmax_idx, DType::I32, 1),
        t2d(S.sm_part_z, DType::F32, 64, 1),
        t2d(S.sm_out_stats, DType::F32, 64, 1),
        t1d(S.sm_out_tok, DType::I32, 1),
    };
    const int t_tags[] = {int(kTagAddrSmLogitsP), int(kTagAddrSmLogitsQ), int(kTagAddrSmMaxP), int(kTagAddrSmTokIn), -1, -1, -1};
    const uint32_t srf3[] = {3u, hy4_f32_bits(1.0f), 0u, 0u, 0u, 0u};
    const uint32_t srf4[] = {4u, hy4_f32_bits(1.0f), 0u, 0u, 0u, 0u};
    const int st[] = {-1, int(kTagSrfSmInvT), int(kTagSrfSmU), int(kTagSrfSmMaxQ), int(kTagSrfSmInvZp), int(kTagSrfSmInvZq)};

    const int s0 = sa.alloc();
    sa.add_tpc(P, K.softmax_sample_f32, ts, srf3, 24u, -1, s0, t_tags, st);
    sa.add_tpc(P, K.softmax_sample_f32, ts, srf4, 1u,  s0, -1, t_tags, st);
    P.prepare();
    return sm_residual_plan.get();
}

DirectPlan* Hy4Flash::Impl::get_or_build_tk_sample_1() {
    if (tk_sample_1_plan) return tk_sample_1_plan.get();
    tk_sample_1_plan = make_hy4_plan(*rt[1]);
    DirectPlan& P = *tk_sample_1_plan;
    SobAlloc sa;
    const auto& S = scr[1];
    const auto& K = tpc[1];

    // 1. Certified Top-K (P=6 -> 1536 candidates + exact max_m5/max_m1 bound)
    const DirectTpcTensor ts_tk[] = {
        t2d(S.dfly_corr_lg, DType::F32, cfg.vocab, 1),
        t1d(S.argmax_val, DType::F32, 64),
        t2d(S.argmax_val, DType::F32, 1, 1),
        t3d(S.tk_part_val, DType::F32, 256, 6, 1),
        t3d(S.tk_part_idx, DType::I32, 256, 6, 1),
        t3d(S.tk_part_meta, DType::F32, 64, 6, 1),
    };
    const int tk_tags[] = {int(kTagAddrSmLogitsP), -1, -1, -1, -1, -1};
    const uint32_t tk_srf[] = {0u, 6u};
    sa.add_tpc(P, K.logits_topk_f32, ts_tk, tk_srf, 6u, -1, -1, tk_tags);

    // 2. Exact full-vocab Z via softmax_sample_f32 (mode=0 -> mode=1)
    const DirectTpcTensor ts_sm[] = {
        t2d(S.dfly_corr_lg, DType::F32, cfg.vocab, 1),
        t2d(S.dfly_corr_lg, DType::F32, cfg.vocab, 1),
        t1d(S.argmax_val, DType::F32, 1),
        t1d(S.argmax_idx, DType::I32, 1),
        t2d(S.sm_part_z, DType::F32, 64, 1),
        t2d(S.sm_out_stats, DType::F32, 64, 1),
        t1d(S.sm_out_tok, DType::I32, 1),
    };
    const int sm_tags[] = {int(kTagAddrSmLogitsP), -1, int(kTagAddrSmMaxP), int(kTagAddrSmTokIn), -1, -1, -1};
    const uint32_t srf0[] = {0u, hy4_f32_bits(1.0f), 0u, 0u, 0u, 0u};
    const uint32_t srf1[] = {1u, hy4_f32_bits(1.0f), 0u, 0u, 0u, 0u};
    const int st[] = {-1, int(kTagSrfSmInvT), -1, -1, -1, -1};
    const int s0 = sa.alloc();
    sa.add_tpc(P, K.softmax_sample_f32, ts_sm, srf0, 24u, -1, s0, sm_tags, st);
    sa.add_tpc(P, K.softmax_sample_f32, ts_sm, srf1, 1u,  s0, -1, sm_tags, st);
    P.prepare();
    return tk_sample_1_plan.get();
}

DirectPlan* Hy4Flash::Impl::get_or_build_tk_verify(uint32_t T) {
    auto& slot = (T == 4u) ? tk_verify_t4 : ((T == 8u) ? tk_verify_t8 : tk_verify_t16);
    if (slot) return slot.get();
    slot = make_hy4_plan(*rt[1]);
    DirectPlan& P = *slot;
    SobAlloc sa;
    const auto& S = scr[1];
    const auto& K = tpc[1];
    const uint32_t Pn = (T == 4u) ? 6u : ((T == 8u) ? 3u : 2u);

    const DirectTpcTensor ts_tk[] = {
        t2d(S.logits, DType::F32, cfg.vocab, T),
        t1d(S.argmax_val, DType::F32, 64),
        t2d(S.argmax_val, DType::F32, 1, T),
        t3d(S.tk_part_val, DType::F32, 256, Pn, T),
        t3d(S.tk_part_idx, DType::I32, 256, Pn, T),
        t3d(S.tk_part_meta, DType::F32, 64, Pn, T),
    };
    const int tk_tags[] = {int(kTagAddrSmLogitsP), -1, -1, -1, -1, -1};
    const uint32_t tk_srf[] = {0u, Pn};
    sa.add_tpc(P, K.logits_topk_f32, ts_tk, tk_srf, Pn * T, -1, -1, tk_tags);

    const DirectTpcTensor ts_sm[] = {
        t2d(S.logits, DType::F32, cfg.vocab, T),
        t2d(S.logits, DType::F32, cfg.vocab, 1),
        t1d(S.argmax_val, DType::F32, T),
        t1d(S.argmax_idx, DType::I32, T),
        t2d(S.sm_part_z, DType::F32, 64, T),
        t2d(S.sm_out_stats, DType::F32, 64, T),
        t1d(S.sm_out_tok, DType::I32, T),
    };
    const int sm_tags[] = {int(kTagAddrSmLogitsP), -1, int(kTagAddrSmMaxP), int(kTagAddrSmTokIn), -1, -1, -1};
    const uint32_t srf0[] = {0u, hy4_f32_bits(1.0f), 0u, 0u, 0u, 0u};
    const uint32_t srf1[] = {1u, hy4_f32_bits(1.0f), 0u, 0u, 0u, 0u};
    const int st[] = {-1, int(kTagSrfSmInvT), -1, -1, -1, -1};
    const int s0 = sa.alloc();
    sa.add_tpc(P, K.softmax_sample_f32, ts_sm, srf0, 24u, -1, s0, sm_tags, st);
    sa.add_tpc(P, K.softmax_sample_f32, ts_sm, srf1, T,   s0, -1, sm_tags, st);
    P.prepare();
    return slot.get();
}

void Hy4Flash::debug_op_profile() {
    auto& st = *impl_;
    auto time_plan = [](DirectPlan& P, int warmup = 2, int iters = 6) -> double {
        P.prepare();
        for (int i = 0; i < warmup; ++i) P.run();
        double tot_us = 0.0;
        for (int i = 0; i < iters; ++i) tot_us += P.run();
        return (tot_us / double(iters)) * 1e-3;
    };
    auto bench_mme = [&](int c, const char* label, const std::string& name, uint64_t a, uint64_t b, uint64_t out, int rep = 1) {
        auto P_ptr = make_hy4_plan(*st.rt[c]); DirectPlan& P = *P_ptr;
        SobAlloc sa;
        const auto& tmpl = st.mme.get(name);
        for (int r = 0; r < rep; ++r) sa.add_mme(P, tmpl, a, b, out, -1, -1);
        double ms = time_plan(P);
        std::printf("  [MME] %-26s (x%-3d, %3zu descs): %7.3f ms\n", label, rep, tmpl.descs.size(), ms);
    };
    auto bench_tpc = [&](int c, const char* label, uint64_t isa, std::span<const DirectTpcTensor> ts,
                         std::span<const uint32_t> srfs, uint32_t grid0, int rep = 1) {
        auto P_ptr = make_hy4_plan(*st.rt[c]); DirectPlan& P = *P_ptr;
        SobAlloc sa;
        for (int r = 0; r < rep; ++r) sa.add_tpc(P, isa, ts, srfs, grid0, -1, -1);
        double ms = time_plan(P);
        std::printf("  [TPC] %-26s (x%-3d, g=%-6u): %7.3f ms\n", label, rep, grid0, ms);
    };

    // Init realistic non-zero scratch inputs on both cards via a quick 16-tok forward + populate pos/idx_sel/moe buffers
    {
        std::vector<int32_t> init_toks(16, 1234);
        forward_argmax(init_toks);
        // Fill realistic scattered 64K sel_idx for Sparse >2048 gather benchmark on Card 0!
        std::vector<int32_t> pos_h(4096);
        for (uint32_t i = 0; i < 4096; ++i) pos_h[i] = int32_t(64000u + i);
        std::vector<int32_t> sel_h(1024u * 2048u);
        for (uint32_t t = 0; t < 1024; ++t) {
            for (uint32_t i = 0; i < 512; ++i) {
                const int32_t g = int32_t(((t * 37u + i * 31u) % 15999u));
                sel_h[t * 2048u + i] = g * 4;
                sel_h[t * 2048u + 512 + i] = g * 4 + 1;
                sel_h[t * 2048u + 1024 + i] = g * 4 + 2;
                sel_h[t * 2048u + 1536 + i] = g * 4 + 3;
            }
        }
        st.rt[0]->pdma_h2d_sync(pos_h.data(), st.scr[0].pos, 1024u * 4u);
        st.rt[0]->pdma_h2d_sync(sel_h.data(), st.scr[0].idx_sel, sel_h.size() * 4u);
        st.rt[1]->pdma_h2d_sync(pos_h.data(), st.scr[1].pos, 1024u * 4u);
    }

    const uint32_t T = 1024u;
    // 1. SWA Layer (l=2 on Card 1 when LIMIT_LAYERS=4)
    {
        const uint32_t l = (st.cfg.num_layers > 2 && st.lw[2].is_swa) ? 2u : 0u;
        const auto& w = st.lw[l];
        const auto& lc = st.lc[l];
        const int c = w.card;
        const auto& S = st.scr[c];
        const auto& K = st.tpc[c];
        const uint32_t H = w.heads;
        std::printf("\n=== 1. SWA a_pre (l=%u, c=%d, H=%u, T=1024) ===\n", l, c, H);
        bench_mme(c, "pf1024_hc_proj",     "pf1024_hc_proj",     S.x_cur, w.attn_hc_fn, S.hc_dots);
        {
            const DirectTpcTensor ts[] = {
                t2d(S.x_cur, DType::BF16, 12288, T), t2d(S.hc_dots, DType::F32, 16, T),
                t1d(w.attn_hc_base, DType::F32, 8), t1d(w.attn_hc_sc, DType::F32, 2),
                t1d(w.in_norm, DType::BF16, 3072), t2d(S.post_hc, DType::F32, 64, T),
                t2d(S.h_bf16, DType::BF16, 3072, T), t2d(S.h_f8, DType::F8, 3072, T),
                t2d(S.h_xsc, DType::F32, 64, T), t2d(S.h_f32, DType::F32, 3072, T),
            };
            const uint32_t srfs[] = {hy4_f32_bits(st.cfg.rms_norm_eps), hy4_f32_bits(st.cfg.hc_eps), hy4_f32_bits(st.cfg.hc_mag), 1u, 0u};
            bench_tpc(c, "hc_pre_norm(f8)", K.hc_pre_norm, ts, srfs, T);
        }
        bench_mme(c, "pf1024_q_a",         "pf1024_q_a",         S.h_bf16, w.q_a, S.q_a_out);
        bench_mme(c, "pf1024_kv_a",        "pf1024_kv_a",        S.h_bf16, w.kv_a, S.kv_raw);
        bench_mme(c, "pf1024_sw_gate_f8",  "pf1024_sw_gate_f8",  S.h_f8, w.gate, S.gate_raw);
        {
            const DirectTpcTensor ts[] = {
                t2d(S.q_a_out, DType::BF16, 1024, T), t1d(w.q_a_norm, DType::BF16, 1024),
                t2d(S.q_resid_bf16, DType::BF16, 1024, T), t2d(S.q_resid_f8, DType::F8, 1024, T),
                t2d(S.q_resid_xsc, DType::F32, 64, T),
            };
            const uint32_t srfs[] = {hy4_f32_bits(st.cfg.rms_norm_eps), 2u};
            bench_tpc(c, "norm_q8", K.norm_q8, ts, srfs, T);
        }
        bench_mme(c, "pf1024_sw_qb_f8",    "pf1024_sw_qb_f8",    S.q_resid_f8, w.q_b, S.q_raw);
        {
            const DirectTpcTensor ts[] = {
                t2d(S.kv_raw, DType::BF16, 576, T), t1d(w.kv_a_norm, DType::BF16, 512),
                t2d(S.cos_lo_sw, DType::F32, 64, T), t2d(S.sin_lo_sw, DType::F32, 64, T),
                t1d(S.pos, DType::I32, T), t2d(lc.kv_cache, DType::BF16, 576, 2048), t2d(lc.kv_c_fast, DType::BF16, 512, 2048),
            };
            const uint32_t srfs[] = {hy4_f32_bits(st.cfg.rms_norm_eps), 1u, T};
            bench_tpc(c, "mla_kv_commit", K.mla_kv_commit, ts, srfs, T >> 1);
        }
        {
            const DirectTpcTensor ts[] = {
                t2d(S.q_raw, DType::BF16, H * 256u, T), t2d(S.q_resid_xsc, DType::F32, 64, T),
                t1d(w.q_b_sc, DType::F32, H * 256u), t2d(S.cos_hi_sw, DType::F32, 64, T), t2d(S.sin_hi_sw, DType::F32, 64, T),
                t3d(S.q_nope, DType::BF16, 384, T >> 1, H), t3d(S.q_rope, DType::BF16, 128, T >> 1, H),
            };
            const uint32_t srfs[] = {1u, 1u};
            bench_tpc(c, "mla_q_prep(64H,t_out)", K.mla_q_prep, ts, srfs, T >> 1);
        }
        bench_mme(c, "pf1024_sw_qabs",     "pf1024_sw_qabs",     S.q_nope, w.w_uk, S.q_abs);

        std::printf("\n=== 2. SWA a_p2 (l=%u, ring S=640, T=1024: QT=64 x16 vs QT=128 x8) ===\n", l);
        const uint64_t sb = S.attn_sram_base;
        {
            const DirectTpcTensor ts[] = {
                t2d(lc.kv_cache, DType::BF16, 576, 2048), t2d(S.idx_sel, DType::I32, 640, 1),
                t3d(sb, DType::BF16, 576, 640, 1), t3d(sb + (768ull << 10), DType::BF16, 512, 640, 1),
            };
            const uint32_t srfs[] = {0u, 100u, 640u, 0u};
            bench_tpc(c, "swa_gather_kv(m0)", K.mla_gather_kv, ts, srfs, 320u, 16);
        }
        {
            const DirectTpcTensor ts[] = {
                t3d(S.q_abs, DType::BF16, 512, T, H), t3d(S.q_rope, DType::BF16, 64, T, H),
                t3d(sb + (1536ull << 10), DType::BF16, 576, 64, H),
            };
            const uint32_t srfs[] = {0u, 0u};
            bench_tpc(c, "swa_q_concat(QT=64)", K.mla_q_concat, ts, srfs, (64u * H) >> 1, 16);
        }
        bench_mme(c, "pf64_sw_qk_640_bf",  "pf64_sw_qk_640_bf",  sb + (1536ull << 10), sb, sb + (6ull << 20), 16);
        bench_mme(c, "pf128_sw_qk_640_bf", "pf128_sw_qk_640_bf", sb + (1536ull << 10), sb, sb + (10ull << 20), 8);
        {
            const DirectTpcTensor ts[] = {
                t3d(sb + (6ull << 20), DType::BF16, 640, 64, H),
                t1d(w.sinks, DType::F32, H), t1d(S.pos, DType::I32, T),
                t3d(sb + (11ull << 20), DType::BF16, 640, 64, H),
            };
            const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 1u, 63500u, 640u, 0u, 0u};
            bench_tpc(c, "swa_pf_softmax(old,2H)", K.pf_mla_softmax_sink, ts, srfs, 64u * H, 16);
        }
        {
            const DirectTpcTensor ts[] = {
                t3d(sb + (6ull << 20), DType::BF16, 640, 64, H),
                t1d(w.sinks, DType::F32, H), t1d(S.pos, DType::I32, T),
                t3d(sb + (6ull << 20), DType::BF16, 640, 64, H),
            };
            const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 63500u, 640u, 0u};
            bench_tpc(c, "swa_pf_softmax(NEW,4H)", K.pf_swa_softmax, ts, srfs, 64u * 16u, 16);
        }
        bench_mme(c, "pf64_sw_pv_640",     "pf64_sw_pv_640",     sb + (11ull << 20), sb + (768ull << 10), sb + (16ull << 20), 16);
        bench_mme(c, "pf128_sw_pv_640",    "pf128_sw_pv_640",    sb + (10ull << 20), sb + (768ull << 10), sb + (20ull << 20), 8);
        {
            const DirectTpcTensor ts[] = {
                t3d(sb + (16ull << 20), DType::BF16, 512, 64, H), t3d(S.ctx_full, DType::BF16, 512, T, H),
            };
            const uint32_t srfs[] = {0u, 0u};
            bench_tpc(c, "swa_ctx_copy(QT=64)", K.ctx_transpose, ts, srfs, 64u * H, 16);
        }

        std::printf("\n=== 3. SWA a_post (l=%u, T=1024) ===\n", l);
        bench_mme(c, "pf1024_sw_vout",     "pf1024_sw_vout",     S.ctx_full, w.w_uv, S.v_out);
        {
            const DirectTpcTensor ts[] = {
                t3d(S.v_out, DType::BF16, 256, T, H), t2d(S.gate_raw, DType::BF16, H * 256u, T),
                t2d(S.h_xsc, DType::F32, 64, T), t1d(w.gate_sc_bf, DType::BF16, H * 256u),
                t2d(S.o_in_bf16, DType::BF16, H * 256u, T), t2d(S.o_in_f8, DType::F8, H * 256u, T),
                t2d(S.o_in_xsc, DType::F32, 64, T),
            };
            const uint32_t srfs[] = {2u, 1u};
            bench_tpc(c, "mla_gate_o(64H,bf16)", K.mla_gate_o, ts, srfs, T);
        }
        bench_mme(c, "pf1024_sw_o_f8",     "pf1024_sw_o_f8",     S.o_in_f8, w.o_proj, S.attn_out);
        bench_mme(c, "pf2048_sw_o_f8/2",   "pf2048_sw_o_f8",     S.o_in_f8, w.o_proj, S.attn_out);
        {
            const DirectTpcTensor ts[] = {
                t2d(S.attn_out, DType::BF16, 3072, T), t2d(S.attn_out, DType::BF16, 3072, T),
                t2d(S.o_in_xsc, DType::F32, 64, T), t1d(w.o_sc, DType::F32, 3072),
                t1d(w.post_proj_norm, DType::BF16, 3072), t2d(S.post_hc, DType::F32, 64, T),
                t2d(S.x_cur, DType::BF16, 12288, T), t2d(S.x_cur, DType::BF16, 12288, T),
                t2d(S.pp_i8, DType::I8, 12288, T), t2d(S.pp_sc, DType::F32, 64, T),
            };
            const uint32_t srfs[] = {hy4_f32_bits(st.cfg.rms_norm_eps), 1u, 0u, 0u};
            bench_tpc(c, "hc_post_norm(attn)", K.hc_post_norm, ts, srfs, T);
        }
        bench_mme(c, "pf1024_moe_gate",    "pf1024_moe_gate",    S.h_f32, w.router_w, S.router_logits);
        bench_mme(c, "pf1024_moe_pre",     "pf1024_moe_pre",     S.h_bf16, w.pre_proj, S.moe_lat);
        bench_mme(c, "pf1024_sh_gu",       "pf1024_sh_gu",       S.h_bf16, w.sh_gu, S.sh_gu);
        bench_mme(c, "pf1024_sh_dn",       "pf1024_sh_dn",       S.sh_act, w.sh_dn, S.sh_out);
        {
            const DirectTpcTensor ts[] = {
                t2d(S.router_logits, DType::F32, 512, T), t1d(w.router_bias, DType::F32, 512),
                t2d(S.moe_idx, DType::I32, 16, T), t2d(S.moe_rw, DType::F32, 64, T),
            };
            const uint32_t srfs[] = {hy4_f32_bits(st.cfg.routed_scale)};
            bench_tpc(c, "route512_top16", K.route512_top16, ts, srfs, T);
        }
        {
            const DirectTpcTensor ts[] = {
                t2d(S.moe_lat, DType::BF16, 1536, T), t2d(S.moe_lat_f8, DType::F8, 1536, T), t2d(S.moe_lat_sc, DType::F32, 64, T),
            };
            bench_tpc(c, "quant_f8(1536)", K.quant_f8, ts, {}, T);
        }
        {
            const DirectTpcTensor ts[] = {t2d(S.sh_gu, DType::BF16, 3072, T), t2d(S.sh_act, DType::BF16, 1536, T)};
            bench_tpc(c, "swiglu(sh)", K.swiglu, ts, {}, T * 12u);
        }
    }

    // 4. SPA Layer (l=1 on Card 0): Engram + a_idx @ 64K + a_p2 >2048!
    {
        const uint32_t l = 1u;
        const auto& w = st.lw[l];
        const auto& lc = st.lc[l];
        const int c = w.card;
        const auto& S = st.scr[c];
        const auto& K = st.tpc[c];
        const uint32_t H = w.heads;
        const uint64_t sb = S.attn_sram_base;
        std::printf("\n=== 4. SPA a_idx @ 64K (G=16384, T=1024, QT=64 x16) ===\n");
        bench_mme(c, "pf64_idx_sc_16384", "pf64_idx_sc_16384", S.idx_q, lc.idx_k_cache, S.idx_raw, 16);
        {
            const DirectTpcTensor ts[] = {
                t3d(S.idx_raw, DType::F32, 16384, 16, 64), t3d(S.idx_raw, DType::BF16, 16384, 16, 64),
                t2d(S.idx_iw_f32, DType::F32, 64, 64), t1d(S.pos, DType::I32, 64),
                t2d(S.idx_g_sc, DType::I16, st.g_cap, 64),
            };
            const uint32_t srfs[] = {0u, 1u, 0u};
            bench_tpc(c, "idx_score_reduce", K.idx_score_reduce, ts, srfs, 64u * 128u, 16);
        }
        {
            const DirectTpcTensor ts[] = {
                t2d(S.idx_g_sc, DType::I16, st.g_cap, 64), t1d(S.pos, DType::I32, 64),
                t2d(S.idx_sel, DType::I32, 2048, 64),
            };
            const uint32_t srfs[] = {16000u, 0u};
            bench_tpc(c, "idx_topk511(16K)", K.idx_topk511, ts, srfs, 64u, 16);
        }

        std::printf("\n=== 5. SPA >2048 a_p2 (l=1, T=1024: QT=16 x64 vs QT=32 x32 vs B=8 x128!) ===\n");
        {
            const DirectTpcTensor ts[] = {
                t2d(lc.kv_cache, DType::BF16, 2304, st.cap >> 2), t2d(S.idx_sel, DType::I32, 2048, 64),
                t3d(sb, DType::BF16, 2304, 512, 1), t3d(sb, DType::BF16, 2304, 512, 1),
            };
            auto P_ptr = make_hy4_plan(*st.rt[c]); DirectPlan& P = *P_ptr; SobAlloc sa;
            for (int r = 0; r < 16; ++r) {
                const uint32_t srfs_r[] = {5u, 0u, 2048u, uint32_t(r)};
                sa.add_tpc(P, K.mla_gather_kv, ts, srfs_r, 512u, -1, -1);
            }
            std::printf("  [TPC] %-26s (x64  est)    : %7.3f ms\n", "spa_gather_kv(m5,QT16)", time_plan(P) * 4.0);
        }
        {
            const DirectTpcTensor ts[] = {
                t3d(S.q_abs, DType::BF16, 512, T, H), t3d(S.q_rope, DType::BF16, 64, T, H),
                t3d(sb + (2560ull << 10), DType::BF16, 576, 16, H),
            };
            auto P_ptr = make_hy4_plan(*st.rt[c]); DirectPlan& P = *P_ptr; SobAlloc sa;
            for (int r = 0; r < 16; ++r) {
                const uint32_t srfs_r[] = {0u, uint32_t(r * 16)};
                sa.add_tpc(P, K.mla_q_concat, ts, srfs_r, (16u * H) >> 1, -1, -1);
            }
            std::printf("  [TPC] %-26s (x64  est)    : %7.3f ms\n", "spa_q_concat(QT16)", time_plan(P) * 4.0);
        }
        {
            auto P_ptr = make_hy4_plan(*st.rt[c]); DirectPlan& P = *P_ptr; SobAlloc sa;
            const auto& t16 = st.mme.get("pf16_sp_qk_2048_bf");
            for (int r = 0; r < 16; ++r) sa.add_mme(P, t16, sb + (2560ull << 10), sb, sb + (3328ull << 10), -1, -1);
            std::printf("  [MME] %-26s (x64  est)    : %7.3f ms\n", "pf16_sp_qk_2048_bf(SR)", time_plan(P) * 4.0);
        }
        {
            auto P_ptr = make_hy4_plan(*st.rt[c]); DirectPlan& P = *P_ptr; SobAlloc sa;
            const auto& t16 = st.mme.get("pf16_sp_qk_2048_bf");
            for (int r = 0; r < 16; ++r) sa.add_mme(P, t16, S.q_full_sp + uint64_t(r) * 16ull * 32ull * 576ull * 2ull, sb, sb + (3328ull << 10), -1, -1);
            std::printf("  [MME] %-26s (x64  est)    : %7.3f ms\n", "pf16_sp_qk_2048_bf(HB)", time_plan(P) * 4.0);
        }
        {
            const DirectTpcTensor ts[] = {
                t3d(sb + (3328ull << 10), DType::BF16, 2048, 16, H),
                t1d(w.sinks, DType::F32, H), t1d(S.pos, DType::I32, T),
                t3d(sb + (5376ull << 10), DType::BF16, 2048, 16, H),
            };
            auto P_ptr = make_hy4_plan(*st.rt[c]); DirectPlan& P = *P_ptr; SobAlloc sa;
            for (int r = 0; r < 16; ++r) {
                const uint32_t srfs_r[] = {hy4_f32_bits(0.0625f), 4u, 0u, 2048u, 0u, uint32_t(r * 16)};
                sa.add_tpc(P, K.pf_mla_softmax_sink, ts, srfs_r, 16u * H, -1, -1);
            }
            std::printf("  [TPC] %-26s (x64  est)    : %7.3f ms\n", "spa_pf_softmax(old,2H)", time_plan(P) * 4.0);
        }
        {
            const DirectTpcTensor ts[] = {
                t3d(sb + (9ull << 20), DType::BF16, 2048, 16, 4u * H),
                t1d(w.sinks, DType::F32, H), t1d(S.pos, DType::I32, T),
                t3d(sb + (9ull << 20), DType::BF16, 2048, 16, 4u * H),
            };
            auto P_ptr = make_hy4_plan(*st.rt[c]); DirectPlan& P = *P_ptr; SobAlloc sa;
            for (int r = 0; r < 16; ++r) {
                const uint32_t srfs_r[] = {hy4_f32_bits(0.0625f), uint32_t(r * 64)};
                sa.add_tpc(P, K.pf_spa_softmax, ts, srfs_r, 4u * 16u * 8u, -1, -1);
            }
            std::printf("  [TPC] %-26s (x16Q=64T)    : %7.3f ms\n", "spa_pf_softmax(NEW,4HQ)", time_plan(P));
        }
        {
            auto P_ptr = make_hy4_plan(*st.rt[c]); DirectPlan& P = *P_ptr; SobAlloc sa;
            for (int r = 0; r < 16; ++r) sa.add_mme(P, st.tmpl_pf16_pv_s576, sb + (5376ull << 10), sb, sb + (7424ull << 10), -1, -1);
            std::printf("  [MME] %-26s (x64  est)    : %7.3f ms\n", "pf16_sp_pv_s576(SR)", time_plan(P) * 4.0);
        }
        {
            auto P_ptr = make_hy4_plan(*st.rt[c]); DirectPlan& P = *P_ptr; SobAlloc sa;
            for (int r = 0; r < 16; ++r) sa.add_mme(P, st.tmpl_pf16_pv_s576, sb + (5376ull << 10), sb, S.ctx_sp + uint64_t(r) * 16ull * 32ull * 512ull * 2ull, -1, -1);
            std::printf("  [MME] %-26s (x64  est)    : %7.3f ms\n", "pf16_sp_pv_s576(HB)", time_plan(P) * 4.0);
        }
        {
            const DirectTpcTensor ts[] = {
                t3d(sb + (7424ull << 10), DType::BF16, 512, 16, H), t3d(S.ctx_full, DType::BF16, 512, T, H),
            };
            auto P_ptr = make_hy4_plan(*st.rt[c]); DirectPlan& P = *P_ptr; SobAlloc sa;
            for (int r = 0; r < 16; ++r) {
                const uint32_t srfs_r[] = {0u, uint32_t(r * 16)};
                sa.add_tpc(P, K.ctx_transpose, ts, srfs_r, 16u * H, -1, -1);
            }
            std::printf("  [TPC] %-26s (x64  est)    : %7.3f ms\n", "spa_ctx_copy(QT16)", time_plan(P) * 4.0);
        }
        {
            auto P_ptr = make_hy4_plan(*st.rt[c]); DirectPlan& P = *P_ptr; SobAlloc sa;
            const auto& t32 = st.mme.get("pf32_sp_qk_2048_bf");
            for (int r = 0; r < 8; ++r) sa.add_mme(P, t32, sb + (2560ull << 10), sb, sb + (4ull << 20), -1, -1);
            std::printf("  [MME] %-26s (x32  est)    : %7.3f ms\n", "pf32_sp_qk_2048_bf(SR)", time_plan(P) * 4.0);
        }
        {
            auto P_ptr = make_hy4_plan(*st.rt[c]); DirectPlan& P = *P_ptr; SobAlloc sa;
            const auto& t32 = st.mme.get("pf32_sp_pv_2048");
            for (int r = 0; r < 8; ++r) sa.add_mme(P, t32, sb + (8ull << 20), sb, S.ctx_sp + uint64_t(r) * 32ull * 32ull * 512ull * 2ull, -1, -1);
            std::printf("  [MME] %-26s (x32  est)    : %7.3f ms\n", "pf32_sp_pv_2048(HB)", time_plan(P) * 4.0);
        }
        {
            const DirectTpcTensor ts[] = {
                t3d(S.q_abs, DType::BF16, 512, T, H), t3d(S.q_rope, DType::BF16, 64, T, H),
                t3d(S.q_full_sp, DType::BF16, 576, H, T),
            };
            const uint32_t srfs[] = {1u, 0u};
            bench_tpc(c, "spa_q_concat(1-shot)", K.mla_q_concat, ts, srfs, (T * H) >> 1);
        }
        {
            const DirectTpcTensor ts[] = {
                t3d(S.ctx_sp, DType::BF16, 512, H, T), t3d(S.ctx_full, DType::BF16, 512, T, H),
            };
            const uint32_t srfs[] = {1u, 0u};
            bench_tpc(c, "spa_ctx_trans(1-shot)", K.ctx_transpose, ts, srfs, T * H);
        }

        // 6. MoE pf_b @ T=4096 (R=65536 = 512 experts x 128 rows)
        std::printf("\n=== 6. MoE pf_b @ T=4096 (R=65536 = 512E x 128 rows) ===\n");
        std::vector<int32_t> eoff(1040, 0), trows(4096 * 16), midx(4096 * 16, 0);
        for (uint32_t e = 0; e <= 512; ++e) eoff[e] = int32_t(e * 128u);
        eoff[513] = 0; eoff[514] = 16384; eoff[515] = 32768; eoff[516] = 49152; eoff[517] = 65536;
        eoff[518] = 0; eoff[519] = 128;   eoff[520] = 256;   eoff[521] = 384;   eoff[522] = 512;
        eoff[524] = 4096;
        for (uint32_t e = 0; e < 512; ++e) eoff[528 + e] = 128;
        for (uint32_t t = 0; t < 4096; ++t) {
            for (uint32_t j = 0; j < 16; ++j) {
                uint32_t e = (t * 7u + j * 31u) & 511u;
                trows[t * 16 + j] = int32_t(e * 128u + (t & 127u));
                midx[t * 16 + j] = int32_t(e);
            }
        }
        st.rt[c]->pdma_h2d_sync(eoff.data(),  S.pf_exp_off,  1040u * 4u);
        st.rt[c]->pdma_h2d_sync(trows.data(), S.pf_tok_rows, 4096u * 16u * 4u);
        st.rt[c]->pdma_h2d_sync(midx.data(),  S.moe_idx,     4096u * 16u * 4u);

        {
            const DirectTpcTensor ts[] = {
                t2d(S.moe_lat_f8, DType::F8, 1536, 4096), t2d(S.moe_lat_sc, DType::F32, 64, 4096),
                t2d(S.pf_tok_rows, DType::I32, 16, 4096), t1d(S.pf_exp_off, DType::I32, 1040),
                t2d(S.pf_lat_f8, DType::F8, 1536, Hy4CardScratch::kMaxR), t2d(S.pf_lat_sc, DType::F32, 64, Hy4CardScratch::kMaxR),
            };
            const uint32_t srfs[] = {0xFFFFFFFFu};
            bench_tpc(c, "pf_moe_gather_q8(65K)", K.pf_moe_gather_q8, ts, srfs, 24u);
        }
        {
            // Benchmark pure W1 (512 x M=128) and W2 (512 x M=128) via dyn_moe!
            auto& dyn = *st.dyn_moe[c];
            dyn.reset();
            std::vector<DirectMmeJob> jw1, jw2, jw1_sp;
            for (uint32_t e = 0; e < 512; ++e) {
                uint64_t r = uint64_t(e) * 128ull;
                jw1.push_back({st.tmpl_w1[16], S.pf_lat_f8 + r * 1536ull, w.w1_f8 + uint64_t(e) * 1536ull * 3072ull, S.pf_gu_raw + r * 3072ull * 2ull, 0});
                jw2.push_back({st.tmpl_w2[16], S.pf_act_f8 + r * 1536ull, w.w2_f8 + uint64_t(e) * 1536ull * 1536ull, S.pf_y_raw + r * 1536ull * 2ull, 0});
                jw1_sp.push_back(jw1.back());
                if (e < 210u) jw1_sp.push_back({st.tmpl_w1[23], S.pf_lat_f8 + r * 1536ull, w.w1_f8 + uint64_t(e) * 1536ull * 3072ull, S.pf_gu_raw + r * 3072ull * 2ull, 0});
            }
            const uint32_t sb_abs = st.rt[c]->sob_base();
            const uint32_t cr0 = dyn.set_stage(0, jw1, false, 0, 3, sb_abs + 0);
            const uint32_t cr1 = dyn.set_stage(1, jw2, false, 0, 3, sb_abs + 1);
            const uint32_t cr2 = dyn.set_stage(2, jw1_sp, false, 0, 3, sb_abs + 2);
            dyn.upload();
            auto bench_dyn = [&](const char* lbl, uint32_t stg, uint32_t cr) {
                DirectPlan P(*st.rt[c]);
                P.add_dyn_mme(&dyn, stg, -1, int(stg));
                P.set_next_dyn_wait(0);
                // Dummy 1-WI quant_f8 or zero-cost wait? Better: signal chain_sob via tiny TPC wait!
                const DirectTpcTensor ts_d[] = {
                    t2d(S.moe_lat, DType::BF16, 1536, 1), t2d(S.moe_lat_f8, DType::F8, 1536, 1), t2d(S.moe_lat_sc, DType::F32, 64, 1),
                };
                P.add_tpc_grid(K.quant_f8, ts_d, {}, {1, 1, 1, 1, 1}, 0, 1, int(stg), cr, -1, 0x2);
                P.prepare();
                P.set_dyn_wait(0, cr);
                std::printf("  [MME] %-26s               : %7.3f ms\n", lbl, time_plan(P));
            };
            bench_dyn("moe_w1_f8(512xM128)",    0, cr0);
            bench_dyn("moe_w1_f8(split722)",      2, cr2);
            bench_dyn("moe_w2_f8(512xM128)",      1, cr1);
        }
        {
            const DirectTpcTensor ts[] = {
                t2d(S.pf_gu_raw, DType::BF16, 3072, Hy4CardScratch::kMaxR), t2d(S.pf_lat_sc, DType::F32, 64, Hy4CardScratch::kMaxR),
                t2d(w.w1_sc_bf, DType::BF16, 3072, 512), t1d(S.pf_exp_off, DType::I32, 1040),
                t2d(S.pf_act_f8, DType::F8, 1536, Hy4CardScratch::kMaxR), t2d(S.pf_act_sc, DType::F32, 64, Hy4CardScratch::kMaxR),
            };
            const uint32_t srfs[] = {hy4_f32_bits(st.cfg.swiglu_limit), 0xFFFFFFFFu};
            bench_tpc(c, "pf_moe_swiglu_q8(65K)", K.pf_moe_swiglu_q8, ts, srfs, 24u);
        }
        {
            const DirectTpcTensor ts[] = {
                t2d(S.pf_y_raw, DType::BF16, 1536, Hy4CardScratch::kMaxR), t2d(S.pf_act_sc, DType::F32, 64, Hy4CardScratch::kMaxR),
                t2d(w.w2_sc_bf, DType::BF16, 1536, 512), t2d(S.pf_tok_rows, DType::I32, 16, 4096),
                t2d(S.moe_idx, DType::I32, 16, 4096), t2d(S.moe_rw, DType::F32, 64, 4096),
                t2d(S.moe_lat_out, DType::BF16, 1536, 4096),
            };
            bench_tpc(c, "pf_moe_scatter_add(4K)", K.pf_moe_scatter_add, ts, {}, 4096u);
        }
        bench_mme(c, "pf4096_moe_post", "pf4096_moe_post", S.moe_lat_out, w.post_proj, S.moe_out);
        {
            const DirectTpcTensor ts[] = {
                t2d(S.moe_out, DType::BF16, 3072, 4096), t2d(S.sh_out, DType::BF16, 3072, 4096),
                t2d(S.h_xsc, DType::F32, 64, 4096), t1d(S.h_xsc, DType::F32, 3072),
                t1d(w.post_ffn_norm, DType::BF16, 3072), t2d(S.post_hc, DType::F32, 64, 4096),
                t2d(S.x_cur, DType::BF16, 12288, 4096), t2d(S.x_cur, DType::BF16, 12288, 4096),
                t2d(S.pp_i8, DType::I8, 12288, 4096), t2d(S.pp_sc, DType::F32, 64, 4096),
            };
            const uint32_t srfs[] = {hy4_f32_bits(st.cfg.rms_norm_eps), 0u, 1u, 0u};
            bench_tpc(c, "hc_post_norm(ffn,4K)", K.hc_post_norm, ts, srfs, 4096u);
        }

        // 7. Decode T=8 TPC MoE Breakdown (U=75 unique experts, realistic cnt distribution!)
        std::printf("\n=== 7. Decode T=8 TPC MoE Breakdown (l=1, U=75) ===\n");
        std::vector<int32_t> d_idx(8 * 16, 0);
        for (int t = 0; t < 8; ++t)
            for (int j = 0; j < 16; ++j)
                d_idx[t * 16 + j] = (t < 4) ? ((t * 10 + j) % 75) : ((t * 11 + j * 3) % 75);
        st.rt[c]->pdma_h2d_sync(d_idx.data(), S.moe_idx, d_idx.size() * 4u);
        {
            const DirectTpcTensor ts[] = {
                t2d(S.moe_idx, DType::I32, 16, 8), t1d(S.u_exp, DType::I32, 129),
                t1d(S.u_cnt, DType::I32, 128), t2d(S.u_tok, DType::I32, 4, 128), t2d(S.u_slot, DType::I32, 4, 128),
            };
            const uint32_t srfs[] = {8u};
            bench_tpc(c, "moe_plan_dec(T=8)", K.moe_plan_dec, ts, srfs, 1u);
        }
        {
            const DirectTpcTensor ts[] = {
                t2d(S.moe_lat_f8, DType::F8, 1536, 8), t2d(S.moe_lat_sc, DType::F32, 64, 8),
                t1d(S.u_exp, DType::I32, 129), t1d(S.u_cnt, DType::I32, 128),
                t2d(S.u_tok, DType::I32, 4, 128), t2d(S.u_slot, DType::I32, 4, 128),
                t3d(w.w1_f8, DType::F8, 3072, 1536, 512), t2d(w.w1_sc_tpc, DType::F32, 3072, 512),
                t3d(S.dec_act_f8, DType::F8, 1536, 16, 8), t4d(S.dec_act_sc, DType::F32, 64, 6, 16, 8),
            };
            const uint32_t srfs[] = {hy4_f32_bits(st.cfg.swiglu_limit)};
            bench_tpc(c, "moe_up_f8(T=8)", K.moe_up_f8, ts, srfs, 24u);
        }
        {
            const DirectTpcTensor ts[] = {
                t3d(S.dec_act_f8, DType::F8, 1536, 16, 8), t4d(S.dec_act_sc, DType::F32, 64, 6, 16, 8),
                t1d(S.u_exp, DType::I32, 129), t1d(S.u_cnt, DType::I32, 128),
                t2d(S.u_tok, DType::I32, 4, 128), t2d(S.u_slot, DType::I32, 4, 128),
                t3d(w.w2_f8, DType::F8, 1536, 1536, 512), t2d(w.w2_sc_tpc, DType::F32, 1536, 512),
                t3d(S.dec_ys, DType::BF16, 1536, 16, 8),
            };
            bench_tpc(c, "moe_dn_f8(T=8)", K.moe_dn_f8, ts, {}, 24u);
        }
        {
            const DirectTpcTensor ts[] = {
                t3d(S.dec_ys, DType::BF16, 1536, 16, 8), t2d(S.moe_rw, DType::F32, 64, 8), t2d(S.moe_lat_out, DType::BF16, 1536, 8),
            };
            bench_tpc(c, "moe_combine(T=8)", K.moe_combine, ts, {}, 96u);
        }
        bench_mme(c, "v8_moe_post", "v8_moe_post", S.moe_lat_out, w.post_proj, S.moe_out);
    }

    // 8. Decode T=8 SWA Half-A + Half-B (2-stage vs 4-stage) op-by-op breakdown!
    {
        const uint32_t l = (st.cfg.num_layers > 2 && st.lw[2].is_swa) ? 2u : 0u;
        const auto& w = st.lw[l];
        const auto& lc = st.lc[l];
        const int c = w.card;
        const auto& S = st.scr[c];
        const auto& K = st.tpc[c];
        const uint32_t H = w.heads;
        const uint32_t Td = 8u;
        std::printf("\n=== 8. Decode T=8 SWA Half-A & MME-MoE Breakdown (l=%u, H=%u) ===\n", l, H);
        bench_mme(c, "v8_hc_proj",     "v8_hc_proj",     S.x_cur, w.attn_hc_fn, S.hc_dots);
        {
            const DirectTpcTensor ts[] = {
                t2d(S.x_cur, DType::BF16, 12288, Td), t2d(S.hc_dots, DType::F32, 16, Td),
                t1d(w.attn_hc_base, DType::F32, 8), t1d(w.attn_hc_sc, DType::F32, 2),
                t1d(w.in_norm, DType::BF16, 3072), t2d(S.post_hc, DType::F32, 64, Td),
                t2d(S.h_bf16, DType::BF16, 3072, Td), t2d(S.h_f8, DType::F8, 3072, Td),
                t2d(S.h_xsc, DType::F32, 64, Td), t2d(S.h_f32, DType::F32, 3072, Td),
            };
            const uint32_t srfs[] = {hy4_f32_bits(st.cfg.rms_norm_eps), hy4_f32_bits(st.cfg.hc_eps), hy4_f32_bits(st.cfg.hc_mag), 1u, 0u};
            bench_tpc(c, "v8_hc_pre_norm(f8)", K.hc_pre_norm, ts, srfs, Td);
        }
        bench_mme(c, "v8_q_a",         "v8_q_a",         S.h_bf16, w.q_a, S.q_a_out);
        bench_mme(c, "v8_kv_a",        "v8_kv_a",        S.h_bf16, w.kv_a, S.kv_raw);
        bench_mme(c, "v8_sw_gate_f8",  "v8_sw_gate_f8",  S.h_f8, w.gate, S.gate_raw);
        bench_mme(c, "v8_sw_qb_f8",    "v8_sw_qb_f8",    S.q_resid_f8, w.q_b, S.q_raw);
        bench_mme(c, "v8_sw_qabs",     "v8_sw_qabs",     S.q_nope, w.w_uk, S.q_abs);
        {
            const DirectTpcTensor ts[] = {
                t2d(lc.kv_cache, DType::BF16, 576, 2048), t2d(S.idx_sel, DType::I32, 640, 1),
                t3d(S.kv_gather_full, DType::BF16, 576, 640, 1), t3d(S.kv_gather_c, DType::BF16, 512, 640, 1),
            };
            const uint32_t srfs[] = {0u, 0u, 640u, 0u};
            bench_tpc(c, "v8_swa_gather(640)", K.mla_gather_kv, ts, srfs, 320u);
        }
        bench_mme(c, "v8_sw_qk_640",   "v8_sw_qk_640",   S.q_full_sub, S.kv_gather_full, S.scores);
        {
            const DirectTpcTensor ts[] = {
                t3d(S.scores, DType::F32, 640, Td, H), t3d(S.scores, DType::BF16, 640, Td, H),
                t1d(w.sinks, DType::F32, H), t1d(S.pos, DType::I32, Td),
                t2d(S.idx_sel, DType::I32, 640, Td), t3d(S.probs, DType::BF16, 640, Td, H),
            };
            const uint32_t srfs[] = {hy4_f32_bits(0.0625f), 1u, 0u, 640u, 0u, 0u, 0u};
            bench_tpc(c, "v8_swa_softmax(f32)", K.mla_softmax_sink, ts, srfs, Td * H);
        }
        bench_mme(c, "v8_sw_pv_640",   "v8_sw_pv_640",   S.probs, S.kv_gather_c, S.ctx_full);
        bench_mme(c, "v8_sw_vout",     "v8_sw_vout",     S.ctx_full, w.w_uv, S.v_out);
        {
            const DirectTpcTensor ts[] = {
                t3d(S.v_out, DType::BF16, 256, Td, H), t2d(S.gate_raw, DType::BF16, H * 256u, Td),
                t2d(S.h_xsc, DType::F32, 64, Td), t1d(w.gate_sc_bf, DType::BF16, H * 256u),
                t2d(S.o_in_bf16, DType::BF16, H * 256u, Td), t2d(S.o_in_f8, DType::F8, H * 256u, Td),
                t2d(S.o_in_xsc, DType::F32, 64, Td),
            };
            const uint32_t srfs[] = {2u, 1u};
            bench_tpc(c, "v8_mla_gate_o(64H)", K.mla_gate_o, ts, srfs, Td);
        }
        bench_mme(c, "v8_sw_o_f8",     "v8_sw_o_f8",     S.o_in_f8, w.o_proj, S.attn_out);
        {
            const DirectTpcTensor ts[] = {
                t2d(S.attn_out, DType::BF16, 3072, Td), t2d(S.attn_out, DType::BF16, 3072, Td),
                t2d(S.o_in_xsc, DType::F32, 64, Td), t1d(w.o_sc, DType::F32, 3072),
                t1d(w.post_proj_norm, DType::BF16, 3072), t2d(S.post_hc, DType::F32, 64, Td),
                t2d(S.x_cur, DType::BF16, 12288, Td), t2d(S.x_cur, DType::BF16, 12288, Td),
                t2d(S.pp_i8, DType::I8, 12288, Td), t2d(S.pp_sc, DType::F32, 64, Td),
            };
            const uint32_t srfs[] = {hy4_f32_bits(st.cfg.rms_norm_eps), 1u, 0u, 0u};
            bench_tpc(c, "v8_hc_post_norm", K.hc_post_norm, ts, srfs, Td);
        }
        bench_mme(c, "v8_moe_gate",    "v8_moe_gate",    S.h_f32, w.router_w, S.router_logits);
        bench_mme(c, "v8_moe_pre",     "v8_moe_pre",     S.h_bf16, w.pre_proj, S.moe_lat);
        bench_mme(c, "v8_sh_gu",       "v8_sh_gu",       S.h_bf16, w.sh_gu, S.sh_gu);
        bench_mme(c, "v8_sh_dn",       "v8_sh_dn",       S.sh_act, w.sh_dn, S.sh_out);
        // Full SWA dec_layer plan (Half A) + compare pf_b(T=8, U=75) 2-stage vs 4-stage!
        {
            DirectPlan* pa = st.get_or_build_dec_layer(l, Td, 1024u, 256u);
            double tot_us = 0.0;
            for (int i = 0; i < 2; ++i) pa->run();
            for (int i = 0; i < 6; ++i) tot_us += pa->run();
            std::printf("  [PLN] %-26s               : %7.3f ms\n", "dec_layer_SWA_ring(T=8)", (tot_us / 6.0) * 1e-3);
        }
        // Full SPA>2048 dec_layer plan (l=1 on c=0)
        {
            DirectPlan* pa = st.get_or_build_dec_layer(1u, Td, 16384u, 4096u);
            double tot_us = 0.0;
            for (int i = 0; i < 2; ++i) pa->run();
            for (int i = 0; i < 6; ++i) tot_us += pa->run();
            std::printf("  [PLN] %-26s               : %7.3f ms\n", "dec_layer_SPA_16K(T=8)", (tot_us / 6.0) * 1e-3);
        }
        // Compare pf_b(T=8, U=75): 2-stage vs 4-stage (SRAM)!
        {
            std::vector<int32_t> eoff8(1040, 0), trows8(8 * 16, 0);
            for (int e = 0; e < 75; ++e) { eoff8[e] = e * 16; eoff8[528 + e] = 1; }
            for (int e = 75; e <= 512; ++e) eoff8[e] = 75 * 16;
            eoff8[513] = 0; eoff8[514] = 19 * 16; eoff8[515] = 38 * 16; eoff8[516] = 57 * 16; eoff8[517] = 75 * 16;
            eoff8[518] = 0; eoff8[519] = 19; eoff8[520] = 38; eoff8[521] = 57; eoff8[522] = 512; eoff8[524] = 8;
            for (int i = 0; i < 128; ++i) trows8[i] = (i % 75) * 16;
            st.rt[c]->pdma_h2d_sync(eoff8.data(), S.pf_exp_off, 1040u * 4u);
            st.rt[c]->pdma_h2d_sync(trows8.data(), S.pf_tok_rows, 8u * 16u * 4u);
            auto& dyn = *st.dyn_moe[c];
            dyn.reset();
            std::vector<DirectMmeJob> w1_all, w2_all, w1g[4], w2g[4];
            for (int e = 0; e < 75; ++e) {
                const uint64_t r = uint64_t(e) * 16ull;
                const uint64_t w1e = w.w1_f8 + uint64_t(e) * 1536ull * 3072ull;
                const uint64_t w2e = w.w2_f8 + uint64_t(e) * 1536ull * 1536ull;
                DirectMmeJob j1{st.tmpl_w1[23], S.dec_pf_lat_f8 + r * 1536ull, w1e, S.dec_pf_gu_raw + r * 3072ull * 2ull, 0};
                DirectMmeJob j2{st.tmpl_w2[23], S.dec_pf_act_f8 + r * 1536ull, w2e, S.dec_pf_y_raw  + r * 1536ull * 2ull, 0};
                w1_all.push_back(j1); w2_all.push_back(j2);
                const int g = (e < 19) ? 0 : ((e < 38) ? 1 : ((e < 57) ? 2 : 3));
                w1g[g].push_back(j1); w2g[g].push_back(j2);
            }
            const uint32_t sba = st.rt[c]->sob_base();
            const uint32_t cr_a1 = dyn.set_stage(0u, w1_all, true, 24u, 3u, sba + 1u);
            const uint32_t cr_a2 = dyn.set_stage(1u, w2_all, true, 24u, 3u, sba + 3u);
            const uint32_t cr0 = dyn.set_stage(2u, w1g[0], true, 24u, 3u, sba + 4u);
            const uint32_t cr1 = dyn.set_stage(3u, w1g[1], true, 24u, 3u, sba + 5u);
            const uint32_t cr2 = dyn.set_stage(4u, w1g[2], true, 24u, 3u, sba + 6u);
            const uint32_t cr3 = dyn.set_stage(5u, w1g[3], true, 24u, 3u, sba + 7u);
            (void)dyn.set_stage(6u, w2g[0], true, 24u, 3u, sba + 12u);
            (void)dyn.set_stage(7u, w2g[1], true, 24u, 3u, sba + 13u);
            (void)dyn.set_stage(8u, w2g[2], true, 24u, 3u, sba + 14u);
            const uint32_t crw2 = dyn.set_stage(9u, w2g[3], true, 24u, 3u, sba + 15u);
            dyn.upload();
            DirectPlan* pb2 = st.get_or_build_pf_layer_b(l, Td, false);
            pb2->set_dyn_wait(0, cr_a1); pb2->set_dyn_wait(1, cr_a2);
            double t2 = 0.0; for (int i = 0; i < 2; ++i) pb2->run(); for (int i = 0; i < 6; ++i) t2 += pb2->run();
            DirectPlan* pb4 = st.get_or_build_pf_layer_b(l, Td, true);
            pb4->set_dyn_wait(0, cr0); pb4->set_dyn_wait(1, cr1); pb4->set_dyn_wait(2, cr2); pb4->set_dyn_wait(3, cr3); pb4->set_dyn_wait(4, crw2);
            double t4 = 0.0; for (int i = 0; i < 2; ++i) pb4->run(); for (int i = 0; i < 6; ++i) t4 += pb4->run();
            std::printf("  [PLN] %-26s               : %7.3f ms\n", "pf_b_SRAM_2stage(U=75)", (t2 / 6.0) * 1e-3);
            std::printf("  [PLN] %-26s               : %7.3f ms\n", "pf_b_SRAM_4stage(U=75)", (t4 / 6.0) * 1e-3);
        }
    }
    std::fflush(stdout);
}

}  // namespace g2e
