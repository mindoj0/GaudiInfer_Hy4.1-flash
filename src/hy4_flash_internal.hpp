// SPDX-License-Identifier: Apache-2.0
// Internal state, HBM layouts, TPC/MME libraries, and plan builders for g2e::Hy4Flash (PP-2 Dual-Gaudi2).
#pragma once

#include "g2e/direct_mme.hpp"
#include "g2e/hy4_flash.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace g2e {

inline uint64_t hy4_align_up(uint64_t x, uint64_t a = 4096) {
    return (x + a - 1) & ~(a - 1);
}

inline uint32_t hy4_f32_bits(float v) {
    uint32_t u = 0;
    __builtin_memcpy(&u, &v, 4);
    return u;
}

// Per-layer HBM weight addresses (resident on card = (l < split ? 0 : 1))
struct Hy4LayerWeights {
    int card = 0;
    bool is_swa = false;
    bool is_moe = false;
    bool attn_fp8 = false;
    bool has_engram = false;
    int engram_slot = -1;  // index in card's local engram slots (0..2 on C0, 0 on C1)
    uint32_t heads = 32;

    // iHC (F32)
    uint64_t attn_hc_fn = 0, attn_hc_base = 0, attn_hc_sc = 0;
    uint64_t ffn_hc_fn = 0, ffn_hc_base = 0, ffn_hc_sc = 0;

    // Layer norms (BF16)
    uint64_t in_norm = 0, post_attn_norm = 0, post_proj_norm = 0, post_ffn_norm = 0;

    // MLA core (BF16 / F32)
    uint64_t q_a = 0, q_a_norm = 0, kv_a = 0, kv_a_norm = 0;
    uint64_t w_uk = 0, w_uv = 0, sinks = 0;

    // q_b, gate, o_proj (either BF16 or FP8 + interleaved F32 scale)
    uint64_t q_b = 0, q_b_sc = 0;
    uint64_t gate = 0, gate_sc = 0, gate_sc_bf = 0;
    uint64_t o_proj = 0, o_sc = 0;

    // Compressed Indexer (Sparse layers only)
    uint64_t idx_wq_b = 0, idx_wk = 0, idx_k_norm = 0, idx_w_proj = 0;
    uint64_t idx_val = 0, idx_gate = 0, idx_pos_bias = 0, idx_key_norm = 0;

    // Dense FFN (L0)
    uint64_t dns_gu = 0, dns_dn = 0;

    // LatentMoE (L1..41)
    uint64_t router_w = 0, router_bias = 0;
    uint64_t pre_proj = 0, post_proj = 0;
    uint64_t sh_gu = 0, sh_dn = 0;
    uint64_t w1_f8 = 0, w1_sc_lin = 0, w1_sc_tpc = 0, w1_sc_bf = 0;
    uint64_t w2_f8 = 0, w2_sc_lin = 0, w2_sc_tpc = 0, w2_sc_bf = 0;

    // Engram projections on HBM (L1, 11, 21, 31)
    uint64_t eng_kv_w = 0, eng_kv_b = 0;
    uint64_t eng_norm_k = 0, eng_norm_q = 0;
    uint64_t eng_pre_gamma = 0, eng_hc_scales = 0;
};

struct Hy4HeadWeights {
    uint64_t hc_head_fn = 0, hc_head_base = 0, hc_head_sc = 0;
    uint64_t final_norm = 0;
    uint64_t lm_head = 0;
    uint64_t embed_c1 = 0;  // [vocab, 3072] BF16 on Card 1 HBM for 0-roundtrip on-device DFly2.1 embed lookup!
};

// Card 1 DFly2.1 speculative draft weights (5 layers + mtp_fusion + logit_correction + confidence_head, 100% BF16/F32)
struct Hy4DflyLayerWeights {
    uint64_t in_norm = 0, post_attn_norm = 0, post_proj_norm = 0;
    uint64_t q_a = 0, q_a_norm = 0, q_b = 0;
    uint64_t kv_a = 0, kv_a_norm = 0, w_uk = 0, w_uv = 0;
    uint64_t gate = 0, o_proj = 0, sinks = 0;
    uint64_t mlp_gu = 0, mlp_dn = 0;
};

struct Hy4DflyWeights {
    bool loaded = false;
    uint64_t final_norm = 0;
    uint64_t fus_eh_proj = 0, fus_enorm = 0, fus_hnorm = 0, fus_gates = 0;
    uint64_t lc_hnorm = 0, lc_enorm = 0, lc_gu = 0, lc_dn = 0, lc_out = 0, lc_slot_sc = 0;
    uint64_t conf_w = 0, conf_b = 0;
    std::array<Hy4DflyLayerWeights, 5> layers{};
};

// Host-RAM Engram layer state (exact IEEE float8_e4m3fn + BF16 scale, 0 GiB Gaudi2 HBM!)
struct Hy4EngramHost {
    uint32_t layer_idx = 0;
    int card = 0;
    int card_slot = 0;
    std::array<int64_t, 3> mult{};
    std::array<int64_t, 16> sizes{};
    std::array<int64_t, 16> offsets{};
    std::array<std::array<float, 96>, 16> head_norms{};  // pre-unpacked BF16->F32
    uint64_t n_rows = 0;
    uint64_t emb_f8_bytes = 0;
    uint64_t emb_sc_bytes = 0;
    uint64_t emb_f8_file_off = 0;
    uint64_t emb_sc_file_off = 0;
    void* anon_buf = nullptr;          // 2 MiB THP anonymous RAM copy (0 NVMe faults forever!)
    uint64_t anon_bytes = 0;
    const uint8_t* emb_f8 = nullptr;   // points into anon_buf (or mmap'd .g2w fallback)
    const uint16_t* emb_sc = nullptr;  // points into anon_buf (or mmap'd .g2w fallback)
};

// Per-layer dynamic KV + Compressed Indexer cache on card HBM
struct Hy4LayerCache {
    uint64_t kv_cache = 0;    // BF16 [576, 1024] for SWA, [576, cap] for Sparse
    uint64_t kv_c_fast = 0;   // BF16 [512, 1024] for SWA, [512, 2048] for Sparse
    // Sparse only:
    uint64_t idx_k_cache = 0; // BF16 [128, cap/4]
    uint64_t idx_tail_tk = 0; // BF16 [128, 4]
    uint64_t idx_tail_cs = 0; // F32  [64, 2]
    uint64_t idx_v8_tk = 0;   // BF16 [128, 12] (saved normalized stream for verify8 rollback!)
    // Card 1 DFly target Sparse layers [25, 29, 33, 37, 41] only:
    uint64_t dfly_sel = 0;    // I32  [2048, 8] (saved target top-2048 indices for DFly reuse!)
};

// Zero-copy host staging mapped into BOTH Card 0 and Card 1 (double-buffered for PP-2 micro-batches!)
struct Hy4SharedIO {
    static constexpr uint32_t kMaxChunk = 4096;
    static constexpr uint32_t kMaxLogitRows = 33;  // [0..31] verify rows + [32] finished prefill last-tok row

    void* base = nullptr;
    uint64_t total_bytes = 0;
    uint64_t dev_va[2] = {0, 0};

    // Offsets relative to base (3 slots for 3-stage t_fill || Card 0 || Card 1 zero-stall PP-2 pipeline!)
    uint64_t x_in[3]{};        // [4096, 12288] BF16
    uint64_t pp_i8[3]{};       // [4096, 12288] I8
    uint64_t pp_sc[3]{};       // [4096, 64]    F32
    uint64_t pp_bf16[3]{};     // [4096, 12288] BF16 (G2E_HY4_PP_BF16=1)
    uint64_t eng_emb[3][4]{};  // [4096, 1536]  BF16 (indexed by global engram idx 0..3)
    uint64_t ple_mask[3]{};    // [4096]        I32
    uint64_t pos[3]{};         // [4096]        I32
    uint64_t cos_hi_sp[3]{}, sin_hi_sp[3]{}, cos_lo_sp[3]{}, sin_lo_sp[3]{};  // [4096, 64] F32
    uint64_t cos_hi_sw[3]{}, sin_hi_sw[3]{}, cos_lo_sw[3]{}, sin_lo_sw[3]{};  // [4096, 64] F32
    uint64_t moe_idx_out[2]{};     // [kMaxChunk, 16] I32 (card 0 & card 1, compact 16-wide!)
    uint64_t pf_exp_off_in[2]{};   // [1040] I32 (card 0 & card 1)
    uint64_t pf_flat_tok_in[2]{};  // [Hy4CardScratch::kMaxR] I32 (card 0 & card 1)
    uint64_t pf_row_exp_in[2]{};   // [Hy4CardScratch::kMaxR] I32 (card 0 & card 1)
    uint64_t pf_tok_rows_in[2]{};  // [kMaxChunk, 16] I32 (card 0 & card 1)
    uint64_t rb_cs_buf[2]{};       // [128] F32 (512 B per card for on-device Sparse idx_tail rollback!)
    uint64_t out_logits = 0;   // [16, 120832] F32
    uint64_t out_argmax_i = 0; // [16] I32
    uint64_t out_argmax_v = 0; // [16] F32
    uint64_t dump_x = 0;       // [12288] BF16
    uint64_t dump_hfin = 0;    // [3072] BF16
    // DFly2.1 Card 1 tiny staging
    uint64_t dfly_emb = 0;     // [7, 3072] BF16 (42 KiB)
    uint64_t dfly_prev = 0;    // [3072] BF16 (6 KiB)
    uint64_t dfly_conf = 0;    // [64] F32 (256 B)
    uint64_t dfly_pos = 0;     // [7] I32
    uint64_t dfly_cos_hi = 0, dfly_sin_hi = 0, dfly_cos_lo = 0, dfly_sin_lo = 0;  // [7, 64] F32
    // On-device exact stochastic sampling & certified top-k tiny staging (Card 1)
    uint64_t sm_stats = 0;     // [32, 64] F32 (8 KiB)
    uint64_t sm_tok_in = 0;    // [32] I32
    uint64_t sm_tok_out = 0;   // [32] I32
    uint64_t tk_val = 0;       // [16, 6, 256] F32 (96 KiB)
    uint64_t tk_idx = 0;       // [16, 6, 256] I32 (96 KiB)
    uint64_t tk_meta = 0;      // [16, 6, 64]  F32 (24 KiB)

    template <typename T>
    T* host_ptr(uint64_t off) const {
        return reinterpret_cast<T*>(static_cast<uint8_t*>(base) + off);
    }
    uint64_t va(int card, uint64_t off) const { return dev_va[card] + off; }
};

// Per-card HBM scratch arena (~1.1 GiB: supports T_macro up to 4096 with strip attention T_strip=2048 via MoE-scratch aliasing!)
struct Hy4CardScratch {
    static constexpr uint32_t kMaxT = 4096;
    static constexpr uint32_t kMaxStrip = 2048;
    static constexpr uint32_t kMaxR = 77824;  // >= 4096*16 + 512*15 = 73216 + 4608 slack for single-tile MoE padding!
    static constexpr uint32_t kDecMaxR = 2048; // T<=8 max padded MoE rows (128 experts x 16 = 2048 -> 100% SRAM!)

    ScalHbmBuffer buf;
    uint64_t x_cur = 0;          // [T, 12288] BF16
    uint64_t pp_i8 = 0;          // [T, 12288] I8
    uint64_t pp_sc = 0;          // [T, 64] F32
    uint64_t hc_dots = 0;        // [TS, 16] F32 (MME hc_proj output)
    uint64_t post_hc = 0;        // [T, 64] F32
    uint64_t h_bf16 = 0;         // [TS, 3072] BF16
    uint64_t ffn_h_bf16 = 0;     // [T, 3072] BF16 (macro-chunk FFN norm input so sh_gu runs overlapped inside pb(l)!)
    uint64_t h_f8 = 0;           // [TS, 3072] F8
    uint64_t h_xsc = 0;          // [TS, 64] F32
    uint64_t h_f32 = 0;          // [TS, 3072] F32
    uint64_t eng_emb[3]{};       // [T, 1536] BF16 (up to 3 local engram layers)
    uint64_t eng_proj = 0;       // [TS, 15360] BF16
    uint64_t ple_mask = 0;       // [T] I32
    uint64_t pos = 0;            // [T] I32 (uploaded ONCE per macro-chunk for zero-barrier 4-strip chaining!)
    uint64_t rb_cs_buf = 0;      // [128] F32 (512 B on-device Sparse idx_tail rollback cos/sin staging!)
    uint64_t cos_hi_sp = 0, sin_hi_sp = 0, cos_lo_sp = 0, sin_lo_sp = 0;
    uint64_t cos_hi_sw = 0, sin_hi_sw = 0, cos_lo_sw = 0, sin_lo_sw = 0;

    // MLA
    uint64_t q_a_out = 0, q_resid_bf16 = 0, q_resid_f8 = 0, q_resid_xsc = 0;
    uint64_t q_raw = 0, gate_raw = 0;
    uint64_t q_nope = 0, q_rope = 0, q_abs = 0, q_full_sub = 0, q_full_sp = 0;
    uint64_t kv_raw = 0, kv_gather_full = 0, kv_gather_c = 0;
    uint64_t attn_sram_base = 0; // 46 MiB on-die SRAM base (or HBM fallback) for 2-slot ping-pong attention!
    uint64_t scores = 0, probs = 0, ctx_sub = 0, ctx_sp = 0, ctx_full = 0;
    uint64_t v_out = 0, o_in_bf16 = 0, o_in_f8 = 0, o_in_xsc = 0, attn_out = 0;

    // Compressed Indexer
    uint64_t idx_q = 0, idx_tk_raw = 0, idx_iw_bf16 = 0, idx_iw_f32 = 0;
    uint64_t idx_tk_stream = 0, idx_grp_cos = 0, idx_grp_sin = 0;
    uint64_t idx_raw = 0;        // 32 MiB: [8, 16, 65536] F32 OR [64, 16, 16384] BF16
    uint64_t idx_g_sc = 0;       // [64, g_cap_max] F32 (allocated in KV arena when cap grows!)
    uint64_t idx_sel = 0;        // [512, 2048] I32

    // Dense L0 (Card 0 only)
    uint64_t dns_gu = 0, dns_act = 0;

    // Shared Expert + LatentMoE
    uint64_t sh_gu = 0, sh_act = 0, sh_out = 0;
    uint64_t router_logits = 0, moe_idx = 0, moe_rw = 0;
    uint64_t moe_lat = 0, moe_lat_f8 = 0, moe_lat_sc = 0, moe_lat_out = 0, moe_out = 0;
    uint64_t u_exp = 0, u_cnt = 0, u_tok = 0, u_slot = 0;
    uint64_t dec_act_f8 = 0, dec_act_sc = 0, dec_ys = 0;
    uint64_t pf_hist = 0, pf_exp_off = 0, pf_flat_tok = 0, pf_row_exp = 0, pf_tok_rows = 0;
    uint64_t pf_lat_f8 = 0, pf_lat_sc = 0, pf_gu_raw = 0, pf_act_f8 = 0, pf_act_sc = 0, pf_y_raw = 0;
    uint64_t dec_pf_lat_f8 = 0, dec_pf_gu_raw = 0, dec_pf_act_f8 = 0, dec_pf_y_raw = 0;

    // Head & DFly2.1 scratch (Card 1 only)
    uint64_t h_fin = 0, logits = 0, argmax_idx = 0, argmax_val = 0;
    uint64_t argmax_part_val = 0, argmax_part_idx = 0;
    uint64_t dfly_x = 0;        // [7, 3072] BF16
    uint64_t dfly_h = 0;        // [7, 3072] BF16 (also holds final H_out[7, 3072])
    uint64_t dfly_eh_in = 0;    // [6144] BF16
    uint64_t dfly_fused = 0;    // [3072] BF16
    uint64_t dfly_prev = 0;     // [3072] BF16
    uint64_t dfly_mlp_gu = 0;   // [7, 18432] BF16
    uint64_t dfly_mlp_act = 0;  // [7, 9216] BF16
    uint64_t dfly_kv_full = 0;  // [2176, 576] BF16
    uint64_t dfly_kv_c = 0;     // [2176, 512] BF16
    uint64_t dfly_sel = 0;      // [7, 2176] I32
    uint64_t dfly_lc_gu = 0;    // [6144] BF16
    uint64_t dfly_lc_act = 0;   // [3072] BF16
    uint64_t dfly_lc_low = 0;   // [128] BF16
    uint64_t dfly_lc_delta = 0; // [120832] F32
    uint64_t dfly_corr_lg = 0;  // [120832] F32
    uint64_t dfly_conf = 0;     // [64] F32
    uint64_t dfly_base_lg = 0;  // [7, 120832] F32 (3.38 MiB)
    uint64_t dfly_corr_all = 0; // [7, 120832] F32 in HBM (for 0-D2H on-device residual sampling!)
    uint64_t sm_part_z = 0;     // [16, 64] F32
    uint64_t sm_out_stats = 0;  // [16, 64] F32
    uint64_t sm_tok_in = 0;     // [16] I32
    uint64_t sm_out_tok = 0;    // [16] I32
    uint64_t tk_part_val = 0;   // [8, 6, 256] F32
    uint64_t tk_part_idx = 0;   // [8, 6, 256] I32
    uint64_t tk_part_meta = 0;  // [8, 6, 64]  F32
};

// All loaded TPC ELF kernel entry addresses on one card
struct Hy4TpcLib {
    uint64_t hc_pre_norm = 0;
    uint64_t hc_post_norm = 0;
    uint64_t hc_dequant_g256_i8 = 0;
    uint64_t hc_head_norm = 0;
    uint64_t embed_broadcast4 = 0;
    uint64_t engram_apply = 0;
    uint64_t norm_q8 = 0;
    uint64_t quant_f8 = 0;
    uint64_t mla_q_prep = 0;
    uint64_t mla_kv_commit = 0;
    uint64_t mla_q_concat = 0;
    uint64_t mla_softmax_sink = 0;
    uint64_t pf_mla_softmax_sink = 0;
    uint64_t pf_swa_softmax = 0;
    uint64_t pf_spa_softmax = 0;
    uint64_t mla_gate_o = 0;
    uint64_t mla_gather_kv = 0;
    uint64_t ctx_transpose = 0;
    uint64_t idx_q_rope = 0;
    uint64_t idx_tk_prep = 0;
    uint64_t idx_k_pool = 0;
    uint64_t idx_score_reduce = 0;
    uint64_t idx_topk511 = 0;
    uint64_t swiglu = 0;
    uint64_t route512_top16 = 0;
    uint64_t argmax_f32 = 0;
    uint64_t moe_plan_dec = 0;
    uint64_t moe_up_f8 = 0;
    uint64_t moe_dn_f8 = 0;
    uint64_t moe_combine = 0;
    uint64_t pf_moe_hist = 0;
    uint64_t pf_moe_gather_q8 = 0;
    uint64_t pf_moe_swiglu_q8 = 0;
    uint64_t pf_moe_scatter_add = 0;
    // DFly2.1 & on-device stochastic sampling kernels
    uint64_t dfly_add_argmax = 0;
    uint64_t dfly_cat_norm = 0;
    uint64_t dfly_fuse012 = 0;
    uint64_t dfly_rmsnorm_resid = 0;
    uint64_t dfly_kv_build = 0;
    uint64_t dfly_lc_scale = 0;
    uint64_t dfly_vec_add = 0;
    uint64_t dfly_embed_lookup = 0;
    uint64_t idx_tail_rollback = 0;
    uint64_t softmax_sample_f32 = 0;
    uint64_t logits_topk_f32 = 0;

    void load_all(DirectRuntime& rt);
};

// Cached MME templates loaded from tools/mme_descs_hy4/
struct Hy4MmeLib {
    std::string dir;
    std::mutex mu;
    std::unordered_map<std::string, MmeTemplate> map;
    const MmeTemplate& get(const std::string& name);
};

// Patch tag IDs shared across decode/prefill plans
enum Hy4PatchTag : int {
    kTagSrfPos0 = 1,
    kTagSrfNTok = 2,
    kTagSrfGBase = 3,
    kTagSrfNGrp = 4,
    kTagSrfGValid = 5,
    kTagSrfWinBase = 6,
    kTagSrfSValid = 7,
    kTagSrfTValid = 8,
    kTagSrfGOff = 9,
    kTagAddrKvCache = 20,
    kTagAddrIdxKCache = 21,
    kTagAddrIdxGSc = 22,
    kTagAddrKvCFast = 23,
    kTagAddrSinks = 24,
    // Per-slot & packed microbatch dynamic address tags
    kTagAddrIdxTailTk = 25,
    kTagAddrIdxTailCs = 26,
    kTagAddrIdxV8Tk = 27,
    kTagAddrDflySel = 28,
    kTagAddrHFinOut = 29,
    kTagAddrLogitsOut = 70,
    kTagAddrArgmaxIdxOut = 71,
    kTagAddrArgmaxValOut = 72,
    kTagAddrSliceKvRaw = 73,
    kTagAddrSliceCosLo = 74,
    kTagAddrSliceSinLo = 75,
    kTagAddrSliceCosHi = 76,
    kTagAddrSliceSinHi = 77,
    kTagAddrSlicePos = 78,
    kTagAddrSliceIdxTkRaw = 79,
    kTagAddrSliceIdxQ = 80,
    kTagAddrSliceIdxIw = 81,
    kTagAddrW_KvANorm = 82,
    kTagAddrW_IdxKNorm = 83,
    kTagAddrW_IdxVal = 84,
    kTagAddrW_IdxGate = 85,
    kTagAddrW_IdxPosBias = 86,
    kTagAddrW_IdxKeyNorm = 87,
    kTagAddrSliceTkStream = 88,
    kTagSrfTOff = 89,
    // DFly2.1 patch tags
    kTagSrfDflyAnchor = 30,
    kTagSrfDflySrcRow = 31,
    kTagSrfDflyIsSparse = 32,
    kTagSrfDflyStep = 33,
    kTagSrfDflyWriteDst = 34,
    kTagAddrDflyTargetH = 40,
    kTagAddrDflySlotH = 41,
    kTagAddrDflyBaseLg = 42,
    kTagAddrDflyTargetSel = 43,
    kTagAddrDflyCorrDst = 44,
    // On-device exact stochastic sampling patch tags
    kTagAddrSmLogitsP = 50,
    kTagAddrSmLogitsQ = 51,
    kTagAddrSmMaxP = 52,
    kTagAddrSmTokIn = 53,
    kTagSrfSmInvT = 60,
    kTagSrfSmU = 61,
    kTagSrfSmMaxQ = 62,
    kTagSrfSmInvZp = 63,
    kTagSrfSmInvZq = 64,
    // On-device Sparse idx_tail rollback patch tags
    kTagSrfRbStreamOff = 90,
    kTagSrfRbNewRem = 91,
    // Chunked idx_k_cache tags [300 .. 331] for shared sp_sparse_idx plans up to 1M ctx
    kTagAddrIdxKBase = 300,
    // Per-Sparse-layer rollback address tags [340..395]
    kTagAddrRbSrcBase = 340,
    kTagAddrRbDstTkBase = 360,
    kTagAddrRbDstCsBase = 380,
};

// Decode plans for ONE layer at a fixed batch size T in {1, 8}
struct Hy4DecLayerPlans {
    // SWA: dense[0]=S256, dense[1]=S512; ring (S=512 for T=1, S=640 for T=8)
    std::array<std::unique_ptr<DirectPlan>, 2> swa_dense;
    std::unique_ptr<DirectPlan> swa_ring;

    // Sparse: dense[0..3]=S{256,512,1024,2048}; active sparse plan (evicts old G_bkt to keep SCAL binary_pool bounded up to 1M!)
    std::array<std::unique_ptr<DirectPlan>, 4> sp_dense;
    uint32_t sp_sparse_g = 0;
    std::unique_ptr<DirectPlan> sp_sparse;
};

// Card-shared prefill attention plans per strip size T (shared across all 15 SWA + 6 Sparse layers -> 8x less SCAL pool!)
struct Hy4SharedPfAttn {
    uint32_t swa_dense_si = 99u;
    std::vector<std::unique_ptr<DirectPlan>> swa_dense_attn;
    std::vector<std::unique_ptr<DirectPlan>> swa_ring_attn;

    uint32_t sp_dense_si = 99u;
    std::vector<std::unique_ptr<DirectPlan>> sp_dense_attn;
    uint32_t sp_sparse_idx_g = 0u;
    std::vector<std::unique_ptr<DirectPlan>> sp_sparse_idx;
    std::vector<std::unique_ptr<DirectPlan>> sp_sparse_part2;
};

// Prefill plans for ONE layer at strip size T in {16..1024} (plus macro-chunk MoE T_macro in {16..4096})
struct Hy4PfLayerPlans {
    // Strip-indexed a_pre_s[s] & a_post_s[s] (s in 0..3 for T_macro up to 4096 = 4 x 1024 strips; all strips share a_attn!)
    std::array<std::unique_ptr<DirectPlan>, 4> a_pre_s;
    std::array<std::unique_ptr<DirectPlan>, 4> a_post_s;

    // Half B (MoE layers only): 2-stage (small T / fallback) AND 4-group MME||TPC pipelined (T >= 256)!
    std::unique_ptr<DirectPlan> moe_b;
    std::unique_ptr<DirectPlan> moe_b_4g;
};

// Per-slot in-HBM KV + Compressed Indexer + Card-1 DFly state (1..8 concurrent slots, zero PCIe swap!)
struct Hy4SlotState {
    uint32_t pos = 0;
    uint32_t pending_verify_anchor = 0;
    uint32_t pending_verify_n = 0;
    bool has_pending_verify = false;
    uint32_t last_dfly_row = 0;
    // Deferred Card-0 Sparse idx_tail rollback (flushed on Card 0 thread right before slot's next Card-0 run!)
    bool pending_c0_rollback = false;
    uint32_t c0_rb_stream_off = 0;
    uint32_t c0_rb_new_rem = 0;
    uint32_t c0_rb_g_start = 0;
    std::vector<int32_t> tok_history;
    std::vector<Hy4LayerCache> lc;     // [num_layers] HBM pointers inside kv_arena[0/1]
    uint64_t h_fin_saved = 0;          // Card 1 HBM: [8, 3072] BF16 (48 KiB)
    uint64_t dfly_corr_all = 0;        // Card 1 HBM: [7, 120832] F32 (3.38 MiB)
    // Per-slot multimodal spans & 3D M-RoPE state (sorted by tok_start; empty => fast 1D text path)
    std::vector<Hy4SlotMediaSpan> media_spans;
    int32_t mrope_delta = 0;

    inline const uint16_t* resolve_mrope_and_emb(uint32_t p, int32_t& pt, int32_t& ph, int32_t& pw) const {
        if (media_spans.empty()) {
            pt = ph = pw = int32_t(p);
            return nullptr;
        }
        const Hy4SlotMediaSpan* last = nullptr;
        for (const auto& sp : media_spans) {
            if (sp.tok_start <= p) last = &sp;
            else break;
        }
        if (!last) {
            pt = ph = pw = int32_t(p);
            return nullptr;
        }
        const uint32_t rel = p - last->tok_start;
        const uint32_t len = last->tok_len();
        if (rel < len) {
            const uint32_t r = rel / last->cols_tok;
            const uint32_t c = rel - r * last->cols_tok;
            pt = last->mrope_start;
            ph = last->mrope_start + int32_t(r);
            pw = last->mrope_start + int32_t(c);
            return (last->emb_bf16 && last->emb_bf16->size() >= size_t(len) * 3072u)
                       ? (last->emb_bf16->data() + size_t(rel) * 3072u)
                       : nullptr;
        }
        const int32_t delta = (last->mrope_start + last->pos_advance()) - int32_t(last->tok_start + len);
        pt = ph = pw = int32_t(p) + delta;
        return nullptr;
    }
};

// Interleaved 3D M-RoPE frequency selector matching mrope_section=[12,10,10], mrope_interleaved=true
inline double hy4_mrope_pos_k(int k, int32_t pt, int32_t ph, int32_t pw) {
    if (k < 30) {
        const int r = k % 3;
        if (r == 1) return double(ph);
        if (r == 2) return double(pw);
    }
    return double(pt);
}

// Packed multi-slice microbatch per-layer plans (for C>=4 batched verify & mixed Prefill+Decode!)
struct Hy4MbLayerPlans {
    std::unique_ptr<DirectPlan> mb_pre;   // projections up to qabs + idx_q_rope (NO kv_commit / idx_tk_prep!)
    std::unique_ptr<DirectPlan> mb_post;  // v_out -> gate_o -> o_proj -> hc_post -> FFN/MoE-route!
};

struct Hy4MbAttnKey {
    uint32_t T_pad = 0;
    uint32_t QT = 0;
    uint8_t is_swa = 0;
    uint8_t mode = 0;  // 0=dense, 1=swa_ring, 2=sp_sparse_dec, 3=sp_sparse_pf16
    uint8_t inst = 0;  // 0..3 slice instance pool (zero mid-layer SCAL chain flushes!)
    uint32_t bkt = 0;  // S_bkt or G_bkt
    bool operator==(const Hy4MbAttnKey&) const = default;
};

struct Hy4MbAttnKeyHash {
    size_t operator()(const Hy4MbAttnKey& k) const noexcept {
        uint64_t h = (uint64_t(k.T_pad) << 40) ^ (uint64_t(k.QT) << 28) ^
                     (uint64_t(k.is_swa) << 26) ^ (uint64_t(k.mode) << 24) ^
                     (uint64_t(k.inst) << 20) ^ uint64_t(k.bkt);
        h ^= h >> 33; h *= 0xff51afd7ed558ccdull; h ^= h >> 33;
        return size_t(h);
    }
};

struct Hy4MbAttnEntry {
    std::unique_ptr<DirectPlan> plan;
    uint64_t tick = 0;
};

struct Hy4Flash::Impl {
    Hy4FlashConfig cfg;
    uint32_t max_ctx = 32768;
    uint32_t cap = 2048;
    uint32_t g_cap = 512;  // cap / 4 (rounded up to multiple of 1024 for idx_g_sc / idx_k_cache!)
    uint32_t split = 20;   // Card 0: [0..split-1], Card 1: [split..L-1]
    uint32_t num_slots = 1;
    uint32_t active_slot = 0;
    uint32_t pos = 0;      // mirror of slots[active_slot].pos for legacy single-slot paths!
    std::vector<Hy4SlotState> slots;
    bool pp_bf16 = false;
    bool dec_mme_moe = true;
    bool sparse_tile16 = true;
    bool dfly_on = false;
    bool dump_on = false;
    double last_ms = 0.0;
    static constexpr uint32_t kNumTileM = 24;
    static constexpr uint32_t kTileM[kNumTileM] = {
        1024, 768, 512, 448, 384, 352, 320, 288,
        256, 240, 224, 208, 192, 176, 160, 144,
        128, 112, 96, 80, 64, 48, 32, 16
    };
    std::array<const MmeTemplate*, kNumTileM> tmpl_w1{};
    std::array<const MmeTemplate*, kNumTileM> tmpl_w2{};
    MmeTemplate tmpl_pf8b_pv_s576;
    MmeTemplate tmpl_pf4b_pv_s576;
    MmeTemplate tmpl_pf16_pv_s576;
    MmeTemplate tmpl_v8_sw_pv_640_s576;
    MmeTemplate tmpl_d4_sw_pv_640_s576;
    MmeTemplate tmpl_pf128_sw_pv_640_s576;
    std::array<MmeTemplate, 5> tmpl_df7_pv_s576;
    uint32_t pending_verify_anchor = 0;
    uint32_t pending_verify_n = 0;
    bool has_pending_verify = false;
    uint32_t last_dfly_row = 0;

    std::string pack_path;
    std::array<std::string, 2> pci_ids;
    std::array<std::unique_ptr<DirectRuntime>, 2> rt;
    std::unique_ptr<Hy4Vision> vision;
    std::array<Hy4TpcLib, 2> tpc;
    Hy4MmeLib mme;

    // Host mmap of .g2w file (for zero-copy Engram e4m3fn tables!)
    int pack_fd = -1;
    void* pack_mmap = nullptr;
    size_t pack_file_size = 0;
    uint64_t pack_data_start = 0;

    // Host embed.weight [vocab, 3072] BF16 + Engram tables
    std::vector<uint16_t> embed_bf16;
    std::vector<int32_t> engram_lookup_table;
    std::vector<Hy4EngramHost> engrams;
    std::array<float, 256> e4m3fn_lut{};
    std::vector<int32_t> tok_history;  // full sequence history for Engram n-grams!

    // Exact F64 inv_freq[32] for Sparse (1e7) and SWA (1e4)
    std::array<double, 32> inv_freq_sp{};
    std::array<double, 32> inv_freq_sw{};

    // Device HBM arenas
    std::array<ScalHbmBuffer, 2> weight_arena;
    std::array<ScalHbmBuffer, 2> kv_arena;
    std::array<Hy4CardScratch, 2> scr;
    Hy4SharedIO sio;

    std::vector<Hy4LayerWeights> lw;
    Hy4HeadWeights hw;
    Hy4DflyWeights dfw;
    std::array<int, 42> dfly_slot_of_layer{};  // -1 if not a DFly target layer, else 0..4
    std::vector<Hy4LayerCache> lc;

    // Dynamic MME sets for Prefill MoE (1 per card, 2 stages: 0=w1_f8, 1=w2_f8)
    std::array<std::unique_ptr<DirectDynMmeSet>, 2> dyn_moe;

    // Plans
    // Card 0 entry 1->4 stream broadcast for prefill (cuts x_in PCIe DMA 4x: 100.6 MB -> 25.1 MB!)
    std::unordered_map<uint32_t, std::unique_ptr<DirectPlan>> embed_bcast_plans;
    // Card 1 entry dequant (Group-256 INT8 -> BF16) for T in {1, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096}
    std::unordered_map<uint32_t, std::unique_ptr<DirectPlan>> pp_deq_plans;
    // Card 1 final head (hc_head + norm + lm_head + argmax) for T in {1, 4, 8, 16}
    std::unique_ptr<DirectPlan> head_t1;
    std::unique_ptr<DirectPlan> head_t4;
    std::unique_ptr<DirectPlan> head_t8;
    std::unique_ptr<DirectPlan> head_t16;
    // Decode layer plans: [0] = T=1, [1] = T=4, [2] = T=8
    std::array<std::vector<Hy4DecLayerPlans>, 3> dec_plans;
    // Prefill layer plans lazily built per chunk size T in {16..4096} + 4-strip card-shared attention plans!
    std::unordered_map<uint32_t, std::vector<Hy4PfLayerPlans>> pf_plans;
    std::array<std::unordered_map<uint32_t, std::array<Hy4SharedPfAttn, 4>>, 2> pf_shared_attn;
    // Unified Packed MicroBatch plans (per-layer mb_pre/mb_post + card-shared mb_commit + LRU-capped mb_attn!)
    std::unordered_map<uint32_t, std::vector<Hy4MbLayerPlans>> mb_plans;
    std::array<std::unordered_map<uint32_t, std::unique_ptr<DirectPlan>>, 2> mb_commit_swa;
    std::array<std::unordered_map<uint32_t, std::unique_ptr<DirectPlan>>, 2> mb_commit_sp;
    std::array<std::unordered_map<Hy4MbAttnKey, Hy4MbAttnEntry, Hy4MbAttnKeyHash>, 2> mb_attn_cache;
    std::array<uint64_t, 2> mb_attn_tick{0, 0};
    // On-device per-card Sparse idx_tail rollback plans (Card 0 & Card 1)
    std::array<std::unique_ptr<DirectPlan>, 2> idx_rb_plans;
    // DFly2.1 Card 1 plans
    std::unique_ptr<DirectPlan> dfly_fuse_plan;
    std::array<std::array<std::unique_ptr<DirectPlan>, 5>, 5> dfly_layer_plans;  // [dl=0..4][s_bkt_idx=0..4]
    std::unique_ptr<DirectPlan> dfly_lmhead_plan;
    std::unique_ptr<DirectPlan> dfly_lc_plan;
    // Step-indexed DFly2.1 plans for 1-to-2 submit chained autoregressive drafting (0 host round-trip per step!)
    std::array<std::unique_ptr<DirectPlan>, 7> dfly_lc_step_plans;
    std::array<std::unique_ptr<DirectPlan>, 7> dfly_sm_step_plans;
    std::array<std::array<std::unique_ptr<DirectPlan>, 7>, 2> dfly_emb_step_plans;  // [0]=greedy, [1]=stoch
    // On-device exact stochastic sampling & certified top-k plans (Card 1)
    std::unique_ptr<DirectPlan> sm_sample_1_plan;
    std::unique_ptr<DirectPlan> sm_verify_stats_t4;
    std::unique_ptr<DirectPlan> sm_verify_stats_t8;
    std::unique_ptr<DirectPlan> sm_verify_stats_t16;
    std::unique_ptr<DirectPlan> sm_residual_plan;
    std::unique_ptr<DirectPlan> tk_sample_1_plan;
    std::unique_ptr<DirectPlan> tk_verify_t4;
    std::unique_ptr<DirectPlan> tk_verify_t8;
    std::unique_ptr<DirectPlan> tk_verify_t16;

    // Debug dumps
    std::vector<std::vector<uint16_t>> layer_dumps;
    std::vector<uint16_t> hfin_dump;

    // Helpers implemented in hy4_flash_plans.cpp
    DirectPlan* get_or_build_embed_bcast(uint32_t T);
    DirectPlan* get_or_build_pp_deq(uint32_t T);
    DirectPlan* get_or_build_head(uint32_t T);
    DirectPlan* get_or_build_dec_layer(uint32_t l, uint32_t T, uint32_t pos_end, uint32_t g_valid);
    void get_or_build_pf_layer_a(uint32_t l, uint32_t T, uint32_t pos_end, uint32_t g_valid,
                                 std::vector<DirectPlan*>& out_plans, uint32_t strip_idx = 0u);
    DirectPlan* get_or_build_pf_layer_b(uint32_t l, uint32_t T, bool use_4g = false);
    DirectPlan* get_or_build_mb_pre(uint32_t l, uint32_t T_pad);
    DirectPlan* get_or_build_mb_post(uint32_t l, uint32_t T_pad);
    DirectPlan* get_or_build_mb_commit(int card, bool is_swa, uint32_t C_bkt, uint32_t inst = 0u);
    DirectPlan* get_or_build_mb_attn_tile(int card, const Hy4MbAttnKey& key);
    DirectPlan* get_or_build_dfly_fuse();
    DirectPlan* get_or_build_dfly_layer(uint32_t dl, uint32_t s_idx);
    DirectPlan* get_or_build_dfly_lmhead();
    DirectPlan* get_or_build_dfly_lc_step();
    DirectPlan* get_or_build_dfly_lc_step_i(uint32_t step);
    DirectPlan* get_or_build_dfly_sm_step_i(uint32_t step);
    DirectPlan* get_or_build_dfly_emb_step(bool is_stoch, uint32_t prev_step);
    DirectPlan* get_or_build_idx_rollback(int card);
    DirectPlan* get_or_build_sm_sample_1();
    DirectPlan* get_or_build_sm_verify_stats(uint32_t T);
    DirectPlan* get_or_build_sm_residual();
    DirectPlan* get_or_build_tk_sample_1();
    DirectPlan* get_or_build_tk_verify(uint32_t T);

    // Helpers implemented in hy4_flash.cpp
    void init_e4m3fn_lut();
    void init_rope_inv_freq();
    void allocate_kv_and_gsc(uint32_t new_cap);
    void sync_active_slot_to_legacy();
    void sync_legacy_to_active_slot();
    void patch_slot_layer_addrs(DirectPlan* P, uint32_t l, const Hy4LayerCache& cl, uint32_t g_bkt = 0u);
    void run_idx_rollback_card(int card, const Hy4SlotState& sl, uint32_t stream_off, uint32_t new_rem, uint32_t g_start);
    void flush_slot_c0_rollback(uint32_t slot);
    void fill_slot_host_inputs(int slot, std::span<const int32_t> tokens, uint32_t start_pos, uint32_t pad_T,
                               uint32_t kv_slot = 0xFFFFFFFFu);
    void fill_mb_host_inputs(const Hy4PreparedMb& mb);
    void compute_engram_host_for_layer(const Hy4EngramHost& eh, int io_slot,
                                       const std::vector<int32_t>& hist,
                                       uint32_t start_pos, uint32_t n_tok, uint32_t pad_T,
                                       uint32_t dst_row_off = 0u);
    void run_packed_mb_card(int card, const Hy4PreparedMb& mb);
    void run_solo_dec_card(int card, const Hy4PreparedMb& mb, DirectPlan* post_head_plan = nullptr,
                           std::span<const DirectMappedXfer> extra_c1_h2d = {},
                           std::span<const DirectMappedXfer> extra_c1_d2h = {});
    void run_solo_pf_card(int card, const Hy4PreparedMb& mb, bool want_logits,
                          int32_t* out_argmax, std::vector<float>* out_logits);
    void run_decode_step(std::span<const int32_t> tokens, bool want_logits, int32_t* out_argmax,
                         std::vector<float>* out_logits, bool full_head_rows = false,
                         std::array<int32_t, 8>* out_argmax8 = nullptr,
                         DirectPlan* post_head_plan = nullptr,
                         std::span<const DirectMappedXfer> extra_c1_h2d = {},
                         std::span<const DirectMappedXfer> extra_c1_d2h = {});
    void run_prefill_pipeline(std::span<const int32_t> tokens, bool want_logits, int32_t* out_argmax,
                              std::vector<float>* out_logits,
                              const std::function<bool()>* should_yield = nullptr,
                              size_t* out_processed = nullptr);
    void run_pf_moe_half_b(int card, uint32_t l, uint32_t T, uint32_t T_valid,
                           std::span<DirectPlan* const> extra_tails = {},
                           std::span<const DirectMappedXfer> extra_d2h = {});
};

// MME bucket helpers
inline uint32_t hy4_dense_s_idx(uint32_t s_need) {
    if (s_need <= 256) return 0;
    if (s_need <= 512) return 1;
    if (s_need <= 1024) return 2;
    return 3;
}
inline uint32_t hy4_dense_s_val(uint32_t idx) {
    static constexpr uint32_t kS[4] = {256, 512, 1024, 2048};
    return kS[idx];
}
inline uint32_t hy4_idx_g_idx(uint32_t g_valid) {
    if (g_valid <= 1024) return 0;
    if (g_valid <= 2048) return 1;
    if (g_valid <= 4096) return 2;
    if (g_valid <= 8192) return 3;
    if (g_valid <= 16384) return 4;
    if (g_valid <= 32768) return 5;
    return 6;
}
inline uint32_t hy4_idx_g_val(uint32_t idx) {
    static constexpr uint32_t kG[7] = {1024, 2048, 4096, 8192, 16384, 32768, 65536};
    return kG[idx];
}
inline uint32_t hy4_idx_g_key(uint32_t g_valid) {
    if (g_valid <= 65536u) return hy4_idx_g_val(hy4_idx_g_idx(g_valid));
    const uint32_t full = (g_valid / 65536u) * 65536u;
    const uint32_t rem  = g_valid - full;
    return full + (rem ? hy4_idx_g_val(hy4_idx_g_idx(rem)) : 0u);
}

}  // namespace g2e
