// SPDX-License-Identifier: Apache-2.0
// Tencent Hy4.1-flash (HYV4FlashForConditionalGeneration, 220B-A12B, 42L Hybrid MLA+SWA+LatentMoE+Engram+DFly2.1)
// Single-process Dual-Gaudi2 (0-Synapse Direct-SCAL) PP-2 + Host RAM Engram engine.
//
// Parallelism & Memory Layout:
//   - PP-2 across 2x Intel Gaudi2:
//       Card 0 (L0..21):  7 Sparse MLA + 15 SWA MLA, 1 Dense + 21 FP8 LatentMoE, 3 Engram projs (~75.5 GiB HBM)
//       Card 1 (L22..41): 5 Sparse MLA [25,29,33,37,41] + 15 SWA MLA, 20 FP8 LatentMoE, 1 Engram proj,
//                         hc_head + final_norm + lm_head (full V=120832) + 5L DFly2.1 (~73.8 GiB HBM)
//   - Host RAM (0 GiB Gaudi2 HBM):
//       4x Engram N-gram tables (exact IEEE float8_e4m3fn + BF16 scale, 60.24 GiB) + embed.weight (0.69 GiB)
//   - PP-2 L21->L22 boundary: Group-256 symmetric INT8 (12.2 KiB/tok, optional BF16 fallback via G2E_HY4_PP_BF16=1)
//     over zero-copy mapped host staging with double-buffered micro-batch pipelining.
#pragma once

#include "g2e/hy4_vision.hpp"
#include "g2e/weights.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace g2e {

struct Hy4FlashConfig {
    uint32_t num_layers = 42;
    uint32_t full_num_layers = 42;
    uint32_t hidden = 3072;
    uint32_t vocab = 120832;
    uint32_t dense_inter = 13824;
    uint32_t hc_mult = 4;
    float hc_eps = 1e-6f;
    float hc_mag = 2.0f;
    float rms_norm_eps = 1e-5f;
    uint32_t max_position_embeddings = 1048576;

    // MLA + SWA + Compressed Indexer
    uint32_t q_lora_rank = 1024;
    uint32_t kv_lora_rank = 512;
    uint32_t qk_nope_head_dim = 192;
    uint32_t qk_rope_head_dim = 64;
    uint32_t v_head_dim = 256;
    uint32_t sparse_heads = 32;
    uint32_t swa_heads = 64;
    uint32_t sliding_window = 512;
    double rope_theta_sparse = 10000000.0;
    double rope_theta_swa = 10000.0;
    uint32_t index_heads = 16;
    uint32_t index_head_dim = 128;
    uint32_t index_topk = 2048;
    uint32_t index_kpool = 4;

    // LatentMoE
    uint32_t n_routed_experts = 512;
    uint32_t topk = 16;
    uint32_t moe_latent = 1536;
    uint32_t moe_inter = 1536;
    uint32_t shared_inter = 1536;
    float routed_scale = 3.998f;
    float swiglu_limit = 10.0f;
    bool attn_fp8 = true;

    // Engram
    std::vector<uint32_t> engram_layers;
    bool engram_has_tables = true;
    int32_t engram_pad_id = 120002;
    uint32_t engram_lookup_size = 120818;

    // Token IDs
    int32_t bos_token_id = 120000;
    int32_t eos_token_id = 120020;
    int32_t pad_token_id = 120002;
    int32_t image_token_id = 120120;
    int32_t video_token_id = 120124;

    // DFly2.1
    bool has_dfly = false;
    uint32_t dfly_num_layers = 5;
    uint32_t dfly_inter = 9216;
    std::vector<uint32_t> dfly_target_kv_layers = {25, 29, 33, 37, 41};
    int32_t dfly_mask_token_id = 120009;
    uint32_t dfly_block_size = 8;
    uint32_t dfly_lc_rank = 128;
    uint32_t dfly_lc_inter = 3072;
    uint32_t dfly_lc_slots = 7;

    // Per-layer kind flags
    std::vector<bool> is_swa;   // true: sliding_attention (64H), false: deepseek_sparse_attention (32H)
    std::vector<bool> is_moe;   // true: sparse LatentMoE, false: dense FFN

    static Hy4FlashConfig from_pack(const WeightPack& pack);

    uint32_t streams_width() const { return hc_mult * hidden; }  // 12288
    uint32_t kv_dim() const { return kv_lora_rank + qk_rope_head_dim; }  // 576
    uint32_t layer_heads(uint32_t l) const { return is_swa[l] ? swa_heads : sparse_heads; }
    bool layer_attn_fp8(uint32_t l) const { return attn_fp8 && l > 0; }
};

struct Hy4VerifyOut {
    std::array<int32_t, 8> argmax{};
    std::vector<float> logits;  // [n_rows * vocab] F32 when want_logits is true
    uint32_t n_rows = 0;
};

struct Hy4StochStep {
    int32_t tok = 0;
    float Z = 0.0f;
    float max_lg = 0.0f;
    float tok_lg = 0.0f;
    float conf = 1.0f;
};

struct Hy4StochDraftOut {
    std::array<Hy4StochStep, 7> steps{};
    uint32_t k = 0;
};

struct Hy4StochVerifyOut {
    std::array<int32_t, 8> argmax{};
    std::array<float, 8> Z{};
    std::array<float, 8> max_lg{};
    std::array<float, 8> tok_lg{};
    uint32_t n_rows = 0;
};

struct Hy4LogitsTopK {
    std::vector<float> vals;
    std::vector<int32_t> idxs;
    float max_m5 = -3.402823466e+38f;
    float max_m1 = -3.402823466e+38f;
    float Z = 0.0f;
};

// Unified Multi-Slot & Mixed Prefill+Decode Microbatch descriptors (PP-2 async Card 0 || Card 1)
struct Hy4MbSlice {
    uint32_t slot = 0;
    std::vector<int32_t> tokens;
    uint32_t t_off = 0;            // packed row offset inside [0 .. T_pad - 1] (populated by prepare_microbatch)
    uint32_t start_pos = 0;        // slot KV position before this microbatch (populated by prepare_microbatch)
    bool is_verify = false;        // decode/verify slice: compute head for all n_tok rows & save h_fin/dfly_sel
    bool want_last_logit = false;  // finished prefill slice: compute head for last token only
    uint32_t explicit_pos = 0xFFFFFFFFu;  // optional explicit start_pos for pipelining same prefill slot across MB0 || MB1
};

enum class Hy4MbHeadMode : uint8_t {
    ArgmaxOnly = 0,     // greedy verify (0 logit D2H) + last-tok logits for finished prefill
    StochStats = 1,     // full-vocab exact on-device softmax stats (Z/max_lg/tok_lg, 0 logit D2H)
    CertifiedTopK = 2,  // certified on-device Top-K + exact full-vocab Z (top_p/top_k/min_p)
    FullLogits = 3,     // full F32 logits for verify rows
};

struct Hy4MbHeadOut {
    std::vector<std::vector<int32_t>> argmax;
    std::vector<std::vector<float>> Z;
    std::vector<std::vector<float>> max_lg;
    std::vector<std::vector<float>> tok_lg;
    std::vector<std::vector<Hy4LogitsTopK>> topk;
    std::vector<std::vector<float>> logits;  // finished prefill last-tok logits OR full verify logits
};

struct Hy4PreparedMb {
    std::vector<Hy4MbSlice> slices;
    uint32_t T_pad = 0;
    uint32_t T_valid = 0;
    uint32_t T_head = 0;           // packed verify rows at [0 .. T_head - 1]
    bool is_solo_dec = false;      // fast solo decode/verify path (slices.size()==1 && n<=8 && is_verify)
    bool is_solo_pf = false;       // fast solo prefill chunk path (slices.size()==1 && !is_verify && n>=16)
    Hy4MbHeadMode head_mode = Hy4MbHeadMode::ArgmaxOnly;
    std::vector<float> slice_inv_t;
    int io_slot = 0;               // 0 or 1 in Hy4SharedIO (disjoint for concurrent Card 0 || Card 1!)
};

struct Hy4SlotMediaSpan {
    uint32_t tok_start = 0;   // KV position where image_pad (120120) tokens start
    uint32_t rows_tok = 0;    // grid_h / 2
    uint32_t cols_tok = 0;    // grid_w / 2 + 1 (includes per-row image_newline)
    int32_t mrope_start = 0;  // 3D M-RoPE start position (auto-computed in set_slot_media)
    std::shared_ptr<const std::vector<uint16_t>> emb_bf16;  // [rows_tok * cols_tok * 3072] BF16 (optional if already prefilled)

    uint32_t tok_len() const { return rows_tok * cols_tok; }
    int32_t pos_advance() const { return int32_t(std::max(rows_tok, cols_tok)); }
};

class Hy4Flash {
public:
    Hy4Flash(const WeightPack& weights, uint32_t max_context = 32768, uint32_t init_cap = 2048,
             uint32_t num_slots = 1u, const WeightPack* vision_pack = nullptr);
    ~Hy4Flash();
    Hy4Flash(const Hy4Flash&) = delete;
    Hy4Flash& operator=(const Hy4Flash&) = delete;

    const Hy4FlashConfig& config() const;
    uint32_t position() const;
    uint32_t max_context() const;
    uint32_t capacity() const;
    uint32_t split_layer() const;
    uint32_t num_slots() const;
    uint32_t active_slot() const;
    void set_active_slot(uint32_t slot);
    uint32_t slot_position(uint32_t slot) const;
    bool dfly_enabled() const;
    void set_dfly_enabled(bool on);
    void set_sparse_tile16(bool on);

    void reset();
    void reset_slot(uint32_t slot);
    void set_capacity(uint32_t capacity);

    // Optional Card-0 Hy4Vision tower & per-slot multimodal embedding / 3D M-RoPE state
    bool has_vision() const;
    const Hy4VisionConfig& vision_config() const;
    std::vector<uint16_t> encode_image(const VisionImage& img);
    void set_slot_media(uint32_t slot, std::vector<Hy4SlotMediaSpan> spans);
    void clear_slot_media(uint32_t slot);
    void drop_slot_media_embeddings(uint32_t slot);  // frees emb_bf16 after prefill while keeping M-RoPE delta!

    // Fast 0-ms in-place HBM prefix rewind on an idle slot (valid when prefix_len == pos or ((prefix_len&3)==0 && pos-prefix_len<=1536)).
    bool rewind_slot_hbm(uint32_t slot, uint32_t prefix_len);
    // Fast HBM-to-HBM prefix clone across slots (<0.3 ms; valid when prefix_len == src.pos or ((prefix_len&3)==0 && src.pos-prefix_len<=1536)).
    bool copy_slot_prefix_hbm(uint32_t dst_slot, uint32_t src_slot, uint32_t prefix_len);
    // Yieldable 3-stage zero-stall solo prefill (t_fill || Card 0 || Card 1 at 12.9K tok/s, yields at <=300 ms chunk boundary when should_yield()).
    size_t forward_prefill_yieldable(std::span<const int32_t> tokens, bool want_logits,
                                     std::vector<float>* out_logits,
                                     const std::function<bool()>& should_yield);

    // Unified Multi-Slot & Mixed Prefill+Decode PP-2 Pipeline API:
    //   1. prepare_microbatch() on host (packs slices, fills embed/RoPE/Engram in Hy4SharedIO[io_slot])
    //   2. run_microbatch_card0() on Card 0 thread (L0..split-1, touches ONLY rt[0] & mb.io_slot)
    //   3. run_microbatch_card1() on Card 1 thread (Lsplit..L-1 + Head, touches ONLY rt[1] & mb.io_slot)
    //   4. commit_verify_slot_c1() on Card 1 thread (commits slot & schedules deferred Card-0 idx_tail rollback!)
    //   Card 0 on MB_next and Card 1 on MB_cur (with disjoint slots & io_slots 0/1) are 100% thread-safe!
    Hy4PreparedMb prepare_microbatch(int io_slot, std::vector<Hy4MbSlice> slices,
                                     Hy4MbHeadMode head_mode = Hy4MbHeadMode::ArgmaxOnly,
                                     std::span<const float> slice_inv_t = {});
    void run_microbatch_card0(const Hy4PreparedMb& mb);
    Hy4MbHeadOut run_microbatch_card1(const Hy4PreparedMb& mb);
    void commit_verify_slot_c1(uint32_t slot, uint32_t n_keep);

    // Slot-explicit Card-1 DFly2.1 & stochastic sampling (100% Card-1 local, safe during Card 0 parallel run!)
    std::array<int32_t, 7> dfly_draft_slot(uint32_t slot, int32_t anchor_tok, uint32_t max_k = 7u,
                                           float conf_early_stop = 0.0f, uint32_t* out_k_draft = nullptr);
    Hy4StochDraftOut dfly_draft_stoch_slot(uint32_t slot, int32_t anchor_tok, float inv_t,
                                           const std::array<float, 7>& u_draws, uint32_t max_k = 7u,
                                           float conf_early_stop = 0.0f);
    std::array<int32_t, 7> dfly_draft_topk_slot(uint32_t slot, int32_t anchor_tok, float inv_t,
                                                const std::function<int32_t(int, const Hy4LogitsTopK&)>& sample_step,
                                                uint32_t max_k = 7u, float conf_early_stop = 0.0f,
                                                uint32_t* out_k_draft = nullptr);
    int32_t sample_verify_row_stoch_slot(uint32_t global_row, float inv_t, float u_draw);
    int32_t sample_residual_stoch_slot(uint32_t slot, uint32_t global_row, uint32_t dfly_step,
                                       float inv_t, float u_draw, float max_q, float inv_zp, float inv_zq);
    std::vector<float> download_dfly_logits_step_slot(uint32_t slot, uint32_t step) const;
    void save_slot_state_host(uint32_t slot, uint8_t* dst) const;
    void load_slot_state_host(uint32_t slot, const uint8_t* src, uint32_t pos);
    bool load_slot_state_host_prefix(uint32_t slot, const uint8_t* src, uint32_t saved_pos, uint32_t restore_len);

    // Forward tokens (PP-2 micro-batched prefill for chunks <= 512 + fused decode for T=1..8).
    // Returns F32 [vocab] logits of the last token when want_logits is true.
    std::vector<float> forward(std::span<const int32_t> tokens, bool want_logits = true);
    int32_t forward_argmax(std::span<const int32_t> tokens);

    // Card-1-local DFly2.1 speculative decoding (0 cross-card sync, 100% lossless vs T=1!).
    // Drafts 7 speculative tokens starting from `anchor_tok` at current `position()` using saved target h_fin[source_row].
    // Passing `source_row = 0xFFFFFFFFu` (default) automatically uses the last committed target row (0 after forward/load, n_keep-1 after commit_verify).
    // If `draft_logits_out` is non-null, fills [7 * vocab] F32 corrected logits for exact stochastic rejection sampling.
    // If `sample_step` is provided, calls it on each step's corrected logits [vocab] to pick the next autoregressive token;
    // otherwise uses on-device greedy argmax (zero logit D2H!).
    std::array<int32_t, 7> dfly_draft(int32_t anchor_tok, uint32_t source_row = 0xFFFFFFFFu,
                                      std::array<float, 7>* conf_probs = nullptr,
                                      std::vector<float>* draft_logits_out = nullptr,
                                      const std::function<int32_t(int, const float*)>& sample_step = {},
                                      float conf_early_stop = 0.0f,
                                      uint32_t* out_k_draft = nullptr);

    // Verify 1..8 tokens ([anchor_tok, d0..d6]) in one PP-2 T=4/8 forward pass, then commit `n_keep` (1..n) accepted tokens.
    Hy4VerifyOut verify_block(std::span<const int32_t> tokens, bool want_logits = false);
    void commit_verify(uint32_t n_keep);

    // Zero-logit-D2H on-device exact full-vocab softmax stochastic DFly2.1 (for T>0, top_p>=1, top_k<=0, min_p<=0!).
    Hy4StochDraftOut dfly_draft_stoch(int32_t anchor_tok, float inv_t,
                                      const std::array<float, 7>& u_draws,
                                      float conf_early_stop = 0.0f,
                                      uint32_t source_row = 0xFFFFFFFFu);
    Hy4StochVerifyOut verify_block_stoch(std::span<const int32_t> tokens, float inv_t);
    int32_t sample_verify_row_stoch(uint32_t row, float inv_t, float u_draw);
    int32_t sample_residual_stoch(uint32_t row, uint32_t dfly_step, float inv_t, float u_draw,
                                  float max_q, float inv_zp, float inv_zq);

    // Certified on-device Top-K (m5_logits_topk_f32 + exact full-vocab Z) for fast 100% lossless top_p/top_k/min_p!
    std::array<int32_t, 7> dfly_draft_topk(int32_t anchor_tok, float inv_t,
                                           const std::function<int32_t(int, const Hy4LogitsTopK&)>& sample_step,
                                           float conf_early_stop = 0.0f,
                                           uint32_t* out_k_draft = nullptr,
                                           uint32_t source_row = 0xFFFFFFFFu);
    std::vector<Hy4LogitsTopK> verify_block_topk(std::span<const int32_t> tokens, float inv_t,
                                                 std::array<int32_t, 8>* out_argmax = nullptr);
    std::vector<float> download_dfly_logits_step(uint32_t step) const;
    std::vector<float> download_verify_logits_row(uint32_t row) const;

    // Debug dumps (last token's BF16 [4*3072] after each layer + BF16 [3072] h_final)
    void set_dump(bool on);
    const std::vector<std::vector<uint16_t>>& dumps() const;
    const std::vector<uint16_t>& dump_h_final() const;

    // Prefix cache snapshot save/restore (KV caches + Compressed Indexer caches + Engram token history)
    uint64_t state_bytes(uint32_t pos) const;
    void save_state_host(uint8_t* dst) const;
    void load_state_host(const uint8_t* src, uint32_t pos);

    double last_ms() const;
    std::string engine_summary() const;
    void debug_op_profile();

    struct Impl;
private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace g2e
