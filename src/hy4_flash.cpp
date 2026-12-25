// SPDX-License-Identifier: Apache-2.0
// Tencent Hy4.1-flash (220B-A12B) single-process Dual-Gaudi2 (0-Synapse Direct-SCAL) PP-2 + Host RAM Engram engine.
#include "hy4_flash_internal.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace g2e {

namespace {

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(r >> 16);
}

inline float bf16_round(float f) {
    return bf16_to_f32(f32_to_bf16(f));
}

struct RawFd {
    int fd = -1;
    explicit RawFd(const std::string& path) : fd(::open(path.c_str(), O_RDONLY)) {
        if (fd < 0) throw std::runtime_error("hy4: open failed: " + path + ": " + std::strerror(errno));
    }
    ~RawFd() { if (fd >= 0) ::close(fd); }
    void pread_all(void* dst, uint64_t bytes, uint64_t off) const {
        auto* p = static_cast<char*>(dst);
        while (bytes > 0) {
            ssize_t n = ::pread(fd, p, bytes, off_t(off));
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error(std::string("hy4: pread failed: ") + std::strerror(errno));
            }
            if (n == 0) throw std::runtime_error("hy4: unexpected EOF");
            p += n;
            off += uint64_t(n);
            bytes -= uint64_t(n);
        }
    }
};

struct UploadItem {
    uint64_t dst_off = 0;
    uint64_t file_off = 0;
    uint64_t bytes = 0;
    uint64_t* target_ptr = nullptr;
    bool interleave_128 = false;
    bool f32_hc8_to_bf16_16 = false;
    bool f32_to_bf16 = false;
};

void convert_hc8_f32_to_bf16_16_inplace(void* ptr, uint64_t bytes) {
    // Converts [8, 12288] F32 (384 KiB) -> [16, 12288] BF16 (384 KiB, rows 8..15 zeroed) in-place!
    const uint64_t n_f32 = bytes / sizeof(float);
    const float* src = static_cast<const float*>(ptr);
    uint16_t* dst = static_cast<uint16_t*>(ptr);
    for (uint64_t i = 0; i < n_f32; ++i) {
        dst[i] = f32_to_bf16(src[i]);
    }
    std::memset(dst + n_f32, 0, n_f32 * sizeof(uint16_t));
}

void interleave_f32_128_inplace(void* ptr, uint64_t bytes) {
    float* p = static_cast<float*>(ptr);
    const uint64_t n_blocks = bytes / (128ull * sizeof(float));
    float tmp[128];
    for (uint64_t b = 0; b < n_blocks; ++b) {
        float* blk = p + b * 128ull;
        for (int i = 0; i < 64; ++i) {
            tmp[i]      = blk[2 * i];
            tmp[64 + i] = blk[2 * i + 1];
        }
        std::memcpy(blk, tmp, 128u * sizeof(float));
    }
}

// Greedily decompose a 16-aligned count into captured MME tiles {512, 384, 256, 192, 128, 96, 64, 32, 16}.
template <typename Fn>
void decompose_m16(uint32_t m_pad, Fn&& fn) {
    static constexpr uint32_t kTiles[] = {512, 384, 256, 192, 128, 96, 64, 32, 16};
    uint32_t rem = m_pad;
    uint32_t off = 0;
    while (rem > 0) {
        for (uint32_t t : kTiles) {
            if (rem >= t) {
                fn(off, t);
                off += t;
                rem -= t;
                break;
            }
        }
    }
}

void alloc_shared_io(Hy4SharedIO& sio, DirectRuntime& rt0, DirectRuntime& rt1) {
    uint64_t cur = 0;
    auto bump = [&](uint64_t bytes) {
        cur = hy4_align_up(cur, 4096);
        uint64_t off = cur;
        cur += bytes;
        return off;
    };
    const uint64_t T = Hy4SharedIO::kMaxChunk;
    for (int s = 0; s < 3; ++s) {
        sio.x_in[s]      = bump(T * 12288ull * 2ull);
        sio.pp_i8[s]     = bump(T * 12288ull);
        sio.pp_sc[s]     = bump(T * 64ull * 4ull);
        sio.pp_bf16[s]   = bump(T * 12288ull * 2ull);
        for (int e = 0; e < 4; ++e) sio.eng_emb[s][e] = bump(T * 1536ull * 2ull);
        sio.ple_mask[s]  = bump(T * 4ull);
        sio.pos[s]       = bump(T * 4ull);
        sio.cos_hi_sp[s] = bump(T * 64ull * 4ull);
        sio.sin_hi_sp[s] = bump(T * 64ull * 4ull);
        sio.cos_lo_sp[s] = bump(T * 64ull * 4ull);
        sio.sin_lo_sp[s] = bump(T * 64ull * 4ull);
        sio.cos_hi_sw[s] = bump(T * 64ull * 4ull);
        sio.sin_hi_sw[s] = bump(T * 64ull * 4ull);
        sio.cos_lo_sw[s] = bump(T * 64ull * 4ull);
        sio.sin_lo_sw[s] = bump(T * 64ull * 4ull);
    }
    for (int s = 0; s < 2; ++s) {
        sio.moe_idx_out[s]    = bump(T * 16ull * 4ull);
        sio.pf_exp_off_in[s]  = bump(1040ull * 4ull);
        sio.pf_flat_tok_in[s] = bump(uint64_t(Hy4CardScratch::kMaxR) * 4ull);
        sio.pf_row_exp_in[s]  = bump(uint64_t(Hy4CardScratch::kMaxR) * 4ull);
        sio.pf_tok_rows_in[s] = bump(T * 16ull * 4ull);
        sio.rb_cs_buf[s]      = bump(128ull * 4ull);
    }
    sio.out_logits   = bump(uint64_t(Hy4SharedIO::kMaxLogitRows) * 120832ull * 4ull);
    sio.out_argmax_i = bump(uint64_t(Hy4SharedIO::kMaxLogitRows) * 4ull);
    sio.out_argmax_v = bump(uint64_t(Hy4SharedIO::kMaxLogitRows) * 4ull);
    sio.dump_x       = bump(12288ull * 2ull);
    sio.dump_hfin    = bump(3072ull * 2ull);
    sio.dfly_emb     = bump(7ull * 3072ull * 2ull);
    sio.dfly_prev    = bump(3072ull * 2ull);
    sio.dfly_conf    = bump(64ull * 4ull);
    sio.dfly_pos     = bump(7ull * 4ull);
    sio.dfly_cos_hi  = bump(7ull * 64ull * 4ull);
    sio.dfly_sin_hi  = bump(7ull * 64ull * 4ull);
    sio.dfly_cos_lo  = bump(7ull * 64ull * 4ull);
    sio.dfly_sin_lo  = bump(7ull * 64ull * 4ull);
    sio.sm_stats     = bump(32ull * 64ull * 4ull);
    sio.sm_tok_in    = bump(32ull * 4ull);
    sio.sm_tok_out   = bump(32ull * 4ull);
    sio.tk_val       = bump(16ull * 6ull * 256ull * 4ull);
    sio.tk_idx       = bump(16ull * 6ull * 256ull * 4ull);
    sio.tk_meta      = bump(16ull * 6ull * 64ull * 4ull);
    sio.total_bytes  = hy4_align_up(cur, 4096);

    if (::posix_memalign(&sio.base, 4096, sio.total_bytes) != 0 || !sio.base) {
        throw std::bad_alloc();
    }
    std::memset(sio.base, 0, sio.total_bytes);
    (void)::mlock(sio.base, sio.total_bytes);
    sio.dev_va[0] = rt0.map_host_memory(sio.base, sio.total_bytes);
    sio.dev_va[1] = rt1.map_host_memory(sio.base, sio.total_bytes);
}

void alloc_card_scratch(Hy4CardScratch& S, DirectRuntime& rt, int card) {
    uint64_t cur = 0;
    std::vector<uint64_t*> hbm_ptrs;
    hbm_ptrs.reserve(80);
    auto bump_hbm = [&](uint64_t& dst, uint64_t bytes) {
        cur = hy4_align_up(cur, 4096);
        dst = cur;
        cur += bytes;
        hbm_ptrs.push_back(&dst);
    };
    const bool use_sram = !(std::getenv("G2E_HY4_NO_SRAM") && std::getenv("G2E_HY4_NO_SRAM")[0] == '1');
    const uint64_t sram_base  = use_sram ? rt.sram_base() : 0ull;
    const uint64_t sram_limit = use_sram ? rt.sram_usable() : 0ull;
    uint64_t sram_cur = 0;
    auto bump_sram_or_hbm = [&](uint64_t& dst, uint64_t bytes) {
        const uint64_t aligned = hy4_align_up(sram_cur, 4096);
        if (sram_base != 0ull && aligned + bytes <= sram_limit) {
            dst = sram_base + aligned;
            sram_cur = aligned + bytes;
        } else {
            bump_hbm(dst, bytes);
        }
    };

    const uint64_t T  = Hy4CardScratch::kMaxT;      // 4096 (macro-chunk MoE buffers)
    const uint64_t TS = Hy4CardScratch::kMaxStrip;  // 1024 (strip-level Attention buffers)
    const uint64_t R  = Hy4CardScratch::kMaxR;      // 73728

    // Priority On-Die 48 MiB SRAM placements (12 TB/s vs 2.45 TB/s HBM!):
    //   Primary [0 .. 46.0 MiB): Attention 2-slot ping-pong (40-42M) OR Decode KV gather+scores+probs (46M).
    //   Alias A [0 .. 32.0 MiB): Indexer Part-1 idx_raw (32M, strictly disjoint from Attention Part-2!).
    //   Alias B [0 ..  0.8 MiB): Decode TPC MoE scratch + Head 2-stage argmax partials (disjoint from Attention!).
    bump_sram_or_hbm(S.kv_gather_full, 8ull * 2048ull * 576ull * 2ull);
    bump_sram_or_hbm(S.kv_gather_c,    8ull * 2048ull * 512ull * 2ull);
    bump_sram_or_hbm(S.scores,         32ull * 32ull * 2048ull * 4ull);
    bump_sram_or_hbm(S.probs,          32ull * 32ull * 2048ull * 2ull);

    if (sram_base != 0ull && sram_limit >= (46ull << 20)) {
        S.attn_sram_base = sram_base;
        S.idx_raw = sram_base;  // 32 MiB on-die SRAM (aliases kv_gather_full + kv_gather_c!)
        uint64_t moe_sram = 0;
        auto bump_moe_sram = [&](uint64_t& dst, uint64_t bytes) {
            moe_sram = hy4_align_up(moe_sram, 4096);
            dst = sram_base + moe_sram;
            moe_sram += bytes;
        };
        bump_moe_sram(S.u_exp,           129ull * 4ull);
        bump_moe_sram(S.u_cnt,           128ull * 4ull);
        bump_moe_sram(S.u_tok,           128ull * 4ull * 4ull);
        bump_moe_sram(S.u_slot,          128ull * 4ull * 4ull);
        bump_moe_sram(S.dec_act_f8,      8ull * 16ull * 1536ull);
        bump_moe_sram(S.dec_act_sc,      8ull * 16ull * 6ull * 64ull * 4ull);
        bump_moe_sram(S.dec_ys,          8ull * 16ull * 1536ull * 2ull);
        bump_hbm(S.argmax_part_val,      32ull * 64ull * 4ull);
        bump_hbm(S.argmax_part_idx,      32ull * 64ull * 4ull);
    } else {
        bump_hbm(S.attn_sram_base,  46ull << 20);
        bump_hbm(S.idx_raw,         64ull << 20);
        bump_hbm(S.u_exp,           129ull * 4ull);
        bump_hbm(S.u_cnt,           128ull * 4ull);
        bump_hbm(S.u_tok,           128ull * 4ull * 4ull);
        bump_hbm(S.u_slot,          128ull * 4ull * 4ull);
        bump_hbm(S.dec_act_f8,      8ull * 16ull * 1536ull);
        bump_hbm(S.dec_act_sc,      8ull * 16ull * 6ull * 64ull * 4ull);
        bump_hbm(S.dec_ys,          8ull * 16ull * 1536ull * 2ull);
        bump_hbm(S.argmax_part_val, 32ull * 64ull * 4ull);
        bump_hbm(S.argmax_part_idx, 32ull * 64ull * 4ull);
    }

    // Macro-chunk buffers (sized for T = 4096)
    bump_hbm(S.x_cur,      T * 12288ull * 2ull);
    bump_hbm(S.pp_i8,      T * 12288ull);
    bump_hbm(S.pp_sc,      T * 64ull * 4ull);
    bump_hbm(S.post_hc,    T * 64ull * 4ull);
    bump_hbm(S.ffn_h_bf16, T * 3072ull * 2ull);
    for (int e = 0; e < 3; ++e) bump_hbm(S.eng_emb[e], T * 1536ull * 2ull);
    bump_hbm(S.ple_mask,   T * 4ull);
    bump_hbm(S.pos,        T * 4ull);
    bump_hbm(S.rb_cs_buf,  128ull * 4ull);
    bump_hbm(S.cos_hi_sp,  T * 64ull * 4ull);
    bump_hbm(S.sin_hi_sp,  T * 64ull * 4ull);
    bump_hbm(S.cos_lo_sp,  T * 64ull * 4ull);
    bump_hbm(S.sin_lo_sp,  T * 64ull * 4ull);
    bump_hbm(S.cos_hi_sw,  T * 64ull * 4ull);
    bump_hbm(S.sin_hi_sw,  T * 64ull * 4ull);
    bump_hbm(S.cos_lo_sw,  T * 64ull * 4ull);
    bump_hbm(S.sin_lo_sw,  T * 64ull * 4ull);

    // Strip-level buffers (sized for TS = 2048; large Attention & L0-Dense buffers are zero-cost aliased into dead MoE scratch below!)
    bump_hbm(S.hc_dots,      TS * 16ull * 4ull);
    bump_hbm(S.h_bf16,       TS * 3072ull * 2ull);
    bump_hbm(S.h_f8,         TS * 3072ull);
    bump_hbm(S.h_xsc,        TS * 64ull * 4ull);
    bump_hbm(S.h_f32,        TS * 3072ull * 4ull);

    bump_hbm(S.q_a_out,      TS * 1024ull * 2ull);
    bump_hbm(S.q_resid_bf16, TS * 1024ull * 2ull);
    bump_hbm(S.q_resid_f8,   TS * 1024ull);
    bump_hbm(S.q_resid_xsc,  TS * 64ull * 4ull);
    bump_hbm(S.q_full_sub,   64ull * 32ull * 576ull * 2ull);
    bump_hbm(S.kv_raw,       TS * 576ull * 2ull);
    bump_hbm(S.ctx_sub,      64ull * 32ull * 512ull * 2ull);
    bump_hbm(S.o_in_xsc,     TS * 64ull * 4ull);
    bump_hbm(S.attn_out,     TS * 3072ull * 2ull);

    bump_hbm(S.idx_q,         TS * 16ull * 128ull * 2ull);
    bump_hbm(S.idx_tk_raw,    TS * 128ull * 2ull);
    bump_hbm(S.idx_iw_bf16,   TS * 16ull * 2ull);
    bump_hbm(S.idx_iw_f32,    TS * 64ull * 4ull);
    bump_hbm(S.idx_tk_stream, (TS + 4ull) * 128ull * 2ull);
    bump_hbm(S.idx_grp_cos,   ((TS + 4ull) / 4ull + 2ull) * 64ull * 4ull);
    bump_hbm(S.idx_grp_sin,   ((TS + 4ull) / 4ull + 2ull) * 64ull * 4ull);
    bump_hbm(S.idx_sel,       TS * 2048ull * 4ull);

    bump_hbm(S.sh_gu,         T * 3072ull * 2ull);
    bump_hbm(S.sh_act,        T * 1536ull * 2ull);
    bump_hbm(S.sh_out,        T * 3072ull * 2ull);
    bump_hbm(S.router_logits, TS * 512ull * 4ull);
    bump_hbm(S.moe_idx,       T * 16ull * 4ull);
    bump_hbm(S.moe_rw,        T * 64ull * 4ull);
    bump_hbm(S.moe_lat,       TS * 1536ull * 2ull);
    bump_hbm(S.moe_lat_f8,    T * 1536ull);
    bump_hbm(S.moe_lat_sc,    T * 64ull * 4ull);
    bump_hbm(S.moe_lat_out,   T * 1536ull * 2ull);
    bump_hbm(S.moe_out,       T * 3072ull * 2ull);

    bump_hbm(S.pf_hist,     512ull * 4ull);
    bump_hbm(S.pf_flat_tok, R * 4ull);
    bump_hbm(S.pf_row_exp,  R * 4ull);
    if (sram_base != 0ull && sram_limit >= (46ull << 20)) {
        // Alias MoE scale & metadata tables into 46 MiB on-die SRAM (disjoint in time from a_p2 attention -> 14x lower latency!):
        //   0..18.0 MiB: pf_lat_sc [64, 73728] F32 (at T<=8 only 0..0.5 MiB used -> 1..16 MiB hosts dec_pf_lat_f8 + dec_pf_gu_raw!)
        //   19..37.0 MiB: pf_act_sc [64, 73728] F32 (at T<=8 only 19..19.5 MiB used -> 20..29 MiB hosts dec_pf_act_f8 + dec_pf_y_raw!)
        //   38..38.25 MiB: pf_tok_rows [16, 4096] I32
        //   38.5..38.51 MiB: pf_exp_off [1040] I32
        S.pf_lat_sc     = S.attn_sram_base + 0ull;
        S.pf_act_sc     = S.attn_sram_base + (19ull << 20);
        S.pf_tok_rows   = S.attn_sram_base + (38ull << 20);
        S.pf_exp_off    = S.attn_sram_base + (38ull << 20) + (512ull << 10);
        S.dec_pf_lat_f8 = S.attn_sram_base + (1ull << 20);
        S.dec_pf_gu_raw = S.attn_sram_base + (4ull << 20);
        S.dec_pf_act_f8 = S.attn_sram_base + (20ull << 20);
        S.dec_pf_y_raw  = S.attn_sram_base + (23ull << 20);
    } else {
        bump_hbm(S.pf_exp_off,  1040ull * 4ull);
        bump_hbm(S.pf_tok_rows, T * 16ull * 4ull);
        bump_hbm(S.pf_lat_sc,   R * 64ull * 4ull);
        bump_hbm(S.pf_act_sc,   R * 64ull * 4ull);
    }
    bump_hbm(S.pf_lat_f8,   R * 1536ull);
    bump_hbm(S.pf_gu_raw,   R * 3072ull * 2ull);
    bump_hbm(S.pf_act_f8,   R * 1536ull);
    bump_hbm(S.pf_y_raw,    R * 1536ull * 2ull);

    if (card == 1) {
        bump_hbm(S.h_fin,         32ull * 3072ull * 2ull);
        bump_hbm(S.logits,        33ull * 120832ull * 4ull);
        bump_hbm(S.argmax_idx,    33ull * 4ull);
        bump_hbm(S.argmax_val,    33ull * 4ull);
        bump_hbm(S.dfly_corr_all, 7ull * 120832ull * 4ull);
        bump_hbm(S.sm_part_z,     32ull * 64ull * 4ull);
        bump_hbm(S.sm_out_stats,  32ull * 64ull * 4ull);
        bump_hbm(S.sm_tok_in,     32ull * 4ull);
        bump_hbm(S.sm_out_tok,    32ull * 4ull);
        bump_hbm(S.tk_part_val,   16ull * 6ull * 256ull * 4ull);
        bump_hbm(S.tk_part_idx,   16ull * 6ull * 256ull * 4ull);
        bump_hbm(S.tk_part_meta,  16ull * 6ull * 64ull * 4ull);
        // Place ALL 10.1 MiB DFly2.1 scratch in Card 1 on-die SRAM [0..12 MiB) (100% disjoint from scores/probs @ 34..46 MiB!)
        if (sram_base != 0ull && sram_limit >= (46ull << 20)) {
            uint64_t df_sram = 0;
            auto bump_df_sram = [&](uint64_t& dst, uint64_t bytes) {
                df_sram = hy4_align_up(df_sram, 4096);
                dst = sram_base + df_sram;
                df_sram += bytes;
            };
            bump_df_sram(S.dfly_x,        7ull * 3072ull * 2ull);
            bump_df_sram(S.dfly_h,        7ull * 3072ull * 2ull);
            bump_df_sram(S.dfly_eh_in,    6144ull * 2ull);
            bump_df_sram(S.dfly_fused,    3072ull * 2ull);
            bump_df_sram(S.dfly_prev,     3072ull * 2ull);
            bump_df_sram(S.dfly_mlp_gu,   7ull * 18432ull * 2ull);
            bump_df_sram(S.dfly_mlp_act,  7ull * 9216ull * 2ull);
            bump_df_sram(S.dfly_kv_full,  2176ull * 576ull * 2ull);
            bump_df_sram(S.dfly_kv_c,     2176ull * 512ull * 2ull);
            bump_df_sram(S.dfly_sel,      7ull * 2176ull * 4ull);
            bump_df_sram(S.dfly_lc_gu,    6144ull * 2ull);
            bump_df_sram(S.dfly_lc_act,   3072ull * 2ull);
            bump_df_sram(S.dfly_lc_low,   128ull * 2ull);
            bump_df_sram(S.dfly_lc_delta, 120832ull * 4ull);
            bump_df_sram(S.dfly_corr_lg,  120832ull * 4ull);
            bump_df_sram(S.dfly_conf,     64ull * 4ull);
            bump_df_sram(S.dfly_base_lg,  7ull * 120832ull * 4ull);
        } else {
            bump_hbm(S.dfly_x,        7ull * 3072ull * 2ull);
            bump_hbm(S.dfly_h,        7ull * 3072ull * 2ull);
            bump_hbm(S.dfly_eh_in,    6144ull * 2ull);
            bump_hbm(S.dfly_fused,    3072ull * 2ull);
            bump_hbm(S.dfly_prev,     3072ull * 2ull);
            bump_hbm(S.dfly_mlp_gu,   7ull * 18432ull * 2ull);
            bump_hbm(S.dfly_mlp_act,  7ull * 9216ull * 2ull);
            bump_hbm(S.dfly_kv_full,  2176ull * 576ull * 2ull);
            bump_hbm(S.dfly_kv_c,     2176ull * 512ull * 2ull);
            bump_hbm(S.dfly_sel,      7ull * 2176ull * 4ull);
            bump_hbm(S.dfly_lc_gu,    6144ull * 2ull);
            bump_hbm(S.dfly_lc_act,   3072ull * 2ull);
            bump_hbm(S.dfly_lc_low,   128ull * 2ull);
            bump_hbm(S.dfly_lc_delta, 120832ull * 4ull);
            bump_hbm(S.dfly_corr_lg,  120832ull * 4ull);
            bump_hbm(S.dfly_conf,     64ull * 4ull);
            bump_hbm(S.dfly_base_lg,  7ull * 120832ull * 4ull);
        }
    }

    S.buf = ScalHbmBuffer(rt, hy4_align_up(cur, 4096));
    const uint64_t base = S.buf.address();
    for (uint64_t* p : hbm_ptrs) *p += base;

    // Zero-extra-HBM aliasing of TS=2048 Attention & L0-Dense scratch into dead-during-Attention MoE buffers!
    // Strictly disjoint in time from pb(l) MoE; frees ~340 MiB HBM/card for KV headroom:
    //   pf_gu_raw (456 MiB): q_abs[128M] | ctx_full[128M] | gate_raw[64M] | v_out[64M] | q_raw[64M]  (= 448M <= 456M)
    //   pf_lat_f8 (114 MiB): o_in_bf16[64M] | o_in_f8[32M] | q_rope[16M]                              (= 112M <= 114M)
    //   pf_act_f8 (114 MiB): q_full_sp[72M] (a_p2) / eng_proj[60M] (a_pre, disjoint!)                 (=  72M <= 114M)
    //   pf_y_raw  (228 MiB): SWA ring PV temp[128M] / ctx_sp[64M] (Sparse only) | q_nope[48M]         (= 176M <= 228M)
    S.q_abs     = S.pf_gu_raw + (0ull   << 20);
    S.ctx_full  = S.pf_gu_raw + (128ull << 20);
    S.gate_raw  = S.pf_gu_raw + (256ull << 20);
    S.v_out     = S.pf_gu_raw + (320ull << 20);
    S.q_raw     = S.pf_gu_raw + (384ull << 20);
    if (card == 0) {
        // L0 Dense FFN runs strictly AFTER L0 attention finishes (disjoint from q_abs/ctx_full!)
        S.dns_gu  = S.pf_gu_raw + (0ull   << 20);  // 108 MiB
        S.dns_act = S.pf_gu_raw + (128ull << 20);  //  54 MiB
    }
    S.o_in_bf16 = S.pf_lat_f8 + (0ull   << 20);
    S.o_in_f8   = S.pf_lat_f8 + (64ull  << 20);
    S.q_rope    = S.pf_lat_f8 + (96ull  << 20);
    S.q_full_sp = S.pf_act_f8 + (0ull   << 20);
    S.eng_proj  = S.pf_act_f8 + (0ull   << 20);
    S.ctx_sp    = S.pf_y_raw  + (0ull   << 20);
    S.q_nope    = S.pf_y_raw  + (128ull << 20);
    if (S.dec_pf_lat_f8 == 0ull) {
        S.dec_pf_lat_f8 = S.pf_lat_f8;
        S.dec_pf_gu_raw = S.pf_gu_raw;
        S.dec_pf_act_f8 = S.pf_act_f8;
        S.dec_pf_y_raw  = S.pf_y_raw;
    }
}

}  // namespace

Hy4FlashConfig Hy4FlashConfig::from_pack(const WeightPack& pack) {
    const auto j = nlohmann::json::parse(pack.header_json());
    const auto& c = j.at("config");
    Hy4FlashConfig cfg;
    cfg.num_layers        = c.at("num_hidden_layers").get<uint32_t>();
    cfg.full_num_layers   = c.value("full_num_hidden_layers", cfg.num_layers);
    cfg.hidden            = c.value("hidden_size", 3072u);
    cfg.vocab             = c.value("vocab_size", 120832u);
    cfg.dense_inter       = c.value("intermediate_size", 13824u);
    cfg.hc_mult           = c.value("hc_mult", 4u);
    cfg.hc_eps            = c.value("hc_eps", 1e-6f);
    cfg.hc_mag            = c.value("hc_magnitude", 2.0f);
    cfg.rms_norm_eps      = c.value("rms_norm_eps", 1e-5f);
    cfg.max_position_embeddings = c.value("max_position_embeddings", 1048576u);

    cfg.q_lora_rank       = c.value("q_lora_rank", 1024u);
    cfg.kv_lora_rank      = c.value("kv_lora_rank", 512u);
    cfg.qk_nope_head_dim  = c.value("qk_nope_head_dim", 192u);
    cfg.qk_rope_head_dim  = c.value("qk_rope_head_dim", 64u);
    cfg.v_head_dim        = c.value("v_head_dim", 256u);
    cfg.sparse_heads      = c.value("sparse_heads", 32u);
    cfg.swa_heads         = c.value("swa_heads", 64u);
    cfg.sliding_window    = c.value("sliding_window", 512u);
    cfg.rope_theta_sparse = c.value("rope_theta_sparse", 10000000.0);
    cfg.rope_theta_swa    = c.value("rope_theta_swa", 10000.0);
    cfg.index_heads       = c.value("index_n_heads", 16u);
    cfg.index_head_dim    = c.value("index_head_dim", 128u);
    cfg.index_topk        = c.value("index_topk", 2048u);
    cfg.index_kpool       = c.value("index_kpool", 4u);

    cfg.n_routed_experts  = c.value("n_routed_experts", 512u);
    cfg.topk              = c.value("num_experts_per_tok", 16u);
    cfg.moe_latent        = c.value("moe_latent", 1536u);
    cfg.moe_inter         = c.value("moe_inter", 1536u);
    cfg.shared_inter      = c.value("shared_inter", 1536u);
    cfg.routed_scale      = c.value("routed_scaling_factor", 3.998f);
    cfg.swiglu_limit      = c.value("swiglu_limit", 10.0f);
    cfg.attn_fp8          = c.value("attn_fp8", true);

    cfg.engram_layers     = c.value("engram_layers", std::vector<uint32_t>{});
    cfg.engram_has_tables = c.value("engram_has_tables", true);
    cfg.engram_pad_id     = c.value("engram_pad_id", 120002);
    cfg.engram_lookup_size = c.value("engram_lookup_size", 120818u);

    cfg.bos_token_id      = c.value("bos_token_id", 120000);
    cfg.eos_token_id      = c.value("eos_token_id", 120020);
    cfg.pad_token_id      = c.value("pad_token_id", 120002);
    cfg.image_token_id    = c.value("image_token_id", 120120);
    cfg.video_token_id    = c.value("video_token_id", 120124);

    cfg.has_dfly          = c.value("has_dfly", false);
    cfg.dfly_num_layers   = c.value("dfly_num_layers", 5u);
    cfg.dfly_inter        = c.value("dfly_intermediate_size", 9216u);
    cfg.dfly_target_kv_layers = c.value("dfly_target_kv_layers", std::vector<uint32_t>{25, 29, 33, 37, 41});
    cfg.dfly_mask_token_id = c.value("dfly_mask_token_id", 120009);
    cfg.dfly_block_size   = c.value("dfly_block_size", 8u);
    cfg.dfly_lc_rank      = c.value("dfly_lc_rank", 128u);
    cfg.dfly_lc_inter     = c.value("dfly_lc_inter", 3072u);
    cfg.dfly_lc_slots     = c.value("dfly_lc_slots", 7u);

    cfg.is_swa.resize(cfg.num_layers);
    cfg.is_moe.resize(cfg.num_layers);
    const auto& lts = c.at("layer_types");
    const auto& mts = c.at("mlp_layer_types");
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        cfg.is_swa[l] = (lts.at(l).get<std::string>() == "sliding_attention");
        cfg.is_moe[l] = (mts.at(l).get<std::string>() == "sparse");
    }
    return cfg;
}

void Hy4Flash::Impl::init_e4m3fn_lut() {
    for (uint32_t b = 0; b < 256; ++b) {
        const float sgn = (b & 0x80u) ? -1.0f : 1.0f;
        const uint32_t exp = (b >> 3) & 0xfu;
        const uint32_t man = b & 0x7u;
        float mag = 0.0f;
        if (exp == 0) {
            mag = std::ldexp(float(man), -9);
        } else if (exp == 15 && man == 7) {
            mag = 0.0f;  // NaN code unused
        } else {
            mag = std::ldexp(float(8u + man), int(exp) - 10);
        }
        e4m3fn_lut[b] = sgn * mag;
    }
}

void Hy4Flash::Impl::init_rope_inv_freq() {
    for (int k = 0; k < 32; ++k) {
        inv_freq_sp[k] = 1.0 / std::pow(cfg.rope_theta_sparse, double(2 * k) / 64.0);
        inv_freq_sw[k] = 1.0 / std::pow(cfg.rope_theta_swa,    double(2 * k) / 64.0);
    }
}

void Hy4Flash::Impl::sync_active_slot_to_legacy() {
    auto& sl = slots[active_slot];
    pos = sl.pos;
    pending_verify_anchor = sl.pending_verify_anchor;
    pending_verify_n = sl.pending_verify_n;
    has_pending_verify = sl.has_pending_verify;
    last_dfly_row = sl.last_dfly_row;
    lc = sl.lc;
}

void Hy4Flash::Impl::sync_legacy_to_active_slot() {
    auto& sl = slots[active_slot];
    sl.pos = pos;
    sl.pending_verify_anchor = pending_verify_anchor;
    sl.pending_verify_n = pending_verify_n;
    sl.has_pending_verify = has_pending_verify;
    sl.last_dfly_row = last_dfly_row;
}

void Hy4Flash::Impl::patch_slot_layer_addrs(DirectPlan* P, uint32_t l, const Hy4LayerCache& cl, uint32_t g_bkt) {
    P->patch_addr(kTagAddrKvCache, cl.kv_cache);
    P->patch_addr(kTagAddrKvCFast, cl.kv_c_fast);
    if (!cfg.is_swa[l]) {
        P->patch_addr(kTagAddrIdxKCache, cl.idx_k_cache);
        P->patch_addr(kTagAddrIdxTailTk, cl.idx_tail_tk);
        P->patch_addr(kTagAddrIdxTailCs, cl.idx_tail_cs);
        if (cl.idx_v8_tk) P->patch_addr(kTagAddrIdxV8Tk, cl.idx_v8_tk);
        if (cl.dfly_sel)  P->patch_addr(kTagAddrDflySel, cl.dfly_sel);
        if (g_bkt > 0u) {
            uint32_t ci = 0u;
            for (uint32_t g_off = 0u; g_off < g_bkt; g_off += 65536u, ++ci) {
                P->patch_addr(int(kTagAddrIdxKBase) + int(ci), cl.idx_k_cache + uint64_t(g_off) * 128ull * 2ull);
            }
        }
    }
}

void Hy4Flash::Impl::run_idx_rollback_card(int card, const Hy4SlotState& sl,
                                           uint32_t stream_off, uint32_t new_rem, uint32_t g_start) {
    const uint32_t l0 = (card == 0) ? 0u : split;
    const uint32_t l1 = (card == 0) ? split : cfg.num_layers;
    DirectPlan* prb = get_or_build_idx_rollback(card);
    if (!prb) return;
    int sp_i = 0;
    for (uint32_t l = l0; l < l1; ++l) {
        if (cfg.is_swa[l]) continue;
        const auto& cl = sl.lc[l];
        prb->patch_addr(int(kTagAddrRbSrcBase)   + sp_i, cl.idx_v8_tk);
        prb->patch_addr(int(kTagAddrRbDstTkBase) + sp_i, cl.idx_tail_tk);
        prb->patch_addr(int(kTagAddrRbDstCsBase) + sp_i, cl.idx_tail_cs);
        ++sp_i;
    }
    if (sp_i == 0) return;
    prb->patch_srf(kTagSrfRbStreamOff, stream_off);
    prb->patch_srf(kTagSrfRbNewRem, new_rem);

    float* cs_buf = sio.host_ptr<float>(sio.rb_cs_buf[card]);
    int32_t rpt = 0, rph = 0, rpw = 0;
    sl.resolve_mrope_and_emb(g_start, rpt, rph, rpw);
    for (int k = 0; k < 32; ++k) {
        const double ap = hy4_mrope_pos_k(k, rpt, rph, rpw) * inv_freq_sp[k];
        cs_buf[k] = 1.0f;      cs_buf[32 + k] = float(std::cos(ap));
        cs_buf[64 + k] = 0.0f; cs_buf[96 + k] = float(std::sin(ap));
    }
    const DirectMappedXfer h2d[] = {{sio.va(card, sio.rb_cs_buf[card]), scr[card].rb_cs_buf, 128u * 4u}};
    DirectPlan* one[] = {prb};
    rt[card]->run_chain_mapped_io(one, h2d, {});
}

void Hy4Flash::Impl::flush_slot_c0_rollback(uint32_t slot_id) {
    auto& sl = slots[slot_id];
    if (!sl.pending_c0_rollback) return;
    sl.pending_c0_rollback = false;
    const uint32_t new_rem = sl.c0_rb_new_rem;
    if (new_rem == 0u) return;
    run_idx_rollback_card(0, sl, sl.c0_rb_stream_off, new_rem, sl.c0_rb_g_start);
}

void Hy4Flash::Impl::allocate_kv_and_gsc(uint32_t new_cap) {
    new_cap = std::max<uint32_t>(2048u, uint32_t(hy4_align_up(new_cap, 256)));
    if (new_cap > max_ctx) new_cap = uint32_t(hy4_align_up(max_ctx, 256));
    const uint32_t new_g_cap = std::max<uint32_t>(1024u, uint32_t(hy4_align_up((new_cap + 3u) / 4u, 1024)));

    cap = new_cap;
    g_cap = new_g_cap;
    if (slots.size() != num_slots) slots.resize(num_slots);
    for (auto& sl : slots) sl.lc.resize(cfg.num_layers);

    for (int c = 0; c < 2; ++c) {
        uint64_t cur = 0;
        auto bump = [&](uint64_t bytes) {
            cur = hy4_align_up(cur, 4096);
            uint64_t off = cur;
            cur += bytes;
            return off;
        };
        const uint32_t l0 = (c == 0) ? 0u : split;
        const uint32_t l1 = (c == 0) ? split : cfg.num_layers;
        for (uint32_t si = 0; si < num_slots; ++si) {
            auto& sl = slots[si];
            for (uint32_t l = l0; l < l1; ++l) {
                auto& cl = sl.lc[l];
                if (cfg.is_swa[l]) {
                    cl.kv_cache    = bump(2048ull * 576ull * 2ull);
                    cl.kv_c_fast   = bump(2048ull * 512ull * 2ull);
                    cl.idx_k_cache = 0;
                    cl.idx_tail_tk = 0;
                    cl.idx_tail_cs = 0;
                    cl.idx_v8_tk   = 0;
                    cl.dfly_sel    = 0;
                } else {
                    cl.kv_cache    = bump(uint64_t(cap) * 576ull * 2ull);
                    cl.kv_c_fast   = bump(2048ull * 512ull * 2ull);
                    cl.idx_k_cache = bump(uint64_t(g_cap) * 128ull * 2ull);
                    cl.idx_tail_tk = bump(4ull * 128ull * 2ull);
                    cl.idx_tail_cs = bump(2ull * 64ull * 4ull);
                    cl.idx_v8_tk   = bump(12ull * 128ull * 2ull);
                    cl.dfly_sel    = (c == 1 && l < 42u && dfly_slot_of_layer[l] >= 0) ? bump(8ull * 2048ull * 4ull) : 0;
                }
            }
            if (c == 1) {
                sl.h_fin_saved   = bump(8ull * 3072ull * 2ull);
                sl.dfly_corr_all = bump(7ull * uint64_t(cfg.vocab) * 4ull);
            }
        }
        // Per-card idx_g_sc [128, g_cap] I16 monotonic BF16 keys (supports TS=2048 tile16 -> 128 tiles!)
        const uint64_t gsc_off = bump(128ull * uint64_t(g_cap) * 2ull);
        kv_arena[c] = ScalHbmBuffer(*rt[c], hy4_align_up(cur, 4096));
        const uint64_t base = kv_arena[c].address();
        for (uint32_t si = 0; si < num_slots; ++si) {
            auto& sl = slots[si];
            for (uint32_t l = l0; l < l1; ++l) {
                auto& cl = sl.lc[l];
                cl.kv_cache += base;
                cl.kv_c_fast += base;
                if (!cfg.is_swa[l]) {
                    cl.idx_k_cache += base;
                    cl.idx_tail_tk += base;
                    cl.idx_tail_cs += base;
                    cl.idx_v8_tk += base;
                    if (cl.dfly_sel) cl.dfly_sel += base;
                }
            }
            if (c == 1) {
                sl.h_fin_saved += base;
                sl.dfly_corr_all += base;
            }
        }
        scr[c].idx_g_sc = base + gsc_off;
        // Zero tail & cache arenas so padding/unwritten regions never hold NaN!
        rt[c]->zero_hbm_sync(base, kv_arena[c].size());
    }
    sync_active_slot_to_legacy();

    // Invalidate cached plans that hardcode kv_cache/idx_k_cache/idx_g_sc dims (cap/g_cap changed)
    for (int ti = 0; ti < 3; ++ti) {
        dec_plans[ti].clear();
        dec_plans[ti].resize(cfg.num_layers);
    }
    pf_plans.clear();
    pf_shared_attn[0].clear();
    pf_shared_attn[1].clear();
    // Pre-populate all prefill bucket keys so concurrent t_prep || Card 0 || Card 1 never rehashes maps!
    for (uint32_t kt : {16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u, 4096u}) {
        pf_plans[kt].resize(cfg.num_layers);
        (void)pf_shared_attn[0][kt];
        (void)pf_shared_attn[1][kt];
    }
    mb_plans.clear();
    mb_commit_swa[0].clear(); mb_commit_swa[1].clear();
    mb_commit_sp[0].clear();  mb_commit_sp[1].clear();
    mb_attn_cache[0].clear(); mb_attn_cache[1].clear();
    for (auto& row : dfly_layer_plans)
        for (auto& p : row) p.reset();
}

void Hy4Flash::Impl::compute_engram_host_for_layer(const Hy4EngramHost& eh, int io_slot,
                                                   const std::vector<int32_t>& hist,
                                                   uint32_t start_pos, uint32_t n_tok, uint32_t pad_T,
                                                   uint32_t dst_row_off) {
    int eg_idx = 0;
    for (size_t i = 0; i < engrams.size(); ++i) {
        if (&engrams[i] == &eh) { eg_idx = int(i); break; }
    }
    uint16_t* dst = sio.host_ptr<uint16_t>(sio.eng_emb[io_slot][eg_idx]) + size_t(dst_row_off) * 1536u;
    const int32_t* lt = engram_lookup_table.data();
    const int32_t tsize = int32_t(engram_lookup_table.size());
    const int32_t pad_id = cfg.engram_pad_id;
    const int64_t pad_c = (pad_id >= 0 && pad_id < tsize) ? int64_t(lt[pad_id]) : 0;
    constexpr float kEpsF32 = 1.1920929e-7f;

    auto worker = [&](uint32_t i0, uint32_t i1) {
        float tmp[96];
        for (uint32_t i = i0; i < i1; ++i) {
            const uint32_t p = start_pos + i;
            const int32_t t0 = hist[p];
            const int32_t t1 = (p >= 1) ? hist[p - 1] : pad_id;
            const int32_t t2 = (p >= 2) ? hist[p - 2] : pad_id;
            const int64_t c0 = (t0 >= 0 && t0 < tsize) ? int64_t(lt[t0]) : pad_c;
            const int64_t c1 = (t1 >= 0 && t1 < tsize) ? int64_t(lt[t1]) : pad_c;
            const int64_t c2 = (t2 >= 0 && t2 < tsize) ? int64_t(lt[t2]) : pad_c;
            const int64_t m0 = c0 * eh.mult[0];
            const int64_t m1 = c1 * eh.mult[1];
            const int64_t m2 = c2 * eh.mult[2];
            const int64_t mix2 = m0 ^ m1;
            const int64_t mix3 = mix2 ^ m2;
            uint16_t* row_out = dst + size_t(i) * 1536u;
            for (int h = 0; h < 16; ++h) {
                const int64_t mx = (h < 8) ? mix2 : mix3;
                const uint64_t row_id = uint64_t(eh.offsets[h] + (mx % eh.sizes[h]));
                const uint8_t* qptr = eh.emb_f8 + row_id * 96ull;
                const float sc = bf16_to_f32(eh.emb_sc[row_id]);
                float sq = 0.0f;
                for (int d = 0; d < 96; ++d) {
                    const float v = bf16_round(e4m3fn_lut[qptr[d]] * sc);
                    tmp[d] = v;
                    sq += v * v;
                }
                const float inv = 1.0f / std::sqrt(sq * (1.0f / 96.0f) + kEpsF32);
                const auto& hw_h = eh.head_norms[h];
                uint16_t* hout = row_out + h * 96;
                for (int d = 0; d < 96; ++d) {
                    hout[d] = f32_to_bf16(bf16_round(tmp[d] * inv) * hw_h[d]);
                }
            }
        }
    };

    if (n_tok >= 64) {
        const uint32_t nt = std::min<uint32_t>(8u, n_tok / 16u);
        std::vector<std::thread> ths;
        ths.reserve(nt);
        for (uint32_t k = 0; k < nt; ++k) {
            const uint32_t a = (k * n_tok) / nt;
            const uint32_t b = ((k + 1) * n_tok) / nt;
            ths.emplace_back(worker, a, b);
        }
        for (auto& th : ths) th.join();
    } else {
        worker(0, n_tok);
    }
    if (pad_T > n_tok) {
        std::memset(dst + size_t(n_tok) * 1536u, 0, size_t(pad_T - n_tok) * 1536u * 2u);
    }
}

void Hy4Flash::Impl::fill_slot_host_inputs(int slot, std::span<const int32_t> tokens,
                                           uint32_t start_pos, uint32_t pad_T, uint32_t kv_slot) {
    const uint32_t use_slot = (kv_slot == 0xFFFFFFFFu) ? active_slot : kv_slot;
    const auto& hist_ref = (num_slots > 1u || !slots[use_slot].tok_history.empty())
                               ? slots[use_slot].tok_history : tok_history;
    const uint32_t n_tok = uint32_t(tokens.size());
    uint16_t* x_dst = sio.host_ptr<uint16_t>(sio.x_in[slot]);
    int32_t* pos_dst = sio.host_ptr<int32_t>(sio.pos[slot]);
    int32_t* ple_dst = sio.host_ptr<int32_t>(sio.ple_mask[slot]);
    float* chi_sp = sio.host_ptr<float>(sio.cos_hi_sp[slot]);
    float* shi_sp = sio.host_ptr<float>(sio.sin_hi_sp[slot]);
    float* clo_sp = sio.host_ptr<float>(sio.cos_lo_sp[slot]);
    float* slo_sp = sio.host_ptr<float>(sio.sin_lo_sp[slot]);
    float* chi_sw = sio.host_ptr<float>(sio.cos_hi_sw[slot]);
    float* shi_sw = sio.host_ptr<float>(sio.sin_hi_sw[slot]);
    float* clo_sw = sio.host_ptr<float>(sio.cos_lo_sw[slot]);
    float* slo_sw = sio.host_ptr<float>(sio.sin_lo_sw[slot]);

    auto fill_range = [&](uint32_t i0, uint32_t i1) {
        const auto& sl_ref = slots[use_slot];
        for (uint32_t i = i0; i < i1; ++i) {
            const uint32_t ii = (i < n_tok) ? i : (n_tok - 1u);
            const int32_t tok = tokens[ii];
            const uint32_t p = start_pos + ii;
            pos_dst[i] = int32_t(p);
            ple_dst[i] = (i < n_tok && tok != cfg.engram_pad_id && tok != cfg.image_token_id && tok != cfg.video_token_id) ? 1 : 0;

            int32_t pt = 0, ph = 0, pw = 0;
            const uint16_t* v_emb = sl_ref.resolve_mrope_and_emb(p, pt, ph, pw);
            const uint16_t* emb = v_emb ? v_emb
                                        : (embed_bf16.data() + size_t(std::clamp<int32_t>(tok, 0, int32_t(cfg.vocab) - 1)) * 3072u);
            if (pad_T >= 16u) {
                std::memcpy(x_dst + size_t(i) * 3072u, emb, 3072u * 2u);
            } else {
                uint16_t* row = x_dst + size_t(i) * 12288u;
                for (int s = 0; s < 4; ++s) std::memcpy(row + s * 3072u, emb, 3072u * 2u);
            }

            float* cp_hi = chi_sp + i * 64u; float* sp_hi = shi_sp + i * 64u;
            float* cp_lo = clo_sp + i * 64u; float* sp_lo = slo_sp + i * 64u;
            float* cw_hi = chi_sw + i * 64u; float* sw_hi = shi_sw + i * 64u;
            float* cw_lo = clo_sw + i * 64u; float* sw_lo = slo_sw + i * 64u;
            if (pt == ph && pt == pw) {
                const double pd = double(pt);
                for (int k = 0; k < 32; ++k) {
                    const double ap = pd * inv_freq_sp[k];
                    const float cp = float(std::cos(ap)), sp = float(std::sin(ap));
                    cp_hi[k] = 1.0f; sp_hi[k] = 0.0f; cp_hi[32 + k] = cp; sp_hi[32 + k] = sp;
                    cp_lo[k] = cp; sp_lo[k] = sp; cp_lo[32 + k] = 1.0f; sp_lo[32 + k] = 0.0f;

                    const double aw = pd * inv_freq_sw[k];
                    const float cw = float(std::cos(aw)), sw = float(std::sin(aw));
                    cw_hi[k] = 1.0f; sw_hi[k] = 0.0f; cw_hi[32 + k] = cw; sw_hi[32 + k] = sw;
                    cw_lo[k] = cw; sw_lo[k] = sw; cw_lo[32 + k] = 1.0f; sw_lo[32 + k] = 0.0f;
                }
            } else {
                for (int k = 0; k < 32; ++k) {
                    const double pd = hy4_mrope_pos_k(k, pt, ph, pw);
                    const double ap = pd * inv_freq_sp[k];
                    const float cp = float(std::cos(ap)), sp = float(std::sin(ap));
                    cp_hi[k] = 1.0f; sp_hi[k] = 0.0f; cp_hi[32 + k] = cp; sp_hi[32 + k] = sp;
                    cp_lo[k] = cp; sp_lo[k] = sp; cp_lo[32 + k] = 1.0f; sp_lo[32 + k] = 0.0f;

                    const double aw = pd * inv_freq_sw[k];
                    const float cw = float(std::cos(aw)), sw = float(std::sin(aw));
                    cw_hi[k] = 1.0f; sw_hi[k] = 0.0f; cw_hi[32 + k] = cw; sw_hi[32 + k] = sw;
                    cw_lo[k] = cw; sw_lo[k] = sw; cw_lo[32 + k] = 1.0f; sw_lo[32 + k] = 0.0f;
                }
            }
        }
    };

    if (pad_T >= 256u) {
        const uint32_t nt = std::min<uint32_t>(8u, pad_T / 64u);
        std::vector<std::thread> ths;
        ths.reserve(nt);
        for (uint32_t k = 0; k < nt; ++k) ths.emplace_back(fill_range, (k * pad_T) / nt, ((k + 1u) * pad_T) / nt);
        for (auto& th : ths) th.join();
    } else {
        fill_range(0u, pad_T);
    }

    if (cfg.engram_has_tables) {
        if (n_tok >= 256u && engrams.size() > 1u) {
            std::vector<std::thread> eths;
            eths.reserve(engrams.size());
            for (const auto& eh : engrams) {
                eths.emplace_back([&, idx = &eh]() {
                    compute_engram_host_for_layer(*idx, slot, hist_ref, start_pos, n_tok, pad_T, 0u);
                });
            }
            for (auto& th : eths) th.join();
        } else {
            for (const auto& eh : engrams) {
                compute_engram_host_for_layer(eh, slot, hist_ref, start_pos, n_tok, pad_T, 0u);
            }
        }
    }
}

void Hy4Flash::Impl::fill_mb_host_inputs(const Hy4PreparedMb& mb) {
    const int io = mb.io_slot;
    const uint32_t pad_T = mb.T_pad;
    uint16_t* x_dst  = sio.host_ptr<uint16_t>(sio.x_in[io]);
    int32_t* pos_dst = sio.host_ptr<int32_t>(sio.pos[io]);
    int32_t* ple_dst = sio.host_ptr<int32_t>(sio.ple_mask[io]);
    float* chi_sp = sio.host_ptr<float>(sio.cos_hi_sp[io]);
    float* shi_sp = sio.host_ptr<float>(sio.sin_hi_sp[io]);
    float* clo_sp = sio.host_ptr<float>(sio.cos_lo_sp[io]);
    float* slo_sp = sio.host_ptr<float>(sio.sin_lo_sp[io]);
    float* chi_sw = sio.host_ptr<float>(sio.cos_hi_sw[io]);
    float* shi_sw = sio.host_ptr<float>(sio.sin_hi_sw[io]);
    float* clo_sw = sio.host_ptr<float>(sio.cos_lo_sw[io]);
    float* slo_sw = sio.host_ptr<float>(sio.sin_lo_sw[io]);

    // Zero entire staging rows first so gaps/padding between aligned slices are clean zeros (ple_mask=0, pos=0)!
    std::memset(ple_dst, 0, size_t(pad_T) * 4u);
    std::memset(pos_dst, 0, size_t(pad_T) * 4u);
    if (pad_T >= 16u) std::memset(x_dst, 0, size_t(pad_T) * 3072u * 2u);
    else              std::memset(x_dst, 0, size_t(pad_T) * 12288u * 2u);
    if (cfg.engram_has_tables) {
        for (size_t e = 0; e < engrams.size(); ++e) {
            std::memset(sio.host_ptr<uint16_t>(sio.eng_emb[io][e]), 0, size_t(pad_T) * 1536u * 2u);
        }
    }
    // Fill identity cos/sin on padding rows so RoPE never sees 0/NaN
    for (uint32_t i = 0; i < pad_T; ++i) {
        for (int k = 0; k < 64; ++k) {
            chi_sp[i * 64u + k] = 1.0f; shi_sp[i * 64u + k] = 0.0f;
            clo_sp[i * 64u + k] = 1.0f; slo_sp[i * 64u + k] = 0.0f;
            chi_sw[i * 64u + k] = 1.0f; shi_sw[i * 64u + k] = 0.0f;
            clo_sw[i * 64u + k] = 1.0f; slo_sw[i * 64u + k] = 0.0f;
        }
    }

    for (const auto& sl : mb.slices) {
        const auto& sl_ref = slots[sl.slot];
        const uint32_t n_tok = uint32_t(sl.tokens.size());
        for (uint32_t j = 0; j < n_tok; ++j) {
            const uint32_t i = sl.t_off + j;
            const int32_t tok = sl.tokens[j];
            const uint32_t p = sl.start_pos + j;
            pos_dst[i] = int32_t(p);
            ple_dst[i] = (tok != cfg.engram_pad_id && tok != cfg.image_token_id && tok != cfg.video_token_id) ? 1 : 0;

            int32_t pt = 0, ph = 0, pw = 0;
            const uint16_t* v_emb = sl_ref.resolve_mrope_and_emb(p, pt, ph, pw);
            const uint16_t* emb = v_emb ? v_emb
                                        : (embed_bf16.data() + size_t(std::clamp<int32_t>(tok, 0, int32_t(cfg.vocab) - 1)) * 3072u);
            if (pad_T >= 16u) {
                std::memcpy(x_dst + size_t(i) * 3072u, emb, 3072u * 2u);
            } else {
                uint16_t* row = x_dst + size_t(i) * 12288u;
                for (int s = 0; s < 4; ++s) std::memcpy(row + s * 3072u, emb, 3072u * 2u);
            }

            float* cp_hi = chi_sp + i * 64u; float* sp_hi = shi_sp + i * 64u;
            float* cp_lo = clo_sp + i * 64u; float* sp_lo = slo_sp + i * 64u;
            float* cw_hi = chi_sw + i * 64u; float* sw_hi = shi_sw + i * 64u;
            float* cw_lo = clo_sw + i * 64u; float* sw_lo = slo_sw + i * 64u;
            if (pt == ph && pt == pw) {
                const double pd = double(pt);
                for (int k = 0; k < 32; ++k) {
                    const double ap = pd * inv_freq_sp[k];
                    const float cp = float(std::cos(ap)), sp = float(std::sin(ap));
                    cp_hi[k] = 1.0f; sp_hi[k] = 0.0f; cp_hi[32 + k] = cp; sp_hi[32 + k] = sp;
                    cp_lo[k] = cp; sp_lo[k] = sp; cp_lo[32 + k] = 1.0f; sp_lo[32 + k] = 0.0f;

                    const double aw = pd * inv_freq_sw[k];
                    const float cw = float(std::cos(aw)), sw = float(std::sin(aw));
                    cw_hi[k] = 1.0f; sw_hi[k] = 0.0f; cw_hi[32 + k] = cw; sw_hi[32 + k] = sw;
                    cw_lo[k] = cw; sw_lo[k] = sw; cw_lo[32 + k] = 1.0f; sw_lo[32 + k] = 0.0f;
                }
            } else {
                for (int k = 0; k < 32; ++k) {
                    const double pd = hy4_mrope_pos_k(k, pt, ph, pw);
                    const double ap = pd * inv_freq_sp[k];
                    const float cp = float(std::cos(ap)), sp = float(std::sin(ap));
                    cp_hi[k] = 1.0f; sp_hi[k] = 0.0f; cp_hi[32 + k] = cp; sp_hi[32 + k] = sp;
                    cp_lo[k] = cp; sp_lo[k] = sp; cp_lo[32 + k] = 1.0f; sp_lo[32 + k] = 0.0f;

                    const double aw = pd * inv_freq_sw[k];
                    const float cw = float(std::cos(aw)), sw = float(std::sin(aw));
                    cw_hi[k] = 1.0f; sw_hi[k] = 0.0f; cw_hi[32 + k] = cw; sw_hi[32 + k] = sw;
                    cw_lo[k] = cw; sw_lo[k] = sw; cw_lo[32 + k] = 1.0f; sw_lo[32 + k] = 0.0f;
                }
            }
        }
        if (cfg.engram_has_tables) {
            const auto& hist = slots[sl.slot].tok_history;
            for (const auto& eh : engrams) {
                compute_engram_host_for_layer(eh, io, hist, sl.start_pos, n_tok, n_tok, sl.t_off);
            }
        }
    }
}

void Hy4Flash::Impl::run_pf_moe_half_b(int card, uint32_t l, uint32_t T, uint32_t T_valid,
                                       std::span<DirectPlan* const> extra_tails,
                                       std::span<const DirectMappedXfer> extra_d2h) {
    const auto tp0 = std::chrono::steady_clock::now();
    const int32_t* moe_idx = sio.host_ptr<int32_t>(sio.moe_idx_out[card]);
    int32_t* eoff          = sio.host_ptr<int32_t>(sio.pf_exp_off_in[card]);
    int32_t* tok_rows      = sio.host_ptr<int32_t>(sio.pf_tok_rows_in[card]);
    const auto& w = lw[l];
    const auto& S = scr[card];

    // 1. Ultra-fast Host CPU histogram + scatter map build (compact 16-wide moe_idx!)
    uint32_t hist[512] = {};
    for (uint32_t t = 0; t < T_valid; ++t) {
        const int32_t* row = moe_idx + size_t(t) * 16u;
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint32_t e = uint32_t(row[j]);
            if (e < 512u) ++hist[e];
        }
    }

    // Single-Tile MoE Padding: round experts with cnt in (256..1024] up to next single kTileM entry when
    // overhead <= 64 rows & fits inside kMaxR -> eliminates duplicate 7.1 MB weight reads on split jobs!
    uint32_t pad_e[512] = {};
    uint32_t base_total = 0u;
    for (uint32_t e = 0; e < 512u; ++e) {
        const uint32_t cnt = hist[e];
        if (cnt > 0u) {
            pad_e[e] = (cnt + 15u) & ~15u;
            base_total += pad_e[e];
        }
    }
    const uint32_t max_r_lim = (T <= 8u) ? Hy4CardScratch::kDecMaxR : Hy4CardScratch::kMaxR;
    uint32_t slack = (base_total < max_r_lim) ? (max_r_lim - base_total) : 0u;
    if (T >= 256u && slack > 0u) {
        for (uint32_t e = 0; e < 512u; ++e) {
            const uint32_t p16 = pad_e[e];
            if (p16 > 256u && p16 <= 1024u) {
                uint32_t best_mt = 0u;
                for (int ti = int(kNumTileM) - 1; ti >= 0; --ti) {
                    if (kTileM[ti] >= p16) { best_mt = kTileM[ti]; break; }
                }
                const uint32_t extra = (best_mt > p16) ? (best_mt - p16) : 0u;
                if (extra > 0u && extra <= 64u && extra <= slack) {
                    pad_e[e] = best_mt;
                    slack -= extra;
                }
            }
        }
    }

    int32_t cur[512];
    int32_t acc = 0;
    for (uint32_t e = 0; e < 512u; ++e) {
        eoff[e] = acc;
        cur[e] = acc;
        acc += int32_t(pad_e[e]);
    }
    eoff[512] = acc;
    const uint32_t R_pad = uint32_t(acc);

    for (uint32_t t = 0; t < T_valid; ++t) {
        const int32_t* row = moe_idx + size_t(t) * 16u;
        int32_t* trow = tok_rows + size_t(t) * 16u;
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint32_t e = uint32_t(row[j]);
            trow[j] = cur[e]++;
        }
    }
    // For padded tail rows (T_valid < T): alias tok_rows to row 0 so scatter_add never reads OOB
    for (uint32_t t = T_valid; t < T; ++t) {
        std::memcpy(tok_rows + size_t(t) * 16u, tok_rows, 16u * sizeof(int32_t));
    }

    auto& dyn = *dyn_moe[card];
    dyn.reset();

    // Partition 512 experts into 4 row-balanced contiguous expert groups for MME||TPC pipelining (T >= 4)!
    uint32_t g_exp_end[4] = {128, 256, 384, 512};
    if (T >= 4u && R_pad >= 512u) {
        uint32_t gi = 0;
        for (uint32_t e = 1u; e < cfg.n_routed_experts && gi < 3u; ++e) {
            const uint32_t target_r = ((gi + 1u) * R_pad) / 4u;
            if (uint32_t(eoff[e]) >= target_r) {
                g_exp_end[gi++] = e;
            }
        }
        while (gi < 3u) g_exp_end[gi++] = cfg.n_routed_experts;
    }
    eoff[513] = 0;
    eoff[514] = eoff[g_exp_end[0]];
    eoff[515] = eoff[g_exp_end[1]];
    eoff[516] = eoff[g_exp_end[2]];
    eoff[517] = int32_t(R_pad);
    eoff[518] = 0;
    eoff[519] = int32_t(g_exp_end[0]);
    eoff[520] = int32_t(g_exp_end[1]);
    eoff[521] = int32_t(g_exp_end[2]);
    eoff[522] = int32_t(cfg.n_routed_experts);
    eoff[524] = int32_t(T_valid);
    for (uint32_t e = 0; e < 512u; ++e) eoff[528u + e] = int32_t(hist[e]);

    std::array<std::vector<DirectMmeJob>, 4> w1_g;
    std::array<std::vector<DirectMmeJob>, 4> w2_g;
    for (int g = 0; g < 4; ++g) { w1_g[g].reserve(180); w2_g[g].reserve(180); }

    const uint64_t lat_f8_b = (T <= 8u) ? S.dec_pf_lat_f8 : S.pf_lat_f8;
    const uint64_t gu_raw_b = (T <= 8u) ? S.dec_pf_gu_raw : S.pf_gu_raw;
    const uint64_t act_f8_b = (T <= 8u) ? S.dec_pf_act_f8 : S.pf_act_f8;
    const uint64_t y_raw_b  = (T <= 8u) ? S.dec_pf_y_raw  : S.pf_y_raw;

    uint32_t cur_g = 0;
    for (uint32_t e = 0; e < cfg.n_routed_experts; ++e) {
        while (cur_g < 3u && e >= g_exp_end[cur_g]) ++cur_g;
        const uint32_t pad_c = pad_e[e];
        if (pad_c == 0) continue;
        const uint32_t r_base = uint32_t(eoff[e]);
        const uint64_t w1_e = w.w1_f8 + uint64_t(e) * 1536ull * 3072ull;
        const uint64_t w2_e = w.w2_f8 + uint64_t(e) * 1536ull * 1536ull;
        uint32_t rem = pad_c, off = 0;
        while (rem > 0) {
            for (uint32_t ti = 0; ti < kNumTileM; ++ti) {
                const uint32_t mt = kTileM[ti];
                if (rem >= mt) {
                    const uint32_t r = r_base + off;
                    w1_g[cur_g].push_back({tmpl_w1[ti], lat_f8_b + uint64_t(r) * 1536ull, w1_e, gu_raw_b + uint64_t(r) * 3072ull * 2ull, 0});
                    w2_g[cur_g].push_back({tmpl_w2[ti], act_f8_b + uint64_t(r) * 1536ull, w2_e, y_raw_b + uint64_t(r) * 1536ull * 2ull, 0});
                    off += mt;
                    rem -= mt;
                    break;
                }
            }
        }
    }

    static const bool force_dec_2stage = (std::getenv("G2E_HY4_DEC_2STAGE") && std::getenv("G2E_HY4_DEC_2STAGE")[0] == '1');
    const size_t total_jobs = w1_g[0].size() + w1_g[1].size() + w1_g[2].size() + w1_g[3].size();
    const bool use_4g = !(force_dec_2stage && T <= 8u) && (T >= 4u) && (R_pad >= 512u) &&
                        (w1_g[0].size() >= 2u) && (w1_g[1].size() >= 2u) &&
                        (w1_g[2].size() >= 2u) && (w1_g[3].size() >= 2u);

    const uint32_t sb = rt[card]->sob_base();
    DirectPlan* pb = nullptr;
    if (use_4g) {
        // True 4-Group W1[0..3] || SwiGLU[0..3] || W2[0..3] pipeline (overlaps W2[0..2] behind SwiGLU[1..3]!)
        const uint32_t cr0 = dyn.set_stage(2u, w1_g[0], true, 24u, 3u, sb + 4u);
        const uint32_t cr1 = dyn.set_stage(3u, w1_g[1], true, 24u, 3u, sb + 5u);
        const uint32_t cr2 = dyn.set_stage(4u, w1_g[2], true, 24u, 3u, sb + 6u);
        const uint32_t cr3 = dyn.set_stage(5u, w1_g[3], true, 24u, 3u, sb + 7u);
        (void)dyn.set_stage(6u, w2_g[0], true, 24u, 3u, sb + 12u);
        (void)dyn.set_stage(7u, w2_g[1], true, 24u, 3u, sb + 13u);
        (void)dyn.set_stage(8u, w2_g[2], true, 24u, 3u, sb + 14u);
        const uint32_t cr_w2_3 = dyn.set_stage(9u, w2_g[3], true, 24u, 3u, sb + 15u);
        pb = get_or_build_pf_layer_b(l, T, /*use_4g=*/true);
        pb->set_dyn_wait(0, cr0);
        pb->set_dyn_wait(1, cr1);
        pb->set_dyn_wait(2, cr2);
        pb->set_dyn_wait(3, cr3);
        pb->set_dyn_wait(4, cr_w2_3);
    } else {
        std::vector<DirectMmeJob> w1_all, w2_all;
        w1_all.reserve(total_jobs);
        w2_all.reserve(total_jobs);
        for (int g = 0; g < 4; ++g) {
            w1_all.insert(w1_all.end(), w1_g[g].begin(), w1_g[g].end());
            w2_all.insert(w2_all.end(), w2_g[g].begin(), w2_g[g].end());
        }
        const uint32_t cr1 = dyn.set_stage(0u, w1_all, true, 24u, 3u, sb + 1u);
        const uint32_t cr2 = dyn.set_stage(1u, w2_all, true, 24u, 3u, sb + 3u);
        pb = get_or_build_pf_layer_b(l, T, /*use_4g=*/false);
        pb->set_dyn_wait(0, cr1);
        pb->set_dyn_wait(1, cr2);
    }
    const auto tp1 = std::chrono::steady_clock::now();
    // Fold dynamic MME ECB upload + dirty plan wait-patch flush + MoE metadata H2D into ONE single SCAL PDMA chain!
    std::vector<DirectMappedXfer> h2d_all, h2d_unused;
    DirectPlan* flush_arr[] = {pb};
    dyn.collect_h2d_xfers({}, flush_arr, h2d_all, h2d_unused);
    h2d_all.push_back({sio.va(card, sio.pf_exp_off_in[card]),  S.pf_exp_off,  1040u * 4u});
    h2d_all.push_back({sio.va(card, sio.pf_tok_rows_in[card]), S.pf_tok_rows, T * 16u * 4u});
    const auto tp2 = std::chrono::steady_clock::now();

    if (extra_tails.empty()) {
        DirectPlan* plist[] = {pb};
        rt[card]->run_chain_mapped_io(plist, h2d_all, extra_d2h);
    } else {
        std::vector<DirectPlan*> plist;
        plist.reserve(1u + extra_tails.size());
        plist.push_back(pb);
        for (DirectPlan* p : extra_tails) if (p) plist.push_back(p);
        rt[card]->run_chain_mapped_io(plist, h2d_all, extra_d2h);
    }
    const auto tp3 = std::chrono::steady_clock::now();
    static const bool prof = (std::getenv("G2E_HY4_PROFILE") && std::getenv("G2E_HY4_PROFILE")[0] == '1');
    if (prof && (l == 1u || l == 22u)) {
        std::fprintf(stderr, "[prof pf_b c=%d l=%u T=%u 4g=%d jobs=%zu R=%u] build=%.2fms up=%.2fms run=%.2fms\n",
                     card, l, T, use_4g ? 1 : 0, total_jobs, R_pad,
                     std::chrono::duration<double, std::milli>(tp1 - tp0).count(),
                     std::chrono::duration<double, std::milli>(tp2 - tp1).count(),
                     std::chrono::duration<double, std::milli>(tp3 - tp2).count());
    }
}

void Hy4Flash::Impl::run_decode_step(std::span<const int32_t> tokens, bool want_logits,
                                     int32_t* out_argmax, std::vector<float>* out_logits,
                                     bool full_head_rows, std::array<int32_t, 8>* out_argmax8,
                                     DirectPlan* post_head_plan,
                                     std::span<const DirectMappedXfer> extra_c1_h2d,
                                     std::span<const DirectMappedXfer> extra_c1_d2h) {
    const uint32_t n_tok = uint32_t(tokens.size());
    const uint32_t T = (!full_head_rows && n_tok == 1u) ? 1u : ((n_tok <= 4u) ? 4u : 8u);
    const uint32_t start_pos = pos;
    const uint32_t pos_end = start_pos + n_tok;
    const uint32_t g_base = start_pos >> 2;
    const uint32_t n_grp = ((start_pos & 3u) + n_tok) >> 2;
    const uint32_t g_valid = pos_end >> 2;
    const uint32_t win_base = (pos_end <= 512u) ? 0u : ((start_pos >= 511u) ? (start_pos - 511u) : 0u);
    const uint32_t s_valid_swa = (pos_end <= 512u) ? pos_end : (pos_end - win_base);

    // Ensure KV capacity & flush any deferred Card-0 idx_tail rollback on active_slot!
    if (pos_end > cap) {
        throw std::runtime_error("hy4: sequence length " + std::to_string(pos_end) + " exceeds KV capacity " + std::to_string(cap));
    }
    flush_slot_c0_rollback(active_slot);

    const auto td_0 = std::chrono::steady_clock::now();
    for (int32_t t : tokens) {
        tok_history.push_back(t);
        slots[active_slot].tok_history.push_back(t);
    }
    fill_slot_host_inputs(0, tokens, start_pos, T, active_slot);
    const auto td_1 = std::chrono::steady_clock::now();
    double c0_a_ms = 0.0, c0_b_ms = 0.0, c1_a_ms = 0.0, c1_b_ms = 0.0;

    // Helper to patch a decode layer plan for current position & active_slot KV addresses
    const uint32_t g_bkt_dec = (pos_end > 2048u) ? hy4_idx_g_key(g_valid) : 0u;
    auto patch_dec_layer = [&](DirectPlan* P, uint32_t l) {
        const auto& w = lw[l];
        patch_slot_layer_addrs(P, l, slots[active_slot].lc[l], g_bkt_dec);
        P->patch_srf(kTagSrfNTok, n_tok);
        if (w.is_swa) {
            P->patch_srf(kTagSrfWinBase, win_base);
            P->patch_srf(kTagSrfSValid, s_valid_swa);
        } else {
            P->patch_srf(kTagSrfPos0, start_pos);
            P->patch_srf(kTagSrfGBase, g_base);
            P->patch_srf(kTagSrfNGrp, n_grp);
            if (pos_end <= 2048u) P->patch_srf(kTagSrfSValid, pos_end);
            else                  P->patch_srf(kTagSrfGValid, g_valid);
        }
        if (w.is_moe) P->patch_srf(kTagSrfTValid, n_tok);
    };

    // Build H2D lists for Card 0 & Card 1
    auto build_card_h2d = [&](int c, bool include_x) {
        std::vector<DirectMappedXfer> v;
        const auto& S = scr[c];
        if (include_x) {
            if (c == 0) {
                v.push_back({sio.va(0, sio.x_in[0]), S.x_cur, T * 12288u * 2u});
            } else if (pp_bf16) {
                v.push_back({sio.va(1, sio.pp_bf16[0]), S.x_cur, T * 12288u * 2u});
            } else {
                v.push_back({sio.va(1, sio.pp_i8[0]), S.pp_i8, T * 12288u});
                v.push_back({sio.va(1, sio.pp_sc[0]), S.pp_sc, T * 64u * 4u});
            }
        }
        v.push_back({sio.va(c, sio.pos[0]),       S.pos,       T * 4u});
        v.push_back({sio.va(c, sio.ple_mask[0]),  S.ple_mask,  T * 4u});
        v.push_back({sio.va(c, sio.cos_hi_sp[0]), S.cos_hi_sp, T * 64u * 4u});
        v.push_back({sio.va(c, sio.sin_hi_sp[0]), S.sin_hi_sp, T * 64u * 4u});
        v.push_back({sio.va(c, sio.cos_lo_sp[0]), S.cos_lo_sp, T * 64u * 4u});
        v.push_back({sio.va(c, sio.sin_lo_sp[0]), S.sin_lo_sp, T * 64u * 4u});
        v.push_back({sio.va(c, sio.cos_hi_sw[0]), S.cos_hi_sw, T * 64u * 4u});
        v.push_back({sio.va(c, sio.sin_hi_sw[0]), S.sin_hi_sw, T * 64u * 4u});
        v.push_back({sio.va(c, sio.cos_lo_sw[0]), S.cos_lo_sw, T * 64u * 4u});
        v.push_back({sio.va(c, sio.sin_lo_sw[0]), S.sin_lo_sw, T * 64u * 4u});
        if (cfg.engram_has_tables) {
            for (size_t i = 0; i < engrams.size(); ++i) {
                if (engrams[i].card == c) {
                    v.push_back({sio.va(c, sio.eng_emb[0][i]), S.eng_emb[engrams[i].card_slot], T * 1536u * 2u});
                }
            }
        }
        return v;
    };

    if (dump_on) {
        layer_dumps.assign(cfg.num_layers, {});
        hfin_dump.clear();
    }

    // ALL T in {1, 4, 8} use identical SRAM-backed MME MoE arithmetic (0 mismatches across T=1 vs T=4 vs T=8!)
    // unless G2E_HY4_DEC_TPC_MOE=1 is explicitly set.
    const bool use_mme_moe = dec_mme_moe;

    // ---- Card 0: Layers [0 .. split - 1] ----
    {
        auto h2d0 = build_card_h2d(0, true);
        std::vector<DirectMappedXfer> d2h0;
        if (pp_bf16) {
            d2h0.push_back({sio.va(0, sio.pp_bf16[0]), scr[0].x_cur, T * 12288u * 2u});
        } else {
            d2h0.push_back({sio.va(0, sio.pp_i8[0]), scr[0].pp_i8, T * 12288u});
            d2h0.push_back({sio.va(0, sio.pp_sc[0]), scr[0].pp_sc, T * 64u * 4u});
        }
        if (!dump_on && !use_mme_moe) {
            std::vector<DirectPlan*> p0;
            p0.reserve(split);
            for (uint32_t l = 0; l < split; ++l) {
                DirectPlan* pl = get_or_build_dec_layer(l, T, pos_end, g_valid);
                patch_dec_layer(pl, l);
                p0.push_back(pl);
            }
            const auto ta = std::chrono::steady_clock::now();
            rt[0]->run_chain_mapped_io(p0, h2d0, d2h0);
            c0_a_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
        } else if (!dump_on) {
            // Chained [pb(l), pa(l+1)] decode loop on Card 0 -> cuts host-device round-trips in HALF!
            const DirectMappedXfer d2h_idx[] = {{sio.va(0, sio.moe_idx_out[0]), scr[0].moe_idx, T * 16u * 4u}};
            uint32_t l_cur = 0;
            std::vector<DirectPlan*> p_init;
            while (l_cur < split) {
                DirectPlan* pl = get_or_build_dec_layer(l_cur, T, pos_end, g_valid);
                patch_dec_layer(pl, l_cur);
                p_init.push_back(pl);
                if (lw[l_cur].is_moe) break;
                ++l_cur;
            }
            const auto ta0 = std::chrono::steady_clock::now();
            if (l_cur == split) {
                rt[0]->run_chain_mapped_io(p_init, h2d0, d2h0);
                c0_a_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
            } else {
                rt[0]->run_chain_mapped_io(p_init, h2d0, d2h_idx);
                c0_a_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
                for (uint32_t l = l_cur; l < split; ++l) {
                    const auto tb = std::chrono::steady_clock::now();
                    if (l + 1u < split) {
                        DirectPlan* pl_next = get_or_build_dec_layer(l + 1u, T, pos_end, g_valid);
                        patch_dec_layer(pl_next, l + 1u);
                        DirectPlan* tails[] = {pl_next};
                        run_pf_moe_half_b(0, l, T, n_tok, tails, d2h_idx);
                    } else {
                        run_pf_moe_half_b(0, l, T, n_tok, {}, d2h0);
                    }
                    c0_b_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count();
                }
            }
        } else {
            for (uint32_t l = 0; l < split; ++l) {
                DirectPlan* pl = get_or_build_dec_layer(l, T, pos_end, g_valid);
                patch_dec_layer(pl, l);
                DirectPlan* one[] = {pl};
                std::vector<DirectMappedXfer> dh = {
                    {sio.va(0, sio.dump_x), scr[0].x_cur + uint64_t(n_tok - 1u) * 12288ull * 2ull, 12288u * 2u}
                };
                if (l + 1u == split) dh.insert(dh.end(), d2h0.begin(), d2h0.end());
                if (use_mme_moe && lw[l].is_moe) {
                    const DirectMappedXfer d2h_idx[] = {{sio.va(0, sio.moe_idx_out[0]), scr[0].moe_idx, T * 16u * 4u}};
                    rt[0]->run_chain_mapped_io(one, (l == 0) ? h2d0 : std::span<const DirectMappedXfer>{}, d2h_idx);
                    run_pf_moe_half_b(0, l, T, n_tok, {}, dh);
                } else {
                    rt[0]->run_chain_mapped_io(one, (l == 0) ? h2d0 : std::span<const DirectMappedXfer>{}, dh);
                }
                layer_dumps[l].resize(12288);
                std::memcpy(layer_dumps[l].data(), sio.host_ptr<uint16_t>(sio.dump_x), 12288u * 2u);
            }
        }
    }

    // ---- Card 1: [pp_deq] + Layers [split .. L - 1] + head (+ optional post_head_plan folded in ONE submission!) ----
    {
        auto h2d1 = build_card_h2d(1, true);
        for (const auto& x : extra_c1_h2d) h2d1.push_back(x);
        const uint32_t head_T = full_head_rows ? T : 1u;
        const uint64_t h_fin_dst = slots[active_slot].h_fin_saved ? slots[active_slot].h_fin_saved : scr[1].h_fin;
        DirectPlan* head = get_or_build_head(head_T);
        if (head_T == 1u) {
            head->patch_addr(kTagAddrKvCache, scr[1].x_cur + uint64_t(n_tok - 1u) * 12288ull * 2ull);
        } else {
            head->patch_addr(kTagAddrKvCache, scr[1].x_cur);
        }
        head->patch_addr(kTagAddrHFinOut, h_fin_dst);
        head->patch_addr(kTagAddrLogitsOut, scr[1].logits);
        head->patch_addr(kTagAddrArgmaxIdxOut, scr[1].argmax_idx);
        head->patch_addr(kTagAddrArgmaxValOut, scr[1].argmax_val);

        std::vector<DirectMappedXfer> d2h1;
        d2h1.push_back({sio.va(1, sio.out_argmax_i), scr[1].argmax_idx, head_T * 4u});
        d2h1.push_back({sio.va(1, sio.out_argmax_v), scr[1].argmax_val, head_T * 4u});
        if (want_logits) d2h1.push_back({sio.va(1, sio.out_logits), scr[1].logits, head_T * cfg.vocab * 4u});
        if (dump_on)     d2h1.push_back({sio.va(1, sio.dump_hfin), h_fin_dst, 3072u * 2u});
        for (const auto& x : extra_c1_d2h) d2h1.push_back(x);

        if (!dump_on && !use_mme_moe) {
            std::vector<DirectPlan*> p1;
            p1.reserve((cfg.num_layers - split) + 3u);
            if (!pp_bf16) p1.push_back(get_or_build_pp_deq(T));
            for (uint32_t l = split; l < cfg.num_layers; ++l) {
                DirectPlan* pl = get_or_build_dec_layer(l, T, pos_end, g_valid);
                patch_dec_layer(pl, l);
                p1.push_back(pl);
            }
            p1.push_back(head);
            if (post_head_plan) p1.push_back(post_head_plan);
            const auto ta = std::chrono::steady_clock::now();
            rt[1]->run_chain_mapped_io(p1, h2d1, d2h1);
            c1_a_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
        } else if (!dump_on) {
            // Chained [pb(l), pa(l+1)] decode loop on Card 1 -> cuts host-device round-trips in HALF!
            const DirectMappedXfer d2h_idx[] = {{sio.va(1, sio.moe_idx_out[1]), scr[1].moe_idx, T * 16u * 4u}};
            std::vector<DirectPlan*> p_init;
            if (!pp_bf16) p_init.push_back(get_or_build_pp_deq(T));
            uint32_t l_cur = split;
            while (l_cur < cfg.num_layers) {
                DirectPlan* pl = get_or_build_dec_layer(l_cur, T, pos_end, g_valid);
                patch_dec_layer(pl, l_cur);
                p_init.push_back(pl);
                if (lw[l_cur].is_moe) break;
                ++l_cur;
            }
            const auto ta0 = std::chrono::steady_clock::now();
            if (l_cur == cfg.num_layers) {
                p_init.push_back(head);
                if (post_head_plan) p_init.push_back(post_head_plan);
                rt[1]->run_chain_mapped_io(p_init, h2d1, d2h1);
                c1_a_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
            } else {
                rt[1]->run_chain_mapped_io(p_init, h2d1, d2h_idx);
                c1_a_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
                for (uint32_t l = l_cur; l < cfg.num_layers; ++l) {
                    const auto tb = std::chrono::steady_clock::now();
                    if (l + 1u < cfg.num_layers) {
                        DirectPlan* pl_next = get_or_build_dec_layer(l + 1u, T, pos_end, g_valid);
                        patch_dec_layer(pl_next, l + 1u);
                        DirectPlan* tails[] = {pl_next};
                        run_pf_moe_half_b(1, l, T, n_tok, tails, d2h_idx);
                    } else if (post_head_plan) {
                        DirectPlan* tails[] = {head, post_head_plan};
                        run_pf_moe_half_b(1, l, T, n_tok, tails, d2h1);
                    } else {
                        DirectPlan* tails[] = {head};
                        run_pf_moe_half_b(1, l, T, n_tok, tails, d2h1);
                    }
                    c1_b_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count();
                }
            }
        } else {
            if (!pp_bf16) {
                DirectPlan* pd = get_or_build_pp_deq(T);
                DirectPlan* one[] = {pd};
                rt[1]->run_chain_mapped_io(one, h2d1, {});
            } else {
                rt[1]->run_chain_mapped_io({}, h2d1, {});
            }
            for (uint32_t l = split; l < cfg.num_layers; ++l) {
                DirectPlan* pl = get_or_build_dec_layer(l, T, pos_end, g_valid);
                patch_dec_layer(pl, l);
                DirectPlan* one[] = {pl};
                DirectMappedXfer dx[] = {
                    {sio.va(1, sio.dump_x), scr[1].x_cur + uint64_t(n_tok - 1u) * 12288ull * 2ull, 12288u * 2u}
                };
                if (use_mme_moe && lw[l].is_moe) {
                    const DirectMappedXfer d2h_idx[] = {{sio.va(1, sio.moe_idx_out[1]), scr[1].moe_idx, T * 16u * 4u}};
                    rt[1]->run_chain_mapped_io(one, {}, d2h_idx);
                    run_pf_moe_half_b(1, l, T, n_tok, {}, dx);
                } else {
                    rt[1]->run_chain_mapped_io(one, {}, dx);
                }
                layer_dumps[l].resize(12288);
                std::memcpy(layer_dumps[l].data(), sio.host_ptr<uint16_t>(sio.dump_x), 12288u * 2u);
            }
            DirectPlan* h1[] = {head};
            rt[1]->run_chain_mapped_io(h1, {}, d2h1);
            hfin_dump.resize(3072);
            std::memcpy(hfin_dump.data(), sio.host_ptr<uint16_t>(sio.dump_hfin), 3072u * 2u);
        }

        if (out_argmax) *out_argmax = sio.host_ptr<int32_t>(sio.out_argmax_i)[0];
        if (out_argmax8) {
            const int32_t* ap = sio.host_ptr<int32_t>(sio.out_argmax_i);
            for (uint32_t i = 0; i < head_T; ++i) (*out_argmax8)[i] = ap[i];
        }
        if (want_logits && out_logits) {
            const uint32_t n_rows = full_head_rows ? n_tok : 1u;
            out_logits->resize(size_t(n_rows) * cfg.vocab);
            std::memcpy(out_logits->data(), sio.host_ptr<float>(sio.out_logits), size_t(n_rows) * cfg.vocab * 4u);
        }
        // Align dfly_sel[0] with h_fin[0] when a multi-token prefill tail ran with head_T=1!
        if (!full_head_rows && n_tok > 1u && pos_end > 2048u) {
            for (uint32_t l = split; l < cfg.num_layers; ++l) {
                if (slots[active_slot].lc[l].dfly_sel != 0) {
                    rt[1]->copy_sync(slots[active_slot].lc[l].dfly_sel + uint64_t(n_tok - 1u) * 2048ull * 4ull,
                                     slots[active_slot].lc[l].dfly_sel, 2048ull * 4ull);
                }
            }
        }
    }

    if (!full_head_rows) last_dfly_row = 0u;
    pos = pos_end;
    sync_legacy_to_active_slot();
    static const bool prof_d = (std::getenv("G2E_HY4_PROFILE") && std::getenv("G2E_HY4_PROFILE")[0] == '1');
    if (prof_d && (T == 8u || pos_end % 16u == 0u)) {
        const auto td_end = std::chrono::steady_clock::now();
        std::fprintf(stderr, "[prof dec T=%u n=%u pos=%u] total=%.2fms host=%.2fms c0_a=%.2fms c0_b=%.2fms c1_a=%.2fms c1_b=%.2fms\n",
                     T, n_tok, pos_end,
                     std::chrono::duration<double, std::milli>(td_end - td_0).count(),
                     std::chrono::duration<double, std::milli>(td_1 - td_0).count(),
                     c0_a_ms, c0_b_ms, c1_a_ms, c1_b_ms);
    }
}

void Hy4Flash::Impl::run_prefill_pipeline(std::span<const int32_t> tokens, bool want_logits,
                                          int32_t* out_argmax, std::vector<float>* out_logits,
                                          const std::function<bool()>* should_yield,
                                          size_t* out_processed) {
    // Adaptive Ramp-Up + Steady-State + Ramp-Down PP-2 macro-chunk decomposition!
    //   Primes Card 1 with 1K lead chunk(s) and finishes with 1K drain chunk(s) to slash PP-2 startup/drain
    //   bubbles by 4x at 4K..64K while keeping full 4K MoE batch efficiency in steady state!
    struct Chunk { uint32_t off; uint32_t valid; uint32_t len; uint32_t start_pos; };
    std::vector<Chunk> chunks;
    uint32_t rem = uint32_t(tokens.size());
    uint32_t off = 0;
    uint32_t cur_p = pos;
    auto push_full = [&](uint32_t cs) {
        chunks.push_back({off, cs, cs, cur_p});
        off += cs; cur_p += cs; rem -= cs;
    };
    if (const char* em = std::getenv("G2E_HY4_MAX_CHUNK")) {
        const uint32_t v = uint32_t(std::atoi(em));
        const uint32_t max_cs = (v == 256u || v == 512u || v == 1024u || v == 2048u || v == 4096u) ? v : 4096u;
        while (rem >= max_cs) push_full(max_cs);
    } else if (rem >= 24576u) {
        // Closed-form globally optimal uniform PP-2 chunks: c* = sqrt(a*N/b) = sqrt(0.2705*N)
        //   32K..256K -> 4096; 8K..24K (incl. 16K!) -> 2048; 2K..8K -> 1024; 1K -> 2x512; 512 -> 2x256!
        while (rem >= 4096u) push_full(4096u);
        if (rem >= 2048u) push_full(2048u);
        while (rem >= 1024u) push_full(1024u);
    } else if (rem >= 8192u) {
        while (rem >= 2048u) push_full(2048u);
        while (rem >= 1024u) push_full(1024u);
    } else if (rem >= 2048u) {
        while (rem >= 1024u) push_full(1024u);
    } else if (rem >= 1024u) {
        while (rem >= 512u) push_full(512u);
    } else if (rem >= 512u) {
        while (rem >= 256u) push_full(256u);
    }
    if (rem >= 16u || (rem > 0u && !chunks.empty())) {
        // Round final remainder up to ONE clean power-of-2 bucket >= rem (kills 512+256+128+64+32+16+8 tail overhead!)
        static constexpr uint32_t kAsc[] = {16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
        uint32_t pad = 1024u;
        for (uint32_t cs : kAsc) {
            if (cs >= rem) { pad = cs; break; }
        }
        chunks.push_back({off, rem, pad, cur_p});
        off += rem;
        cur_p += rem;
        rem = 0u;
    }
    const bool has_tail = (rem > 0u);
    const uint32_t total_end = pos + uint32_t(tokens.size());
    if (total_end > cap) {
        throw std::runtime_error("hy4: prefill length " + std::to_string(total_end) + " exceeds KV capacity " + std::to_string(cap));
    }
    flush_slot_c0_rollback(active_slot);

    // Append all prefill-chunk tokens to tok_history BEFORE launching so Engram threads read safely!
    for (uint32_t i = 0; i < off; ++i) {
        tok_history.push_back(tokens[i]);
        slots[active_slot].tok_history.push_back(tokens[i]);
    }

    auto run_card_chunk = [&](int c, int slot, const Chunk& ch, bool is_last_overall) {
        const uint32_t T = ch.len;
        const uint32_t T_valid = ch.valid;
        const uint32_t T_strip = std::min<uint32_t>(T, Hy4CardScratch::kMaxStrip);
        const uint32_t n_strips_act = (T_valid + T_strip - 1u) / T_strip;
        const uint32_t start_pos = ch.start_pos;
        const uint32_t pos_end = start_pos + T_valid;
        const uint32_t l0 = (c == 0) ? 0u : split;
        const uint32_t l1 = (c == 0) ? split : cfg.num_layers;
        const auto& S = scr[c];

        // Upload macro-chunk entry inputs: split into pre_h2d (needed by layer l0) + bg_h2d (overlapped behind l0 compute!)
        std::vector<DirectMappedXfer> pre_h2d, bg_h2d;
        if (c == 0) {
            pre_h2d.push_back({sio.va(0, sio.x_in[slot]), S.moe_out, T * 3072u * 2u});
        } else if (pp_bf16) {
            pre_h2d.push_back({sio.va(1, sio.pp_bf16[slot]), S.x_cur, T * 12288u * 2u});
        } else {
            pre_h2d.push_back({sio.va(1, sio.pp_i8[slot]), S.pp_i8, T * 12288u});
            pre_h2d.push_back({sio.va(1, sio.pp_sc[slot]), S.pp_sc, T * 64u * 4u});
        }
        pre_h2d.push_back({sio.va(c, sio.pos[slot]),      S.pos,      T * 4u});
        pre_h2d.push_back({sio.va(c, sio.ple_mask[slot]), S.ple_mask, T * 4u});
        const bool l0_swa = (l0 < l1) && lw[l0].is_swa;
        auto& dst_sp = l0_swa ? bg_h2d : pre_h2d;
        auto& dst_sw = l0_swa ? pre_h2d : bg_h2d;
        dst_sp.push_back({sio.va(c, sio.cos_hi_sp[slot]), S.cos_hi_sp, T * 64u * 4u});
        dst_sp.push_back({sio.va(c, sio.sin_hi_sp[slot]), S.sin_hi_sp, T * 64u * 4u});
        dst_sp.push_back({sio.va(c, sio.cos_lo_sp[slot]), S.cos_lo_sp, T * 64u * 4u});
        dst_sp.push_back({sio.va(c, sio.sin_lo_sp[slot]), S.sin_lo_sp, T * 64u * 4u});
        dst_sw.push_back({sio.va(c, sio.cos_hi_sw[slot]), S.cos_hi_sw, T * 64u * 4u});
        dst_sw.push_back({sio.va(c, sio.sin_hi_sw[slot]), S.sin_hi_sw, T * 64u * 4u});
        dst_sw.push_back({sio.va(c, sio.cos_lo_sw[slot]), S.cos_lo_sw, T * 64u * 4u});
        dst_sw.push_back({sio.va(c, sio.sin_lo_sw[slot]), S.sin_lo_sw, T * 64u * 4u});
        if (cfg.engram_has_tables) {
            for (size_t i = 0; i < engrams.size(); ++i) {
                if (engrams[i].card == c) {
                    auto& dst_e = (engrams[i].layer_idx > l0) ? bg_h2d : pre_h2d;
                    dst_e.push_back({sio.va(c, sio.eng_emb[slot][i]), S.eng_emb[engrams[i].card_slot], T * 1536u * 2u});
                }
            }
        }

        // Helper: build & patch ALL n_strips_act strips for layer l into a single plan list (zero inter-strip waits!)
        auto build_layer_pa = [&](uint32_t l, std::vector<DirectPlan*>& out_all) {
            const auto& w = lw[l];
            for (uint32_t si = 0; si < n_strips_act; ++si) {
                const uint32_t s_valid  = std::min<uint32_t>(T_strip, T_valid - si * T_strip);
                const uint32_t s_start  = start_pos + si * T_strip;
                const uint32_t s_end    = s_start + s_valid;
                const uint32_t s_gbase  = s_start >> 2;
                const uint32_t s_ngrp   = ((s_start & 3u) + s_valid) >> 2;
                const uint32_t s_gvalid = s_end >> 2;

                std::vector<DirectPlan*> pa;
                get_or_build_pf_layer_a(l, T_strip, s_end, s_gvalid, pa, si);

                patch_slot_layer_addrs(pa[0], l, slots[active_slot].lc[l], 0u);
                pa[0]->patch_srf(kTagSrfNTok, s_valid);
                if (!w.is_swa) {
                    pa[0]->patch_srf(kTagSrfPos0, s_start);
                    pa[0]->patch_srf(kTagSrfGBase, s_gbase);
                    pa[0]->patch_srf(kTagSrfNGrp, s_ngrp);
                }
                for (size_t pi = 1; pi + 1 < pa.size(); ++pi) {
                    if (w.is_swa) {
                        if (s_end <= 512u) {
                            pa[pi]->patch_srf(kTagSrfSValid, s_end);
                        } else {
                            const uint32_t QT = (T_strip >= 128u) ? 128u : ((T_strip >= 64u) ? 64u : T_strip);
                            const uint32_t n_sub = T_strip / QT;
                            for (uint32_t sk = 0; sk < n_sub; ++sk) {
                                const uint32_t p_sub = s_start + sk * QT;
                                uint32_t wb = 0u, sv = 0u;
                                if (p_sub < s_end) {
                                    wb = (p_sub >= 511u) ? (p_sub - 511u) : 0u;
                                    sv = std::min(s_end, p_sub + QT) - wb;
                                } else {
                                    wb = (s_start >= 511u) ? (s_start - 511u) : 0u;
                                    sv = std::min<uint32_t>(s_end - wb, 640u);
                                }
                                pa[pi]->patch_srf(int(100u + sk), wb);
                                pa[pi]->patch_srf(int(200u + sk), sv);
                            }
                        }
                    } else if (s_end <= 2048u) {
                        pa[pi]->patch_srf(kTagSrfSValid, s_end);
                    } else {
                        pa[pi]->patch_srf(kTagSrfGValid, s_gvalid);
                    }
                }
                out_all.insert(out_all.end(), pa.begin(), pa.end());
            }
        };

        static const bool prof_sub = (std::getenv("G2E_HY4_PROFILE_SUB") && std::getenv("G2E_HY4_PROFILE_SUB")[0] == '1');
        const DirectMappedXfer d2h_idx_full[] = {
            {sio.va(c, sio.moe_idx_out[c]), S.moe_idx, T * 16u * 4u},
        };

        if (!dump_on && !prof_sub && l0 < l1) {
            // Fast zero-barrier path:
            //   1. Fold [entry_plan, pa_all(l0)] + overlapped bg_h2d(eng_emb + inactive cos/sin) in ONE submit!
            //   2. Chain [pb(l), pa_all(l+1)] -> collapses 110 synchronous host waits/chunk down to 22!
            std::vector<DirectPlan*> p_l0;
            if (c == 0)         p_l0.push_back(get_or_build_embed_bcast(T));
            else if (!pp_bf16)  p_l0.push_back(get_or_build_pp_deq(T));
            build_layer_pa(l0, p_l0);
            const auto d2h_l0 = lw[l0].is_moe ? std::span<const DirectMappedXfer>(d2h_idx_full)
                                              : std::span<const DirectMappedXfer>{};
            const uint32_t sig0 = rt[c]->submit_chain_overlapped_io(p_l0, pre_h2d, bg_h2d, {}, d2h_l0);
            rt[c]->wait_chain(sig0);

            uint32_t l_cur = l0;
            if (!lw[l_cur].is_moe) {
                ++l_cur;
                if (l_cur < l1) {
                    std::vector<DirectPlan*> pa1;
                    build_layer_pa(l_cur, pa1);
                    rt[c]->run_chain_mapped_io(pa1, {}, lw[l_cur].is_moe ? std::span<const DirectMappedXfer>(d2h_idx_full)
                                                                         : std::span<const DirectMappedXfer>{});
                }
            }

            for (uint32_t l = l_cur; l < l1; ++l) {
                try {
                const bool need_dfly_cp = (c == 1 && is_last_overall && !has_tail && pos_end > 2048u && lc[l].dfly_sel != 0);
                if (!lw[l].is_moe) {
                    if (l + 1u < l1) {
                        std::vector<DirectPlan*> pan;
                        build_layer_pa(l + 1u, pan);
                        rt[c]->run_chain_mapped_io(pan, {}, lw[l + 1u].is_moe ? std::span<const DirectMappedXfer>(d2h_idx_full)
                                                                              : std::span<const DirectMappedXfer>{});
                    }
                    continue;
                }
                if (l + 1u < l1 && !need_dfly_cp) {
                    std::vector<DirectPlan*> pa_next;
                    build_layer_pa(l + 1u, pa_next);
                    run_pf_moe_half_b(c, l, T, T_valid, pa_next,
                                      lw[l + 1u].is_moe ? std::span<const DirectMappedXfer>(d2h_idx_full)
                                                        : std::span<const DirectMappedXfer>{});
                } else if (l + 1u < l1) {
                    run_pf_moe_half_b(c, l, T, T_valid);
                    const uint32_t last_in_strip = (T_valid - 1u) % T_strip;
                    const uint32_t sel_row = (sparse_tile16 && T_strip >= 16u) ? (last_in_strip >> 4) : last_in_strip;
                    rt[1]->copy_sync(S.idx_sel + uint64_t(sel_row) * 2048ull * 4ull, lc[l].dfly_sel, 2048ull * 4ull);
                    std::vector<DirectPlan*> pa_next;
                    build_layer_pa(l + 1u, pa_next);
                    rt[c]->run_chain_mapped_io(pa_next, {}, lw[l + 1u].is_moe ? std::span<const DirectMappedXfer>(d2h_idx_full)
                                                                              : std::span<const DirectMappedXfer>{});
                } else {
                    if (c == 0) {
                        if (pp_bf16) {
                            DirectMappedXfer d2h[] = {{sio.va(0, sio.pp_bf16[slot]), S.x_cur, T * 12288u * 2u}};
                            run_pf_moe_half_b(0, l, T, T_valid, {}, d2h);
                        } else {
                            DirectMappedXfer d2h[] = {
                                {sio.va(0, sio.pp_i8[slot]), S.pp_i8, T * 12288u},
                                {sio.va(0, sio.pp_sc[slot]), S.pp_sc, T * 64u * 4u},
                            };
                            run_pf_moe_half_b(0, l, T, T_valid, {}, d2h);
                        }
                    } else if (is_last_overall && !has_tail) {
                        const uint64_t h_fin_dst = slots[active_slot].h_fin_saved ? slots[active_slot].h_fin_saved : S.h_fin;
                        DirectPlan* head = get_or_build_head(1u);
                        head->patch_addr(kTagAddrKvCache, S.x_cur + uint64_t(T_valid - 1u) * 12288ull * 2ull);
                        head->patch_addr(kTagAddrHFinOut, h_fin_dst);
                        head->patch_addr(kTagAddrLogitsOut, S.logits);
                        head->patch_addr(kTagAddrArgmaxIdxOut, S.argmax_idx);
                        head->patch_addr(kTagAddrArgmaxValOut, S.argmax_val);
                        std::vector<DirectMappedXfer> d2h1;
                        d2h1.push_back({sio.va(1, sio.out_argmax_i), S.argmax_idx, 4u});
                        d2h1.push_back({sio.va(1, sio.out_argmax_v), S.argmax_val, 4u});
                        if (want_logits) d2h1.push_back({sio.va(1, sio.out_logits), S.logits, cfg.vocab * 4u});
                        DirectPlan* ht[] = {head};
                        run_pf_moe_half_b(1, l, T, T_valid, ht, d2h1);
                        if (out_argmax) *out_argmax = sio.host_ptr<int32_t>(sio.out_argmax_i)[0];
                        if (want_logits && out_logits) {
                            out_logits->resize(cfg.vocab);
                            std::memcpy(out_logits->data(), sio.host_ptr<float>(sio.out_logits), cfg.vocab * 4u);
                        }
                    } else {
                        run_pf_moe_half_b(1, l, T, T_valid);
                    }
                    if (need_dfly_cp) {
                        const uint32_t last_in_strip = (T_valid - 1u) % T_strip;
                        const uint32_t sel_row = (sparse_tile16 && T_strip >= 16u) ? (last_in_strip >> 4) : last_in_strip;
                        rt[1]->copy_sync(S.idx_sel + uint64_t(sel_row) * 2048ull * 4ull, lc[l].dfly_sel, 2048ull * 4ull);
                    }
                }
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "[Hy4Flash ERROR] card=%d layer=%u(%s) T=%u start_pos=%u pos_end=%u: %s\n",
                                 c, l, lw[l].is_swa ? "SWA" : "SPA", T, start_pos, pos_end, ex.what());
                    std::fflush(stderr);
                    throw;
                }
            }
            if ((l1 > l0) && lw[l1 - 1u].is_moe) return;
        } else {
        // Debug / sub-op profiling path (uploads all entry H2D upfront and executes layer-by-layer)
        std::vector<DirectMappedXfer> h2d = pre_h2d;
        h2d.insert(h2d.end(), bg_h2d.begin(), bg_h2d.end());
        if (c == 0) {
            DirectPlan* pe = get_or_build_embed_bcast(T);
            DirectPlan* one[] = {pe};
            rt[0]->run_chain_mapped_io(one, h2d, {});
        } else if (!pp_bf16) {
            DirectPlan* pd = get_or_build_pp_deq(T);
            DirectPlan* one[] = {pd};
            rt[1]->run_chain_mapped_io(one, h2d, {});
        } else {
            rt[c]->run_chain_mapped_io({}, h2d, {});
        }

        for (uint32_t l = l0; l < l1; ++l) {
            try {
            const auto& w = lw[l];
            for (uint32_t si = 0; si < n_strips_act; ++si) {
                const uint32_t s_valid  = std::min<uint32_t>(T_strip, T_valid - si * T_strip);
                const uint32_t s_start  = start_pos + si * T_strip;
                const uint32_t s_end    = s_start + s_valid;
                const uint32_t s_gbase  = s_start >> 2;
                const uint32_t s_ngrp   = ((s_start & 3u) + s_valid) >> 2;
                const uint32_t s_gvalid = s_end >> 2;

                std::vector<DirectPlan*> pa;
                get_or_build_pf_layer_a(l, T_strip, s_end, s_gvalid, pa, si);

                patch_slot_layer_addrs(pa[0], l, slots[active_slot].lc[l], 0u);
                pa[0]->patch_srf(kTagSrfNTok, s_valid);
                if (!w.is_swa) {
                    pa[0]->patch_srf(kTagSrfPos0, s_start);
                    pa[0]->patch_srf(kTagSrfGBase, s_gbase);
                    pa[0]->patch_srf(kTagSrfNGrp, s_ngrp);
                }
                for (size_t pi = 1; pi + 1 < pa.size(); ++pi) {
                    if (w.is_swa) {
                        if (s_end <= 512u) {
                            pa[pi]->patch_srf(kTagSrfSValid, s_end);
                        } else {
                            const uint32_t QT = (T_strip >= 128u) ? 128u : ((T_strip >= 64u) ? 64u : T_strip);
                            const uint32_t n_sub = T_strip / QT;
                            for (uint32_t sk = 0; sk < n_sub; ++sk) {
                                const uint32_t p_sub = s_start + sk * QT;
                                uint32_t wb = 0u, sv = 0u;
                                if (p_sub < s_end) {
                                    wb = (p_sub >= 511u) ? (p_sub - 511u) : 0u;
                                    sv = std::min(s_end, p_sub + QT) - wb;
                                } else {
                                    wb = (s_start >= 511u) ? (s_start - 511u) : 0u;
                                    sv = std::min<uint32_t>(s_end - wb, 640u);
                                }
                                pa[pi]->patch_srf(int(100u + sk), wb);
                                pa[pi]->patch_srf(int(200u + sk), sv);
                            }
                        }
                    } else if (s_end <= 2048u) {
                        pa[pi]->patch_srf(kTagSrfSValid, s_end);
                    } else {
                        pa[pi]->patch_srf(kTagSrfGValid, s_gvalid);
                    }
                }

                if (!w.is_moe) {
                    rt[c]->run_chain_mapped_io(pa);
                } else {
                    static const bool prof_a = (std::getenv("G2E_HY4_PROFILE") && std::getenv("G2E_HY4_PROFILE")[0] == '1');
                    const uint64_t idx_off = uint64_t(si) * T_strip * 16ull * 4ull;
                    const DirectMappedXfer d2h_idx[] = {
                        {sio.va(c, sio.moe_idx_out[c]) + idx_off, S.moe_idx + idx_off, T_strip * 16u * 4u},
                    };
                    const bool do_sub = prof_sub && (l == 1u || l == 22u || l == 25u) && (si == 0u) &&
                        (s_end <= 1024u ||
                         (s_end >= 4096u && s_end < 4096u + T_strip + 16u) ||
                         (s_end >= 16384u && s_end < 16384u + T_strip + 16u) ||
                         (s_end >= 65536u && s_end < 65536u + T_strip + 16u) ||
                         (s_end >= 131072u && s_end < 131072u + T_strip + 16u));
                    if (do_sub && pa.size() >= 3u) {
                        const auto s0 = std::chrono::steady_clock::now();
                        DirectPlan* p_pre[] = {pa[0]};
                        rt[c]->run_chain_mapped_io(p_pre);
                        const auto s1 = std::chrono::steady_clock::now();
                        size_t n_idx = (!w.is_swa && s_end > 2048u) ? pf_shared_attn[c][T_strip][si & 3u].sp_sparse_idx.size() : 0u;
                        double ms_idx = 0.0;
                        if (n_idx > 0u) {
                            std::span<DirectPlan* const> sp_idx(pa.data() + 1u, n_idx);
                            rt[c]->run_chain_mapped_io(sp_idx);
                            const auto si1 = std::chrono::steady_clock::now();
                            ms_idx = std::chrono::duration<double, std::milli>(si1 - s1).count();
                        }
                        const auto s2 = std::chrono::steady_clock::now();
                        std::span<DirectPlan* const> sp_att(pa.data() + 1u + n_idx, pa.size() - 2u - n_idx);
                        rt[c]->run_chain_mapped_io(sp_att);
                        const auto s3 = std::chrono::steady_clock::now();
                        DirectPlan* p_post[] = {pa.back()};
                        rt[c]->run_chain_mapped_io(p_post, {}, d2h_idx);
                        const auto s4 = std::chrono::steady_clock::now();
                        std::fprintf(stderr,
                                     "[prof sub c=%d l=%u(%s) T=%u pos=%u] a_pre=%.2fms a_idx=%.2fms a_p2=%.2fms a_post=%.2fms total_a=%.2fms\n",
                                     c, l, w.is_swa ? "SWA" : "SPA", T_strip, s_end,
                                     std::chrono::duration<double, std::milli>(s1 - s0).count(),
                                     ms_idx,
                                     std::chrono::duration<double, std::milli>(s3 - s2).count(),
                                     std::chrono::duration<double, std::milli>(s4 - s3).count(),
                                     std::chrono::duration<double, std::milli>(s4 - s0).count());
                    } else {
                        const auto ta0 = std::chrono::steady_clock::now();
                        rt[c]->run_chain_mapped_io(pa, {}, d2h_idx);
                        const auto ta1 = std::chrono::steady_clock::now();
                        if (prof_a && (l == 1u || l == 22u || l == 25u) && si == 0u) {
                            std::fprintf(stderr, "[prof pf_a c=%d l=%u(%s) T=%u pos_end=%u] %.2fms\n",
                                         c, l, w.is_swa ? "SWA" : "SPA", T_strip, s_end,
                                         std::chrono::duration<double, std::milli>(ta1 - ta0).count());
                        }
                    }
                }
            }

            bool folded_exit = false;
            if (w.is_moe) {
                if (c == 0 && l + 1u == l1 && !dump_on) {
                    if (pp_bf16) {
                        DirectMappedXfer d2h[] = {{sio.va(0, sio.pp_bf16[slot]), S.x_cur, T * 12288u * 2u}};
                        run_pf_moe_half_b(0, l, T, T_valid, {}, d2h);
                    } else {
                        DirectMappedXfer d2h[] = {
                            {sio.va(0, sio.pp_i8[slot]), S.pp_i8, T * 12288u},
                            {sio.va(0, sio.pp_sc[slot]), S.pp_sc, T * 64u * 4u},
                        };
                        run_pf_moe_half_b(0, l, T, T_valid, {}, d2h);
                    }
                    folded_exit = true;
                } else if (c == 1 && l + 1u == l1 && is_last_overall && !has_tail && !dump_on) {
                    const uint64_t h_fin_dst = slots[active_slot].h_fin_saved ? slots[active_slot].h_fin_saved : S.h_fin;
                    DirectPlan* head = get_or_build_head(1u);
                    head->patch_addr(kTagAddrKvCache, S.x_cur + uint64_t(T_valid - 1u) * 12288ull * 2ull);
                    head->patch_addr(kTagAddrHFinOut, h_fin_dst);
                    head->patch_addr(kTagAddrLogitsOut, S.logits);
                    head->patch_addr(kTagAddrArgmaxIdxOut, S.argmax_idx);
                    head->patch_addr(kTagAddrArgmaxValOut, S.argmax_val);
                    std::vector<DirectMappedXfer> d2h1;
                    d2h1.push_back({sio.va(1, sio.out_argmax_i), S.argmax_idx, 4u});
                    d2h1.push_back({sio.va(1, sio.out_argmax_v), S.argmax_val, 4u});
                    if (want_logits) d2h1.push_back({sio.va(1, sio.out_logits), S.logits, cfg.vocab * 4u});
                    DirectPlan* ht[] = {head};
                    run_pf_moe_half_b(1, l, T, T_valid, ht, d2h1);
                    if (out_argmax) *out_argmax = sio.host_ptr<int32_t>(sio.out_argmax_i)[0];
                    if (want_logits && out_logits) {
                        out_logits->resize(cfg.vocab);
                        std::memcpy(out_logits->data(), sio.host_ptr<float>(sio.out_logits), cfg.vocab * 4u);
                    }
                    folded_exit = true;
                } else {
                    run_pf_moe_half_b(c, l, T, T_valid);
                }
            }

            if (c == 1 && is_last_overall && !has_tail && pos_end > 2048u && lc[l].dfly_sel != 0) {
                const uint32_t last_in_strip = (T_valid - 1u) % T_strip;
                const uint32_t sel_row = (sparse_tile16 && T_strip >= 16u) ? (last_in_strip >> 4) : last_in_strip;
                rt[1]->copy_sync(S.idx_sel + uint64_t(sel_row) * 2048ull * 4ull, lc[l].dfly_sel, 2048ull * 4ull);
            }

            if (dump_on && is_last_overall && !has_tail) {
                DirectMappedXfer dx[] = {
                    {sio.va(c, sio.dump_x), S.x_cur + uint64_t(T_valid - 1u) * 12288ull * 2ull, 12288u * 2u}
                };
                rt[c]->run_chain_mapped_io({}, {}, dx);
                layer_dumps[l].resize(12288);
                std::memcpy(layer_dumps[l].data(), sio.host_ptr<uint16_t>(sio.dump_x), 12288u * 2u);
            }
            if (folded_exit) continue;
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "[Hy4Flash ERROR] card=%d layer=%u(%s) T=%u start_pos=%u pos_end=%u: %s\n",
                             c, l, lw[l].is_swa ? "SWA" : "SPA", T, start_pos, pos_end, ex.what());
                std::fflush(stderr);
                throw;
            }
        }
        }

        // Card 0 boundary D2H -> Card 1; OR Card 1 final head if last overall chunk (fallback when last layer wasn't folded)!
        const bool last_was_folded = (l1 > l0) && lw[l1 - 1u].is_moe && !dump_on;
        if (c == 0 && !last_was_folded) {
            if (pp_bf16) {
                DirectMappedXfer d2h[] = {{sio.va(0, sio.pp_bf16[slot]), S.x_cur, T * 12288u * 2u}};
                rt[0]->run_chain_mapped_io({}, {}, d2h);
            } else {
                DirectMappedXfer d2h[] = {
                    {sio.va(0, sio.pp_i8[slot]), S.pp_i8, T * 12288u},
                    {sio.va(0, sio.pp_sc[slot]), S.pp_sc, T * 64u * 4u},
                };
                rt[0]->run_chain_mapped_io({}, {}, d2h);
            }
        } else if (c == 1 && is_last_overall && !has_tail && !last_was_folded) {
            const uint64_t h_fin_dst = slots[active_slot].h_fin_saved ? slots[active_slot].h_fin_saved : S.h_fin;
            DirectPlan* head = get_or_build_head(1u);
            head->patch_addr(kTagAddrKvCache, S.x_cur + uint64_t(T_valid - 1u) * 12288ull * 2ull);
            head->patch_addr(kTagAddrHFinOut, h_fin_dst);
            head->patch_addr(kTagAddrLogitsOut, S.logits);
            head->patch_addr(kTagAddrArgmaxIdxOut, S.argmax_idx);
            head->patch_addr(kTagAddrArgmaxValOut, S.argmax_val);
            std::vector<DirectMappedXfer> d2h1;
            d2h1.push_back({sio.va(1, sio.out_argmax_i), S.argmax_idx, 4u});
            d2h1.push_back({sio.va(1, sio.out_argmax_v), S.argmax_val, 4u});
            if (want_logits) d2h1.push_back({sio.va(1, sio.out_logits), S.logits, cfg.vocab * 4u});
            if (dump_on)     d2h1.push_back({sio.va(1, sio.dump_hfin), h_fin_dst, 3072u * 2u});
            DirectPlan* h1[] = {head};
            rt[1]->run_chain_mapped_io(h1, {}, d2h1);
            if (dump_on) {
                hfin_dump.resize(3072);
                std::memcpy(hfin_dump.data(), sio.host_ptr<uint16_t>(sio.dump_hfin), 3072u * 2u);
            }
            if (out_argmax) *out_argmax = sio.host_ptr<int32_t>(sio.out_argmax_i)[0];
            if (want_logits && out_logits) {
                out_logits->resize(cfg.vocab);
                std::memcpy(out_logits->data(), sio.host_ptr<float>(sio.out_logits), cfg.vocab * 4u);
            }
        }
    };

    if (dump_on && !has_tail) {
        layer_dumps.assign(cfg.num_layers, {});
        hfin_dump.clear();
    }

    // Keep SCAL binary_pool strictly bounded: retain hot T >= 64, evict rare buckets only when > 12.
    if (pf_plans.size() > 12u) {
        for (auto it = pf_plans.begin(); it != pf_plans.end(); ) {
            const uint32_t kt = it->first;
            bool needed = (kt >= 256u || kt == 64u || kt == 128u);
            for (const auto& ch : chunks)
                if (ch.len == kt || std::min<uint32_t>(ch.len, 1024u) == kt) { needed = true; break; }
            if (!needed) {
                pf_shared_attn[0].erase(kt);
                pf_shared_attn[1].erase(kt);
                it = pf_plans.erase(it);
            } else {
                ++it;
            }
        }
    }
    // Pre-resize pf_plans buckets on main thread so parallel Card 0 & Card 1 threads never race on map insertion!
    for (const auto& ch : chunks) {
        auto& vec = pf_plans[ch.len];
        if (vec.empty()) vec.resize(cfg.num_layers);
        const uint32_t ts = std::min<uint32_t>(ch.len, 1024u);
        auto& svec = pf_plans[ts];
        if (svec.empty()) svec.resize(cfg.num_layers);
    }

    // Execute chunks: 3-stage zero-stall pipeline (t_fill || Card 0 || Card 1) across 3 staging slots!
    size_t done_chunks = chunks.size();
    if (chunks.size() >= 2u && !dump_on) {
        std::mutex mu;
        std::condition_variable cv;
        // Slot state machine: 0=FREE_FOR_FILL, 1=READY_FOR_C0, 2=READY_FOR_C1
        int slot_state[3] = {0, 0, 0};
        size_t stop_ci = chunks.size();
        std::exception_ptr err_fill, err_c0, err_c1;
        auto has_err = [&]() { return bool(err_fill) || bool(err_c0) || bool(err_c1); };

        std::thread t_fill([&]() {
            try {
                for (size_t ci = 0; ci < chunks.size(); ++ci) {
                    if (ci >= 1u && should_yield && (*should_yield)()) {
                        std::lock_guard<std::mutex> lk(mu);
                        stop_ci = ci;
                        cv.notify_all();
                        return;
                    }
                    const int slot = int(ci % 3u);
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&]() { return slot_state[slot] == 0 || has_err(); });
                        if (has_err()) return;
                    }
                    const auto& ch = chunks[ci];
                    const auto t_f0 = std::chrono::steady_clock::now();
                    fill_slot_host_inputs(slot, tokens.subspan(ch.off, ch.valid), ch.start_pos, ch.len);
                    const auto t_f1 = std::chrono::steady_clock::now();
                    static const bool prof_c = (std::getenv("G2E_HY4_PROFILE") && std::getenv("G2E_HY4_PROFILE")[0] == '1');
                    if (prof_c) {
                        std::fprintf(stderr, "[prof fill ci=%zu T=%u(%u) pos=%u] fill=%.2fms\n",
                                     ci, ch.len, ch.valid, ch.start_pos + ch.valid,
                                     std::chrono::duration<double, std::milli>(t_f1 - t_f0).count());
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        slot_state[slot] = 1;
                    }
                    cv.notify_all();
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu);
                err_fill = std::current_exception();
                cv.notify_all();
            }
        });

        std::thread t_c0([&]() {
            try {
                for (size_t ci = 0; ; ++ci) {
                    const int slot = int(ci % 3u);
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&]() { return slot_state[slot] == 1 || ci >= stop_ci || has_err(); });
                        if (has_err() || ci >= stop_ci) return;
                    }
                    const auto& ch = chunks[ci];
                    const auto t_r0 = std::chrono::steady_clock::now();
                    run_card_chunk(0, slot, ch, (ci + 1u == chunks.size()));
                    const auto t_r1 = std::chrono::steady_clock::now();
                    static const bool prof_c = (std::getenv("G2E_HY4_PROFILE") && std::getenv("G2E_HY4_PROFILE")[0] == '1');
                    if (prof_c) {
                        std::fprintf(stderr, "[prof chunk c=0 ci=%zu T=%u(%u) pos=%u] run=%.2fms\n",
                                     ci, ch.len, ch.valid, ch.start_pos + ch.valid,
                                     std::chrono::duration<double, std::milli>(t_r1 - t_r0).count());
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        slot_state[slot] = 2;
                    }
                    cv.notify_all();
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu);
                err_c0 = std::current_exception();
                cv.notify_all();
            }
        });

        std::thread t_c1([&]() {
            try {
                for (size_t ci = 0; ; ++ci) {
                    const int slot = int(ci % 3u);
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&]() { return slot_state[slot] == 2 || ci >= stop_ci || has_err(); });
                        if (has_err() || ci >= stop_ci) return;
                    }
                    const auto& ch = chunks[ci];
                    const auto t_r0 = std::chrono::steady_clock::now();
                    run_card_chunk(1, slot, ch, (ci + 1u == chunks.size()));
                    const auto t_r1 = std::chrono::steady_clock::now();
                    static const bool prof_c = (std::getenv("G2E_HY4_PROFILE") && std::getenv("G2E_HY4_PROFILE")[0] == '1');
                    if (prof_c) {
                        std::fprintf(stderr, "[prof chunk c=1 ci=%zu T=%u(%u) pos=%u] run=%.2fms\n",
                                     ci, ch.len, ch.valid, ch.start_pos + ch.valid,
                                     std::chrono::duration<double, std::milli>(t_r1 - t_r0).count());
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        slot_state[slot] = 0;
                    }
                    cv.notify_all();
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(mu);
                err_c1 = std::current_exception();
                cv.notify_all();
            }
        });

        t_fill.join();
        t_c0.join();
        t_c1.join();
        if (err_fill) std::rethrow_exception(err_fill);
        if (err_c0) std::rethrow_exception(err_c0);
        if (err_c1) std::rethrow_exception(err_c1);
        done_chunks = stop_ci;
    } else {
        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            const auto& ch = chunks[ci];
            const bool is_last = (ci + 1u == chunks.size());
            fill_slot_host_inputs(0, tokens.subspan(ch.off, ch.valid), ch.start_pos, ch.len);
            run_card_chunk(0, 0, ch, is_last);
            run_card_chunk(1, 0, ch, is_last);
        }
    }

    if (done_chunks < chunks.size()) {
        const auto& last_done = chunks[done_chunks - 1u];
        const uint32_t new_pos = last_done.start_pos + last_done.valid;
        pos = new_pos;
        last_dfly_row = 0u;
        tok_history.resize(new_pos);
        slots[active_slot].tok_history.resize(new_pos);
        sync_legacy_to_active_slot();
        if (out_processed) *out_processed = size_t(last_done.off + last_done.valid);
        return;
    }

    pos = cur_p;
    last_dfly_row = 0u;
    sync_legacy_to_active_slot();

    // Optional final tail (1..15 tokens -> 1 or 2 decode calls!)
    while (rem > 0u) {
        const uint32_t take = std::min<uint32_t>(rem, 8u);
        const bool is_final = (rem == take);
        run_decode_step(tokens.subspan(off, take), is_final && want_logits,
                        is_final ? out_argmax : nullptr, is_final ? out_logits : nullptr);
        off += take;
        rem -= take;
    }
    if (out_processed) *out_processed = tokens.size();
}

// ========================= Unified Multi-Slot & Mixed P+D MicroBatch Engine =========================

void Hy4Flash::Impl::run_solo_dec_card(int card, const Hy4PreparedMb& mb, DirectPlan* post_head_plan,
                                       std::span<const DirectMappedXfer> extra_c1_h2d,
                                       std::span<const DirectMappedXfer> extra_c1_d2h) {
    const auto& sl = mb.slices[0];
    const uint32_t sid = sl.slot;
    const uint32_t n_tok = uint32_t(sl.tokens.size());
    const uint32_t T = mb.T_pad;  // 1, 4, or 8
    const uint32_t start_pos = sl.start_pos;
    const uint32_t pos_end = start_pos + n_tok;
    const uint32_t g_base = start_pos >> 2;
    const uint32_t n_grp = ((start_pos & 3u) + n_tok) >> 2;
    const uint32_t g_valid = pos_end >> 2;
    const uint32_t win_base = (pos_end <= 512u) ? 0u : ((start_pos >= 511u) ? (start_pos - 511u) : 0u);
    const uint32_t s_valid_swa = (pos_end <= 512u) ? pos_end : (pos_end - win_base);
    const uint32_t g_bkt = (pos_end > 2048u) ? hy4_idx_g_key(g_valid) : 0u;
    const int io = mb.io_slot;
    const auto& S = scr[card];
    const auto& slot_lc = slots[sid].lc;

    auto patch_dec = [&](DirectPlan* P, uint32_t l) {
        const auto& w = lw[l];
        patch_slot_layer_addrs(P, l, slot_lc[l], g_bkt);
        P->patch_srf(kTagSrfNTok, n_tok);
        if (w.is_swa) {
            P->patch_srf(kTagSrfWinBase, win_base);
            P->patch_srf(kTagSrfSValid, s_valid_swa);
        } else {
            P->patch_srf(kTagSrfPos0, start_pos);
            P->patch_srf(kTagSrfGBase, g_base);
            P->patch_srf(kTagSrfNGrp, n_grp);
            if (pos_end <= 2048u) P->patch_srf(kTagSrfSValid, pos_end);
            else                  P->patch_srf(kTagSrfGValid, g_valid);
        }
        if (w.is_moe) P->patch_srf(kTagSrfTValid, n_tok);
    };

    std::vector<DirectMappedXfer> h2d;
    if (card == 0) {
        h2d.push_back({sio.va(0, sio.x_in[io]), S.x_cur, T * 12288u * 2u});
    } else if (pp_bf16) {
        h2d.push_back({sio.va(1, sio.pp_bf16[io]), S.x_cur, T * 12288u * 2u});
    } else {
        h2d.push_back({sio.va(1, sio.pp_i8[io]), S.pp_i8, T * 12288u});
        h2d.push_back({sio.va(1, sio.pp_sc[io]), S.pp_sc, T * 64u * 4u});
    }
    h2d.push_back({sio.va(card, sio.pos[io]),       S.pos,       T * 4u});
    h2d.push_back({sio.va(card, sio.ple_mask[io]),  S.ple_mask,  T * 4u});
    h2d.push_back({sio.va(card, sio.cos_hi_sp[io]), S.cos_hi_sp, T * 64u * 4u});
    h2d.push_back({sio.va(card, sio.sin_hi_sp[io]), S.sin_hi_sp, T * 64u * 4u});
    h2d.push_back({sio.va(card, sio.cos_lo_sp[io]), S.cos_lo_sp, T * 64u * 4u});
    h2d.push_back({sio.va(card, sio.sin_lo_sp[io]), S.sin_lo_sp, T * 64u * 4u});
    h2d.push_back({sio.va(card, sio.cos_hi_sw[io]), S.cos_hi_sw, T * 64u * 4u});
    h2d.push_back({sio.va(card, sio.sin_hi_sw[io]), S.sin_hi_sw, T * 64u * 4u});
    h2d.push_back({sio.va(card, sio.cos_lo_sw[io]), S.cos_lo_sw, T * 64u * 4u});
    h2d.push_back({sio.va(card, sio.sin_lo_sw[io]), S.sin_lo_sw, T * 64u * 4u});
    if (cfg.engram_has_tables) {
        for (size_t i = 0; i < engrams.size(); ++i) {
            if (engrams[i].card == card) {
                h2d.push_back({sio.va(card, sio.eng_emb[io][i]), S.eng_emb[engrams[i].card_slot], T * 1536u * 2u});
            }
        }
    }
    if (card == 1) {
        for (const auto& x : extra_c1_h2d) h2d.push_back(x);
    }

    const uint32_t l0 = (card == 0) ? 0u : split;
    const uint32_t l1 = (card == 0) ? split : cfg.num_layers;
    std::vector<DirectMappedXfer> d2h_end;
    DirectPlan* tail_head = nullptr;
    if (card == 0) {
        if (pp_bf16) {
            d2h_end.push_back({sio.va(0, sio.pp_bf16[io]), S.x_cur, T * 12288u * 2u});
        } else {
            d2h_end.push_back({sio.va(0, sio.pp_i8[io]), S.pp_i8, T * 12288u});
            d2h_end.push_back({sio.va(0, sio.pp_sc[io]), S.pp_sc, T * 64u * 4u});
        }
    } else {
        const uint64_t h_fin_dst = slots[sid].h_fin_saved ? slots[sid].h_fin_saved : S.h_fin;
        tail_head = get_or_build_head(T);
        tail_head->patch_addr(kTagAddrKvCache, S.x_cur);
        tail_head->patch_addr(kTagAddrHFinOut, h_fin_dst);
        tail_head->patch_addr(kTagAddrLogitsOut, S.logits);
        tail_head->patch_addr(kTagAddrArgmaxIdxOut, S.argmax_idx);
        tail_head->patch_addr(kTagAddrArgmaxValOut, S.argmax_val);
        d2h_end.push_back({sio.va(1, sio.out_argmax_i), S.argmax_idx, T * 4u});
        d2h_end.push_back({sio.va(1, sio.out_argmax_v), S.argmax_val, T * 4u});
        if (mb.head_mode == Hy4MbHeadMode::FullLogits) {
            d2h_end.push_back({sio.va(1, sio.out_logits), S.logits, T * cfg.vocab * 4u});
        }
        for (const auto& x : extra_c1_d2h) d2h_end.push_back(x);
    }

    if (!dec_mme_moe) {
        std::vector<DirectPlan*> chain;
        if (card == 1 && !pp_bf16) chain.push_back(get_or_build_pp_deq(T));
        for (uint32_t l = l0; l < l1; ++l) {
            DirectPlan* pl = get_or_build_dec_layer(l, T, pos_end, g_valid);
            patch_dec(pl, l);
            chain.push_back(pl);
        }
        if (tail_head) chain.push_back(tail_head);
        if (post_head_plan) chain.push_back(post_head_plan);
        rt[card]->run_chain_mapped_io(chain, h2d, d2h_end);
        return;
    }

    const DirectMappedXfer d2h_idx[] = {{sio.va(card, sio.moe_idx_out[card]), S.moe_idx, T * 16u * 4u}};
    std::vector<DirectPlan*> p_init;
    if (card == 1 && !pp_bf16) p_init.push_back(get_or_build_pp_deq(T));
    uint32_t l_cur = l0;
    while (l_cur < l1) {
        DirectPlan* pl = get_or_build_dec_layer(l_cur, T, pos_end, g_valid);
        patch_dec(pl, l_cur);
        p_init.push_back(pl);
        if (lw[l_cur].is_moe) break;
        ++l_cur;
    }
    if (l_cur == l1) {
        if (tail_head) p_init.push_back(tail_head);
        if (post_head_plan) p_init.push_back(post_head_plan);
        rt[card]->run_chain_mapped_io(p_init, h2d, d2h_end);
    } else {
        rt[card]->run_chain_mapped_io(p_init, h2d, d2h_idx);
        for (uint32_t l = l_cur; l < l1; ++l) {
            if (l + 1u < l1) {
                DirectPlan* pl_next = get_or_build_dec_layer(l + 1u, T, pos_end, g_valid);
                patch_dec(pl_next, l + 1u);
                DirectPlan* tails[] = {pl_next};
                run_pf_moe_half_b(card, l, T, n_tok, tails, d2h_idx);
            } else if (tail_head && post_head_plan) {
                DirectPlan* tails[] = {tail_head, post_head_plan};
                run_pf_moe_half_b(card, l, T, n_tok, tails, d2h_end);
            } else if (tail_head) {
                DirectPlan* tails[] = {tail_head};
                run_pf_moe_half_b(card, l, T, n_tok, tails, d2h_end);
            } else {
                run_pf_moe_half_b(card, l, T, n_tok, {}, d2h_end);
            }
        }
    }
}

void Hy4Flash::Impl::run_solo_pf_card(int card, const Hy4PreparedMb& mb, bool want_logits,
                                      int32_t* out_argmax, std::vector<float>* out_logits) {
    const auto& sl = mb.slices[0];
    const uint32_t sid = sl.slot;
    const uint32_t T = mb.T_pad;
    const uint32_t T_valid = uint32_t(sl.tokens.size());
    const uint32_t T_strip = std::min<uint32_t>(T, Hy4CardScratch::kMaxStrip);
    const uint32_t n_strips_act = (T_valid + T_strip - 1u) / T_strip;
    const uint32_t start_pos = sl.start_pos;
    const uint32_t pos_end = start_pos + T_valid;
    const uint32_t l0 = (card == 0) ? 0u : split;
    const uint32_t l1 = (card == 0) ? split : cfg.num_layers;
    const int io = mb.io_slot;
    const auto& S = scr[card];
    const auto& slot_lc = slots[sid].lc;

    std::vector<DirectMappedXfer> pre_h2d, bg_h2d;
    if (card == 0) {
        pre_h2d.push_back({sio.va(0, sio.x_in[io]), S.moe_out, T * 3072u * 2u});
    } else if (pp_bf16) {
        pre_h2d.push_back({sio.va(1, sio.pp_bf16[io]), S.x_cur, T * 12288u * 2u});
    } else {
        pre_h2d.push_back({sio.va(1, sio.pp_i8[io]), S.pp_i8, T * 12288u});
        pre_h2d.push_back({sio.va(1, sio.pp_sc[io]), S.pp_sc, T * 64u * 4u});
    }
    pre_h2d.push_back({sio.va(card, sio.pos[io]),      S.pos,      T * 4u});
    pre_h2d.push_back({sio.va(card, sio.ple_mask[io]), S.ple_mask, T * 4u});
    const bool l0_swa = (l0 < l1) && lw[l0].is_swa;
    auto& dst_sp = l0_swa ? bg_h2d : pre_h2d;
    auto& dst_sw = l0_swa ? pre_h2d : bg_h2d;
    dst_sp.push_back({sio.va(card, sio.cos_hi_sp[io]), S.cos_hi_sp, T * 64u * 4u});
    dst_sp.push_back({sio.va(card, sio.sin_hi_sp[io]), S.sin_hi_sp, T * 64u * 4u});
    dst_sp.push_back({sio.va(card, sio.cos_lo_sp[io]), S.cos_lo_sp, T * 64u * 4u});
    dst_sp.push_back({sio.va(card, sio.sin_lo_sp[io]), S.sin_lo_sp, T * 64u * 4u});
    dst_sw.push_back({sio.va(card, sio.cos_hi_sw[io]), S.cos_hi_sw, T * 64u * 4u});
    dst_sw.push_back({sio.va(card, sio.sin_hi_sw[io]), S.sin_hi_sw, T * 64u * 4u});
    dst_sw.push_back({sio.va(card, sio.cos_lo_sw[io]), S.cos_lo_sw, T * 64u * 4u});
    dst_sw.push_back({sio.va(card, sio.sin_lo_sw[io]), S.sin_lo_sw, T * 64u * 4u});
    if (cfg.engram_has_tables) {
        for (size_t i = 0; i < engrams.size(); ++i) {
            if (engrams[i].card == card) {
                auto& dst_e = (engrams[i].layer_idx > l0) ? bg_h2d : pre_h2d;
                dst_e.push_back({sio.va(card, sio.eng_emb[io][i]), S.eng_emb[engrams[i].card_slot], T * 1536u * 2u});
            }
        }
    }

    const uint32_t idx_cc = (sparse_tile16 && T_strip >= 64u) ? 8192u : 16384u;
    auto build_layer_pa = [&](uint32_t l, std::vector<DirectPlan*>& out_all) {
        const auto& w = lw[l];
        for (uint32_t si = 0; si < n_strips_act; ++si) {
            const uint32_t s_valid  = std::min<uint32_t>(T_strip, T_valid - si * T_strip);
            const uint32_t s_start  = start_pos + si * T_strip;
            const uint32_t s_end    = s_start + s_valid;
            const uint32_t s_gbase  = s_start >> 2;
            const uint32_t s_ngrp   = ((s_start & 3u) + s_valid) >> 2;
            const uint32_t s_gvalid = s_end >> 2;

            std::vector<DirectPlan*> pa;
            get_or_build_pf_layer_a(l, T_strip, s_end, s_gvalid, pa, si);

            patch_slot_layer_addrs(pa[0], l, slot_lc[l], 0u);
            pa[0]->patch_srf(kTagSrfNTok, s_valid);
            if (!w.is_swa) {
                pa[0]->patch_srf(kTagSrfPos0, s_start);
                pa[0]->patch_srf(kTagSrfGBase, s_gbase);
                pa[0]->patch_srf(kTagSrfNGrp, s_ngrp);
            }
            const uint32_t G_bkt_s = (!w.is_swa && s_end > 2048u) ? hy4_idx_g_key(s_gvalid) : 0u;
            for (size_t pi = 1; pi + 1 < pa.size(); ++pi) {
                pa[pi]->patch_addr(kTagAddrKvCache, slot_lc[l].kv_cache);
                pa[pi]->patch_addr(kTagAddrKvCFast, slot_lc[l].kv_c_fast);
                pa[pi]->patch_addr(kTagAddrSinks, w.sinks);
                if (G_bkt_s > 0u) {
                    uint32_t ci = 0u;
                    for (uint32_t go = 0u; go < G_bkt_s; go += idx_cc, ++ci) {
                        pa[pi]->patch_addr(int(kTagAddrIdxKBase) + int(ci),
                                           slot_lc[l].idx_k_cache + uint64_t(go) * 128ull * 2ull);
                    }
                }
                if (w.is_swa) {
                    if (s_end <= 512u) {
                        pa[pi]->patch_srf(kTagSrfSValid, s_end);
                    } else {
                        const uint32_t QT = (T_strip >= 128u) ? 128u : ((T_strip >= 64u) ? 64u : T_strip);
                        const uint32_t n_sub = T_strip / QT;
                        for (uint32_t sk = 0; sk < n_sub; ++sk) {
                            const uint32_t p_sub = s_start + sk * QT;
                            uint32_t wb = 0u, sv = 0u;
                            if (p_sub < s_end) {
                                wb = (p_sub >= 511u) ? (p_sub - 511u) : 0u;
                                sv = std::min(s_end, p_sub + QT) - wb;
                            } else {
                                wb = (s_start >= 511u) ? (s_start - 511u) : 0u;
                                sv = std::min<uint32_t>(s_end - wb, 640u);
                            }
                            pa[pi]->patch_srf(int(100u + sk), wb);
                            pa[pi]->patch_srf(int(200u + sk), sv);
                        }
                    }
                } else if (s_end <= 2048u) {
                    pa[pi]->patch_srf(kTagSrfSValid, s_end);
                } else {
                    pa[pi]->patch_srf(kTagSrfGValid, s_gvalid);
                }
            }
            out_all.insert(out_all.end(), pa.begin(), pa.end());
        }
    };

    if (l0 >= l1) return;
    const DirectMappedXfer d2h_idx_full[] = {
        {sio.va(card, sio.moe_idx_out[card]), S.moe_idx, T * 16u * 4u},
    };
    std::vector<DirectPlan*> p_l0;
    if (card == 0)     p_l0.push_back(get_or_build_embed_bcast(T));
    else if (!pp_bf16) p_l0.push_back(get_or_build_pp_deq(T));
    build_layer_pa(l0, p_l0);
    const auto d2h_l0 = lw[l0].is_moe ? std::span<const DirectMappedXfer>(d2h_idx_full)
                                      : std::span<const DirectMappedXfer>{};
    const uint32_t sig0 = rt[card]->submit_chain_overlapped_io(p_l0, pre_h2d, bg_h2d, {}, d2h_l0);
    rt[card]->wait_chain(sig0);

    uint32_t l_cur = l0;
    if (!lw[l_cur].is_moe) {
        ++l_cur;
        if (l_cur < l1) {
            std::vector<DirectPlan*> pa1;
            build_layer_pa(l_cur, pa1);
            rt[card]->run_chain_mapped_io(pa1, {}, lw[l_cur].is_moe ? std::span<const DirectMappedXfer>(d2h_idx_full)
                                                                    : std::span<const DirectMappedXfer>{});
        }
    }

    for (uint32_t l = l_cur; l < l1; ++l) {
        const bool need_dfly_cp = (card == 1 && sl.want_last_logit && pos_end > 2048u && slot_lc[l].dfly_sel != 0);
        if (!lw[l].is_moe) {
            if (l + 1u < l1) {
                std::vector<DirectPlan*> pan;
                build_layer_pa(l + 1u, pan);
                rt[card]->run_chain_mapped_io(pan, {}, lw[l + 1u].is_moe ? std::span<const DirectMappedXfer>(d2h_idx_full)
                                                                         : std::span<const DirectMappedXfer>{});
            }
            continue;
        }
        if (l + 1u < l1 && !need_dfly_cp) {
            std::vector<DirectPlan*> pa_next;
            build_layer_pa(l + 1u, pa_next);
            run_pf_moe_half_b(card, l, T, T_valid, pa_next,
                              lw[l + 1u].is_moe ? std::span<const DirectMappedXfer>(d2h_idx_full)
                                                : std::span<const DirectMappedXfer>{});
        } else if (l + 1u < l1) {
            run_pf_moe_half_b(card, l, T, T_valid);
            const uint32_t last_in_strip = (T_valid - 1u) % T_strip;
            const uint32_t sel_row = (sparse_tile16 && T_strip >= 16u) ? (last_in_strip >> 4) : last_in_strip;
            rt[1]->copy_sync(S.idx_sel + uint64_t(sel_row) * 2048ull * 4ull, slot_lc[l].dfly_sel, 2048ull * 4ull);
            std::vector<DirectPlan*> pa_next;
            build_layer_pa(l + 1u, pa_next);
            rt[card]->run_chain_mapped_io(pa_next, {}, lw[l + 1u].is_moe ? std::span<const DirectMappedXfer>(d2h_idx_full)
                                                                         : std::span<const DirectMappedXfer>{});
        } else {
            if (card == 0) {
                if (pp_bf16) {
                    DirectMappedXfer d2h[] = {{sio.va(0, sio.pp_bf16[io]), S.x_cur, T * 12288u * 2u}};
                    run_pf_moe_half_b(0, l, T, T_valid, {}, d2h);
                } else {
                    DirectMappedXfer d2h[] = {
                        {sio.va(0, sio.pp_i8[io]), S.pp_i8, T * 12288u},
                        {sio.va(0, sio.pp_sc[io]), S.pp_sc, T * 64u * 4u},
                    };
                    run_pf_moe_half_b(0, l, T, T_valid, {}, d2h);
                }
            } else if (sl.want_last_logit) {
                const uint64_t h_fin_dst = slots[sid].h_fin_saved ? slots[sid].h_fin_saved : S.h_fin;
                DirectPlan* head = get_or_build_head(1u);
                head->patch_addr(kTagAddrKvCache, S.x_cur + uint64_t(T_valid - 1u) * 12288ull * 2ull);
                head->patch_addr(kTagAddrHFinOut, h_fin_dst);
                head->patch_addr(kTagAddrLogitsOut, S.logits);
                head->patch_addr(kTagAddrArgmaxIdxOut, S.argmax_idx);
                head->patch_addr(kTagAddrArgmaxValOut, S.argmax_val);
                std::vector<DirectMappedXfer> d2h1;
                d2h1.push_back({sio.va(1, sio.out_argmax_i), S.argmax_idx, 4u});
                d2h1.push_back({sio.va(1, sio.out_argmax_v), S.argmax_val, 4u});
                if (want_logits) d2h1.push_back({sio.va(1, sio.out_logits), S.logits, cfg.vocab * 4u});
                DirectPlan* ht[] = {head};
                run_pf_moe_half_b(1, l, T, T_valid, ht, d2h1);
                if (out_argmax) *out_argmax = sio.host_ptr<int32_t>(sio.out_argmax_i)[0];
                if (want_logits && out_logits) {
                    out_logits->resize(cfg.vocab);
                    std::memcpy(out_logits->data(), sio.host_ptr<float>(sio.out_logits), cfg.vocab * 4u);
                }
            } else {
                run_pf_moe_half_b(1, l, T, T_valid);
            }
            if (need_dfly_cp) {
                const uint32_t last_in_strip = (T_valid - 1u) % T_strip;
                const uint32_t sel_row = (sparse_tile16 && T_strip >= 16u) ? (last_in_strip >> 4) : last_in_strip;
                rt[1]->copy_sync(S.idx_sel + uint64_t(sel_row) * 2048ull * 4ull, slot_lc[l].dfly_sel, 2048ull * 4ull);
            }
        }
    }
}

void Hy4Flash::Impl::run_packed_mb_card(int card, const Hy4PreparedMb& mb) {
    const uint32_t T_pad = mb.T_pad;
    const uint32_t T_valid = mb.T_valid;
    const int io = mb.io_slot;
    const uint32_t l0 = (card == 0) ? 0u : split;
    const uint32_t l1 = (card == 0) ? split : cfg.num_layers;
    const auto& S = scr[card];

    // 1. Upload packed microbatch entry inputs into card HBM
    std::vector<DirectMappedXfer> h2d;
    if (card == 0) {
        if (T_pad >= 16u) h2d.push_back({sio.va(0, sio.x_in[io]), S.moe_out, T_pad * 3072u * 2u});
        else              h2d.push_back({sio.va(0, sio.x_in[io]), S.x_cur,   T_pad * 12288u * 2u});
    } else if (pp_bf16) {
        h2d.push_back({sio.va(1, sio.pp_bf16[io]), S.x_cur, T_pad * 12288u * 2u});
    } else {
        h2d.push_back({sio.va(1, sio.pp_i8[io]), S.pp_i8, T_pad * 12288u});
        h2d.push_back({sio.va(1, sio.pp_sc[io]), S.pp_sc, T_pad * 64u * 4u});
    }
    h2d.push_back({sio.va(card, sio.pos[io]),       S.pos,       T_pad * 4u});
    h2d.push_back({sio.va(card, sio.ple_mask[io]),  S.ple_mask,  T_pad * 4u});
    h2d.push_back({sio.va(card, sio.cos_hi_sp[io]), S.cos_hi_sp, T_pad * 64u * 4u});
    h2d.push_back({sio.va(card, sio.sin_hi_sp[io]), S.sin_hi_sp, T_pad * 64u * 4u});
    h2d.push_back({sio.va(card, sio.cos_lo_sp[io]), S.cos_lo_sp, T_pad * 64u * 4u});
    h2d.push_back({sio.va(card, sio.sin_lo_sp[io]), S.sin_lo_sp, T_pad * 64u * 4u});
    h2d.push_back({sio.va(card, sio.cos_hi_sw[io]), S.cos_hi_sw, T_pad * 64u * 4u});
    h2d.push_back({sio.va(card, sio.sin_hi_sw[io]), S.sin_hi_sw, T_pad * 64u * 4u});
    h2d.push_back({sio.va(card, sio.cos_lo_sw[io]), S.cos_lo_sw, T_pad * 64u * 4u});
    h2d.push_back({sio.va(card, sio.sin_lo_sw[io]), S.sin_lo_sw, T_pad * 64u * 4u});
    if (cfg.engram_has_tables) {
        for (size_t i = 0; i < engrams.size(); ++i) {
            if (engrams[i].card == card) {
                h2d.push_back({sio.va(card, sio.eng_emb[io][i]), S.eng_emb[engrams[i].card_slot], T_pad * 1536u * 2u});
            }
        }
    }

    if (card == 0 && T_pad >= 16u) {
        DirectPlan* pe = get_or_build_embed_bcast(T_pad);
        DirectPlan* one[] = {pe};
        rt[0]->run_chain_mapped_io(one, h2d, {});
    } else if (card == 1 && !pp_bf16) {
        DirectPlan* pd = get_or_build_pp_deq(T_pad);
        DirectPlan* one[] = {pd};
        rt[1]->run_chain_mapped_io(one, h2d, {});
    } else {
        rt[card]->run_chain_mapped_io({}, h2d, {});
    }

    auto commit_bkt_for = [](uint32_t n) -> uint32_t {
        for (uint32_t b : {1u, 4u, 8u, 16u, 32u, 64u, 128u, 256u, 512u, 1024u})
            if (n <= b) return b;
        return 1024u;
    };

    // 2. Execute each layer: mb_pre -> per-slice (mb_commit + mb_attn_tiles) -> mb_post + ONE unified MoE pass!
    //    Auto-flushes the hardware plan chain ONLY when a cached DirectPlan* is about to be re-patched!
    const DirectMappedXfer d2h_idx[] = {{sio.va(card, sio.moe_idx_out[card]), S.moe_idx, T_pad * 16u * 4u}};
    std::vector<DirectPlan*> chain;
    chain.reserve(16);
    auto flush_chain = [&](std::span<const DirectMappedXfer> d2h = {}) {
        if (!chain.empty() || !d2h.empty()) {
            rt[card]->run_chain_mapped_io(chain, {}, d2h);
            chain.clear();
        }
    };
    auto ensure_patch_safe = [&](DirectPlan* p) {
        if (std::find(chain.begin(), chain.end(), p) != chain.end()) flush_chain();
    };

    for (uint32_t l = l0; l < l1; ++l) {
        const auto& w = lw[l];
        chain.clear();
        chain.push_back(get_or_build_mb_pre(l, T_pad));

        // Per-sequence KV commit + Attention (4-way slice pool -> ZERO mid-layer SCAL chain flushes!)
        uint32_t sl_inst = 0u;
        for (const auto& sl : mb.slices) {
            const uint32_t inst = (sl_inst++) & 3u;
            const uint32_t sid = sl.slot;
            const auto& cl = slots[sid].lc[l];
            const uint32_t n_s = uint32_t(sl.tokens.size());
            const uint32_t t_off = sl.t_off;
            const uint32_t s_pos0 = sl.start_pos;
            const uint32_t s_end = s_pos0 + n_s;
            const uint32_t g_base = s_pos0 >> 2;
            const uint32_t n_grp = ((s_pos0 & 3u) + n_s) >> 2;
            const uint32_t c_bkt = commit_bkt_for(n_s);

            DirectPlan* p_cm = get_or_build_mb_commit(card, w.is_swa, c_bkt, inst);
            ensure_patch_safe(p_cm);
            const uint64_t cos_lo_b = (w.is_swa ? S.cos_lo_sw : S.cos_lo_sp) + uint64_t(t_off) * 64ull * 4ull;
            const uint64_t sin_lo_b = (w.is_swa ? S.sin_lo_sw : S.sin_lo_sp) + uint64_t(t_off) * 64ull * 4ull;
            p_cm->patch_addr(kTagAddrSliceKvRaw, S.kv_raw + uint64_t(t_off) * 576ull * 2ull);
            p_cm->patch_addr(kTagAddrW_KvANorm,  w.kv_a_norm);
            p_cm->patch_addr(kTagAddrSliceCosLo, cos_lo_b);
            p_cm->patch_addr(kTagAddrSliceSinLo, sin_lo_b);
            p_cm->patch_addr(kTagAddrSlicePos,   S.pos + uint64_t(t_off) * 4ull);
            p_cm->patch_addr(kTagAddrKvCache,    cl.kv_cache);
            p_cm->patch_addr(kTagAddrKvCFast,    cl.kv_c_fast);
            p_cm->patch_srf(kTagSrfNTok, n_s);
            if (!w.is_swa) {
                const bool use_v8_tk = (sl.is_verify && n_s <= 8u && cl.idx_v8_tk != 0);
                p_cm->patch_addr(kTagAddrSliceIdxTkRaw, S.idx_tk_raw + uint64_t(t_off) * 128ull * 2ull);
                p_cm->patch_addr(kTagAddrW_IdxKNorm,    w.idx_k_norm);
                p_cm->patch_addr(kTagAddrSliceCosHi,    S.cos_hi_sp + uint64_t(t_off) * 64ull * 4ull);
                p_cm->patch_addr(kTagAddrSliceSinHi,    S.sin_hi_sp + uint64_t(t_off) * 64ull * 4ull);
                p_cm->patch_addr(kTagAddrIdxTailTk,     cl.idx_tail_tk);
                p_cm->patch_addr(kTagAddrIdxTailCs,     cl.idx_tail_cs);
                p_cm->patch_addr(kTagAddrSliceTkStream, use_v8_tk ? cl.idx_v8_tk : S.idx_tk_stream);
                p_cm->patch_addr(kTagAddrW_IdxVal,      w.idx_val);
                p_cm->patch_addr(kTagAddrW_IdxGate,     w.idx_gate);
                p_cm->patch_addr(kTagAddrW_IdxPosBias,  w.idx_pos_bias);
                p_cm->patch_addr(kTagAddrW_IdxKeyNorm,  w.idx_key_norm);
                p_cm->patch_addr(kTagAddrIdxKCache,     cl.idx_k_cache);
                p_cm->patch_srf(kTagSrfPos0,  s_pos0);
                p_cm->patch_srf(kTagSrfGBase, g_base);
                p_cm->patch_srf(kTagSrfNGrp,  n_grp);
            }
            chain.push_back(p_cm);

            // Decompose slice [0 .. n_s - 1] into attention sub-tiles QT in {64, 32, 16, 8, 4, 1}
            uint32_t sub_off = 0u;
            while (sub_off < n_s) {
                const uint32_t rem_s = n_s - sub_off;
                uint32_t QT = 1u;
                uint32_t take = 1u;
                if (sl.is_verify && sub_off == 0u && n_s <= 8u) {
                    QT = (n_s == 1u) ? 1u : ((n_s <= 4u) ? 4u : 8u);
                    take = n_s;
                } else {
                    static constexpr uint32_t kQTs[] = {64u, 32u, 16u, 8u, 4u, 1u};
                    bool picked = false;
                    for (uint32_t q : kQTs) {
                        if (rem_s >= q) { QT = q; take = q; picked = true; break; }
                    }
                    if (!picked) { QT = 1u; take = 1u; }
                }

                const uint32_t tile_t_off = t_off + sub_off;
                const uint32_t tile_pos0 = s_pos0 + sub_off;
                const uint32_t tile_gval = s_end >> 2;

                Hy4MbAttnKey key{};
                key.T_pad = T_pad;
                key.QT = QT;
                key.is_swa = w.is_swa ? 1u : 0u;
                key.inst = uint8_t(inst);
                if (w.is_swa) {
                    if (s_end <= 512u) {
                        key.mode = 0u;
                        key.bkt = (s_end <= 256u) ? 256u : 512u;
                    } else {
                        key.mode = 1u;
                        key.bkt = (QT == 1u) ? 512u : 640u;
                    }
                } else if (s_end <= 2048u) {
                    key.mode = 0u;
                    key.bkt = hy4_dense_s_val(hy4_dense_s_idx(s_end));
                } else if (QT <= 8u) {
                    key.mode = 2u;
                    key.bkt = hy4_idx_g_key(tile_gval);
                } else {
                    key.mode = 3u;
                    key.bkt = hy4_idx_g_key(tile_gval);
                }

                DirectPlan* p_att = get_or_build_mb_attn_tile(card, key);
                ensure_patch_safe(p_att);
                p_att->patch_addr(kTagAddrKvCache, cl.kv_cache);
                p_att->patch_addr(kTagAddrKvCFast, cl.kv_c_fast);
                p_att->patch_addr(kTagAddrSinks,   w.sinks);
                p_att->patch_addr(kTagAddrSlicePos, S.pos + uint64_t(tile_t_off) * 4ull);
                p_att->patch_addr(kTagAddrIdxGSc,   S.idx_g_sc);

                if (key.mode == 0u) {
                    p_att->patch_srf(kTagSrfTOff, tile_t_off);
                    p_att->patch_srf(kTagSrfSValid, s_end);
                } else if (key.mode == 1u) {
                    const uint32_t wb = (tile_pos0 >= 511u) ? (tile_pos0 - 511u) : 0u;
                    const uint32_t sv = std::min<uint32_t>(s_end - wb, (QT == 1u) ? 512u : 640u);
                    p_att->patch_srf(kTagSrfTOff, tile_t_off);
                    p_att->patch_srf(kTagSrfWinBase, wb);
                    p_att->patch_srf(kTagSrfSValid, sv);
                } else if (key.mode == 2u) {
                    const uint64_t sel_dst = (sl.is_verify && cl.dfly_sel != 0) ? cl.dfly_sel : S.idx_sel;
                    p_att->patch_addr(kTagAddrSliceIdxQ,  S.idx_q + uint64_t(tile_t_off) * 16ull * 128ull * 2ull);
                    p_att->patch_addr(kTagAddrSliceIdxIw, S.idx_iw_f32 + uint64_t(tile_t_off) * 64ull * 4ull);
                    p_att->patch_addr(kTagAddrDflySel,    sel_dst);
                    uint32_t ci = 0u;
                    for (uint32_t go = 0u; go < key.bkt; go += 65536u, ++ci) {
                        p_att->patch_addr(int(kTagAddrIdxKBase) + int(ci),
                                          cl.idx_k_cache + uint64_t(go) * 128ull * 2ull);
                    }
                    p_att->patch_srf(kTagSrfGValid, tile_gval);
                    p_att->patch_srf(kTagSrfTOff, tile_t_off);
                } else {
                    p_att->patch_addr(kTagAddrSliceIdxQ,  S.idx_q + uint64_t(tile_t_off) * 16ull * 128ull * 2ull);
                    p_att->patch_addr(kTagAddrSliceIdxIw, S.idx_iw_f32 + uint64_t(tile_t_off) * 64ull * 4ull);
                    uint32_t ci = 0u;
                    for (uint32_t go = 0u; go < key.bkt; go += 16384u, ++ci) {
                        p_att->patch_addr(int(kTagAddrIdxKBase) + int(ci),
                                          cl.idx_k_cache + uint64_t(go) * 128ull * 2ull);
                    }
                    p_att->patch_srf(kTagSrfGValid, tile_gval);
                    const uint32_t n_tiles = QT / 16u;
                    for (uint32_t tk = 0; tk < n_tiles; ++tk) {
                        p_att->patch_srf(int(kTagSrfTOff) + int(tk), tile_t_off + tk * 16u);
                    }
                }
                chain.push_back(p_att);

                // If this was the LAST tile of a finished prefill slice on Card 1 DFly target layer, save dfly_sel[0]!
                if (card == 1 && sl.want_last_logit && (sub_off + take == n_s) && s_end > 2048u && cl.dfly_sel != 0) {
                    flush_chain();
                    const uint32_t src_row = (key.mode == 3u) ? ((QT / 16u) - 1u) : (take - 1u);
                    rt[1]->copy_sync(S.idx_sel + uint64_t(src_row) * 2048ull * 4ull, cl.dfly_sel, 2048ull * 4ull);
                }
                sub_off += take;
            }
        }

        // Post-attention + FFN/MoE across ALL T_pad tokens in ONE unified pass!
        DirectPlan* p_post = get_or_build_mb_post(l, T_pad);
        chain.push_back(p_post);
        if (!w.is_moe) {
            if (card == 0 && l + 1u == l1) {
                std::vector<DirectMappedXfer> d2h0;
                if (pp_bf16) d2h0.push_back({sio.va(0, sio.pp_bf16[io]), S.x_cur, T_pad * 12288u * 2u});
                else {
                    d2h0.push_back({sio.va(0, sio.pp_i8[io]), S.pp_i8, T_pad * 12288u});
                    d2h0.push_back({sio.va(0, sio.pp_sc[io]), S.pp_sc, T_pad * 64u * 4u});
                }
                flush_chain(d2h0);
            } else {
                flush_chain();
            }
        } else {
            flush_chain(d2h_idx);
            if (card == 0 && l + 1u == l1) {
                if (pp_bf16) {
                    DirectMappedXfer d2h0[] = {{sio.va(0, sio.pp_bf16[io]), S.x_cur, T_pad * 12288u * 2u}};
                    run_pf_moe_half_b(0, l, T_pad, T_valid, {}, d2h0);
                } else {
                    DirectMappedXfer d2h0[] = {
                        {sio.va(0, sio.pp_i8[io]), S.pp_i8, T_pad * 12288u},
                        {sio.va(0, sio.pp_sc[io]), S.pp_sc, T_pad * 64u * 4u},
                    };
                    run_pf_moe_half_b(0, l, T_pad, T_valid, {}, d2h0);
                }
            } else {
                run_pf_moe_half_b(card, l, T_pad, T_valid);
            }
        }
    }
}

// ========================= Public Hy4Flash Class =========================

Hy4Flash::Hy4Flash(const WeightPack& weights, uint32_t max_context, uint32_t init_cap, uint32_t num_slots,
                   const WeightPack* vision_pack)
    : impl_(std::make_unique<Impl>()) {
    auto& s = *impl_;
    const auto t_init = std::chrono::steady_clock::now();
    s.num_slots = std::clamp<uint32_t>(num_slots, 1u, 16u);
    s.active_slot = 0u;

    s.cfg = Hy4FlashConfig::from_pack(weights);
    if (const char* el = std::getenv("G2E_HY4_LIMIT_LAYERS")) {
        const uint32_t lim = uint32_t(std::atoi(el));
        if (lim >= 2u && lim < s.cfg.num_layers) {
            s.cfg.num_layers = lim;
            s.cfg.is_swa.resize(lim);
            s.cfg.is_moe.resize(lim);
            std::vector<uint32_t> ef;
            for (uint32_t l : s.cfg.engram_layers) if (l < lim) ef.push_back(l);
            s.cfg.engram_layers = std::move(ef);
            s.cfg.has_dfly = false;
        }
    }
    s.pack_path = weights.path();
    s.max_ctx = std::min<uint32_t>(max_context, s.cfg.max_position_embeddings);
    s.pp_bf16 = (std::getenv("G2E_HY4_PP_BF16") && std::getenv("G2E_HY4_PP_BF16")[0] == '1');
    s.dec_mme_moe = !(std::getenv("G2E_HY4_DEC_TPC_MOE") && std::getenv("G2E_HY4_DEC_TPC_MOE")[0] == '1');
    s.sparse_tile16 = !(std::getenv("G2E_HY4_EXACT_SPARSE") && std::getenv("G2E_HY4_EXACT_SPARSE")[0] == '1');

    // PP-2 hardware-balanced split: 20 for full 42L (C0 TB4: L0..19 [1D+19M+6Sp+14SWA+2Eng, ~68.4 GiB],
    // C1 TB5: L20..41 [22M+6Sp+16SWA+2Eng+Head+DFly, ~81.0 GiB] — balances TB4 vs TB5 + L0 Dense -> ~13K tok/s prefill!)
    s.split = (s.cfg.num_layers == 42u) ? 20u : std::max<uint32_t>(1u, s.cfg.num_layers / 2u);
    if (const char* es = std::getenv("G2E_HY4_SPLIT")) {
        int v = std::atoi(es);
        if (v >= 1 && uint32_t(v) < s.cfg.num_layers) s.split = uint32_t(v);
    }

    s.init_e4m3fn_lut();
    s.init_rope_inv_freq();
    s.mme.dir = std::string(G2E_SOURCE_DIR) + "/tools/mme_descs_hy4";
    {
        for (uint32_t ti = 0; ti < Hy4Flash::Impl::kNumTileM; ++ti) {
            const std::string ms = std::to_string(Hy4Flash::Impl::kTileM[ti]);
            s.tmpl_w1[ti] = &s.mme.get("moe_w1_f8_" + ms);
            s.tmpl_w2[ti] = &s.mme.get("moe_w2_f8_" + ms);
        }
        auto patch_bg_pv_s576 = [](MmeTemplate tmpl, uint32_t B, uint32_t S) -> MmeTemplate {
            const uint32_t kOldB = S * 512u;
            const uint32_t kNewB = S * 576u;
            const uint32_t kOldTot = B * kOldB;
            const uint32_t kNewTot = B * kNewB;
            for (auto& d : tmpl.descs) {
                auto wref = [&](uint32_t off) -> uint32_t& { return d.words[(off - 8u) / 4u]; };
                if (wref(0x98u + 14u * 4u) != 512u || wref(0x98u + 1u * 4u) != kOldB || wref(0x98u + 2u * 4u) != kOldTot) {
                    throw std::runtime_error("hy4: unexpected bg_pv tensorB layout");
                }
                wref(0x98u + 1u * 4u)  = kNewB;
                wref(0x98u + 2u * 4u)  = kNewTot;
                wref(0x98u + 3u * 4u)  = kNewTot;
                wref(0x98u + 4u * 4u)  = kNewTot;
                if (wref(0x98u + 7u * 4u) == 2u * kOldB) wref(0x98u + 7u * 4u) = 2u * kNewB;
                wref(0x98u + 8u * 4u)  = kNewTot;
                wref(0x98u + 9u * 4u)  = kNewTot;
                wref(0x98u + 11u * 4u) = kNewB;
                wref(0x98u + 12u * 4u) = kNewTot;
                wref(0x98u + 13u * 4u) = kNewTot;
                wref(0x98u + 14u * 4u) = 576u;
                wref(0x98u + 15u * 4u) = kNewB;
                wref(0x98u + 16u * 4u) = kNewTot;
                wref(0x98u + 17u * 4u) = kNewTot;
                for (uint32_t ai = 1u; ai < 5u; ++ai) {
                    for (uint32_t slv = 0u; slv < 2u; ++slv) {
                        uint32_t& v = wref(0x15Cu + ai * 40u + slv * 20u + 2u * 4u);
                        if (v == kOldB) v = kNewB;
                    }
                }
            }
            return tmpl;
        };
        auto patch_2d_pv_s576 = [](MmeTemplate tmpl, uint32_t S) -> MmeTemplate {
            const uint32_t kOldB = S * 512u;
            const uint32_t kNewB = S * 576u;
            for (auto& d : tmpl.descs) {
                auto wref = [&](uint32_t off) -> uint32_t& { return d.words[(off - 8u) / 4u]; };
                if (wref(0x98u + 14u * 4u) != 512u || wref(0x98u + 1u * 4u) != kOldB) {
                    throw std::runtime_error("hy4: unexpected 2d_pv tensorB layout");
                }
                for (uint32_t wi : {1u, 2u, 3u, 4u, 7u, 8u, 9u, 11u, 12u, 13u, 15u, 16u, 17u}) {
                    if (wref(0x98u + wi * 4u) == kOldB) wref(0x98u + wi * 4u) = kNewB;
                }
                wref(0x98u + 14u * 4u) = 576u;
            }
            return tmpl;
        };
        s.tmpl_pf8b_pv_s576      = patch_bg_pv_s576(s.mme.get("pf8b_sp_pv_2048"), 8u, 2048u);
        s.tmpl_pf4b_pv_s576      = patch_bg_pv_s576(s.mme.get("pf4b_sp_pv_2048"), 4u, 2048u);
        s.tmpl_pf16_pv_s576      = patch_2d_pv_s576(s.mme.get("pf16_sp_pv_2048"), 2048u);
        s.tmpl_v8_sw_pv_640_s576 = patch_2d_pv_s576(s.mme.get("v8_sw_pv_640"),    640u);
        s.tmpl_d4_sw_pv_640_s576 = patch_2d_pv_s576(s.mme.get("d4_sw_pv_640"),    640u);
        s.tmpl_pf128_sw_pv_640_s576 = patch_2d_pv_s576(s.mme.get("pf128_sw_pv_640"), 640u);
        static constexpr uint32_t kDfS[5] = {256, 512, 1024, 2048, 2176};
        for (uint32_t si = 0; si < 5u; ++si) {
            s.tmpl_df7_pv_s576[si] = patch_2d_pv_s576(s.mme.get("df7_sp_pv_" + std::to_string(kDfS[si])), kDfS[si]);
        }
    }

    // 1. Open BOTH Gaudi2 cards in a single process (0-Synapse Direct-SCAL!)
    DirectRuntime::ensure_scal_config();
    auto pcis = DirectRuntime::enumerate_gaudi2_pci();
    if (pcis.size() < 2) {
        throw std::runtime_error("hy4: requires 2 Gaudi2 cards, found " + std::to_string(pcis.size()));
    }
    s.pci_ids = {pcis[0], pcis[1]};
    DirectRuntime::Options opt;
    opt.spin_wait = true;
    opt.mme_diff = true;
    opt.pdma_patches = true;
    opt.tpc_merge = false;
    for (int c = 0; c < 2; ++c) {
        s.rt[c] = std::make_unique<DirectRuntime>(s.pci_ids[c]);
        s.rt[c]->set_options(opt);
        s.tpc[c].load_all(*s.rt[c]);
        s.dyn_moe[c] = std::make_unique<DirectDynMmeSet>(*s.rt[c], 10u, 512u, 8u << 20);
    }

    // 2. Parse data_start & mmap .g2w file for zero-copy Engram tables in Host RAM
    {
        const auto j = nlohmann::json::parse(weights.header_json());
        s.pack_data_start = j.at("data_start").get<uint64_t>();
        s.pack_fd = ::open(s.pack_path.c_str(), O_RDONLY);
        if (s.pack_fd < 0) throw std::runtime_error("hy4: open pack failed");
        struct stat st{};
        if (::fstat(s.pack_fd, &st) != 0) throw std::runtime_error("hy4: fstat pack failed");
        s.pack_file_size = size_t(st.st_size);
        s.pack_mmap = ::mmap(nullptr, s.pack_file_size, PROT_READ, MAP_SHARED, s.pack_fd, 0);
        if (s.pack_mmap == MAP_FAILED) { s.pack_mmap = nullptr; throw std::runtime_error("hy4: mmap pack failed"); }
        (void)::madvise(s.pack_mmap, s.pack_file_size, MADV_RANDOM);
    }

    // 3. Load Host embed.weight + Engram metadata/tables (0 GiB Gaudi2 HBM!)
    {
        const auto& emb_e = weights.at("embed.weight");
        s.embed_bf16.resize(emb_e.bytes / 2u);
        weights.read_into("embed.weight", s.embed_bf16.data());

        if (!s.cfg.engram_layers.empty()) {
            const auto& lte = weights.at("engram.lookup_table");
            s.engram_lookup_table.resize(lte.bytes / 4u);
            weights.read_into("engram.lookup_table", s.engram_lookup_table.data());

            int card_slot_cnt[2] = {0, 0};
            for (uint32_t l : s.cfg.engram_layers) {
                Hy4EngramHost eh;
                eh.layer_idx = l;
                eh.card = (l < s.split) ? 0 : 1;
                eh.card_slot = card_slot_cnt[eh.card]++;
                const std::string ep = "engram." + std::to_string(l) + ".";
                weights.read_into(ep + "mult", eh.mult.data());
                weights.read_into(ep + "sizes", eh.sizes.data());
                weights.read_into(ep + "offsets", eh.offsets.data());
                std::vector<uint16_t> hn_bf(16u * 96u);
                weights.read_into(ep + "head_norms", hn_bf.data());
                for (int h = 0; h < 16; ++h)
                    for (int d = 0; d < 96; ++d)
                        eh.head_norms[h][d] = bf16_to_f32(hn_bf[size_t(h) * 96u + d]);
                if (s.cfg.engram_has_tables && weights.has(ep + "emb_f8")) {
                    const auto& f8e = weights.at(ep + "emb_f8");
                    const auto& sce = weights.at(ep + "emb_sc");
                    eh.n_rows = f8e.shape[0];
                    eh.emb_f8_bytes = f8e.bytes;
                    eh.emb_sc_bytes = sce.bytes;
                    eh.emb_f8_file_off = s.pack_data_start + f8e.file_offset;
                    eh.emb_sc_file_off = s.pack_data_start + sce.file_offset;
                    eh.emb_f8 = static_cast<const uint8_t*>(s.pack_mmap) + eh.emb_f8_file_off;
                    eh.emb_sc = reinterpret_cast<const uint16_t*>(
                        static_cast<const uint8_t*>(s.pack_mmap) + eh.emb_sc_file_off);
                }
                s.engrams.push_back(eh);
            }
        }
    }

    // 4. Plan compact HBM weight arenas per card (Card 0: L0..split-1; Card 1: Lsplit..L-1 + Head)
    s.lw.resize(s.cfg.num_layers);
    s.lc.resize(s.cfg.num_layers);
    std::array<std::vector<UploadItem>, 2> up_items;
    std::array<uint64_t, 2> arena_cur = {0, 0};

    auto add_w = [&](int c, const std::string& name, uint64_t* target,
                     bool interleave_128 = false, bool f32_hc8_to_bf16_16 = false, bool f32_to_bf16 = false) {
        const auto& e = weights.at(name);
        const uint64_t dst_bytes = f32_to_bf16 ? (e.bytes / 2ull) : e.bytes;
        arena_cur[c] = hy4_align_up(arena_cur[c], 4096);
        const uint64_t dst = arena_cur[c];
        arena_cur[c] += dst_bytes;
        *target = dst;
        up_items[c].push_back({dst, s.pack_data_start + e.file_offset, e.bytes, target, interleave_128, f32_hc8_to_bf16_16, f32_to_bf16});
    };

    for (uint32_t l = 0; l < s.cfg.num_layers; ++l) {
        auto& w = s.lw[l];
        const int c = (l < s.split) ? 0 : 1;
        w.card = c;
        w.is_swa = s.cfg.is_swa[l];
        w.is_moe = s.cfg.is_moe[l];
        w.attn_fp8 = s.cfg.layer_attn_fp8(l);
        w.heads = s.cfg.layer_heads(l);
        for (const auto& eh : s.engrams) {
            if (eh.layer_idx == l) { w.has_engram = true; w.engram_slot = eh.card_slot; }
        }

        const std::string bp = "blk." + std::to_string(l) + ".";
        add_w(c, bp + "attn_hc.fn", &w.attn_hc_fn, false, /*f32_hc8_to_bf16_16=*/true);
        add_w(c, bp + "attn_hc.base", &w.attn_hc_base);
        add_w(c, bp + "attn_hc.scale", &w.attn_hc_sc);
        add_w(c, bp + "ffn_hc.fn", &w.ffn_hc_fn, false, /*f32_hc8_to_bf16_16=*/true);
        add_w(c, bp + "ffn_hc.base", &w.ffn_hc_base);
        add_w(c, bp + "ffn_hc.scale", &w.ffn_hc_sc);

        add_w(c, bp + "in_norm", &w.in_norm);
        add_w(c, bp + "post_attn_norm", &w.post_attn_norm);
        add_w(c, bp + "post_proj_norm", &w.post_proj_norm);
        add_w(c, bp + "post_ffn_norm", &w.post_ffn_norm);

        add_w(c, bp + "attn.q_a", &w.q_a);
        add_w(c, bp + "attn.q_a_norm", &w.q_a_norm);
        add_w(c, bp + "attn.kv_a", &w.kv_a);
        add_w(c, bp + "attn.kv_a_norm", &w.kv_a_norm);
        add_w(c, bp + "attn.w_uk", &w.w_uk);
        add_w(c, bp + "attn.w_uv", &w.w_uv);
        add_w(c, bp + "attn.sinks", &w.sinks);

        if (w.attn_fp8) {
            add_w(c, bp + "attn.q_b_f8", &w.q_b);
            add_w(c, bp + "attn.q_b_sc_int", &w.q_b_sc);
            add_w(c, bp + "attn.gate_f8", &w.gate);
            add_w(c, bp + "attn.gate_sc_int", &w.gate_sc);
            add_w(c, bp + "attn.gate_sc_lin", &w.gate_sc_bf, false, false, /*f32_to_bf16=*/true);
            add_w(c, bp + "attn.o_f8", &w.o_proj);
            add_w(c, bp + "attn.o_sc_int", &w.o_sc);
        } else {
            add_w(c, bp + "attn.q_b", &w.q_b);
            add_w(c, bp + "attn.gate", &w.gate);
            add_w(c, bp + "attn.o", &w.o_proj);
        }

        if (!w.is_swa) {
            add_w(c, bp + "idx.wq_b", &w.idx_wq_b);
            add_w(c, bp + "idx.wk", &w.idx_wk);
            add_w(c, bp + "idx.k_norm", &w.idx_k_norm);
            add_w(c, bp + "idx.w_proj", &w.idx_w_proj);
            add_w(c, bp + "idx.val_proj", &w.idx_val);
            add_w(c, bp + "idx.gate_proj", &w.idx_gate);
            add_w(c, bp + "idx.pos_bias", &w.idx_pos_bias);
            add_w(c, bp + "idx.key_norm", &w.idx_key_norm);
        }

        if (!w.is_moe) {
            add_w(c, bp + "dense.w_gu", &w.dns_gu);
            add_w(c, bp + "dense.w_dn", &w.dns_dn);
        } else {
            add_w(c, bp + "moe.router_w", &w.router_w);
            add_w(c, bp + "moe.router_bias", &w.router_bias);
            add_w(c, bp + "moe.pre_proj", &w.pre_proj);
            add_w(c, bp + "moe.post_proj", &w.post_proj);
            add_w(c, bp + "sh.w_gu", &w.sh_gu);
            add_w(c, bp + "sh.w_dn", &w.sh_dn);
            add_w(c, bp + "moe.w1_f8", &w.w1_f8);
            add_w(c, bp + "moe.w1_sc_lin", &w.w1_sc_lin, /*interleave_128=*/true);
            add_w(c, bp + "moe.w1_sc_lin", &w.w1_sc_bf,  false, false, /*f32_to_bf16=*/true);
            add_w(c, bp + "moe.w1_sc_tpc", &w.w1_sc_tpc);
            add_w(c, bp + "moe.w2_f8", &w.w2_f8);
            add_w(c, bp + "moe.w2_sc_lin", &w.w2_sc_lin, /*interleave_128=*/true);
            add_w(c, bp + "moe.w2_sc_lin", &w.w2_sc_bf,  false, false, /*f32_to_bf16=*/true);
            add_w(c, bp + "moe.w2_sc_tpc", &w.w2_sc_tpc);
        }

        if (w.has_engram) {
            const std::string ep = "engram." + std::to_string(l) + ".";
            add_w(c, ep + "kv_proj_w", &w.eng_kv_w);
            add_w(c, ep + "kv_proj_b", &w.eng_kv_b);
            add_w(c, ep + "norm_key", &w.eng_norm_k);
            add_w(c, ep + "norm_query", &w.eng_norm_q);
            add_w(c, ep + "pre_gamma", &w.eng_pre_gamma);
            add_w(c, ep + "hc_scales", &w.eng_hc_scales);
        }
    }

    // Card 1 Head weights
    add_w(1, "hc_head.fn", &s.hw.hc_head_fn);
    add_w(1, "hc_head.base", &s.hw.hc_head_base);
    add_w(1, "hc_head.scale", &s.hw.hc_head_sc);
    add_w(1, "final_norm.weight", &s.hw.final_norm);
    add_w(1, "lm_head.weight", &s.hw.lm_head);

    // Card 1 DFly2.1 speculative draft weights (only when ALL target KV layers reside on Card 1!)
    s.dfly_slot_of_layer.fill(-1);
    bool dfly_ok = s.cfg.has_dfly && weights.has("dfly.final_norm") &&
                   s.cfg.dfly_target_kv_layers.size() == s.cfg.dfly_num_layers &&
                   s.cfg.dfly_num_layers == 5u;
    if (dfly_ok) {
        for (uint32_t tl : s.cfg.dfly_target_kv_layers) {
            if (tl < s.split || tl >= s.cfg.num_layers || s.cfg.is_swa[tl]) {
                dfly_ok = false;
                break;
            }
        }
    }
    if (dfly_ok) {
        for (uint32_t dl = 0; dl < 5u; ++dl) {
            s.dfly_slot_of_layer[s.cfg.dfly_target_kv_layers[dl]] = int(dl);
        }
        add_w(1, "embed.weight", &s.hw.embed_c1);
        add_w(1, "dfly.final_norm", &s.dfw.final_norm);
        add_w(1, "dfly.fusion.eh_proj", &s.dfw.fus_eh_proj);
        add_w(1, "dfly.fusion.enorm", &s.dfw.fus_enorm);
        add_w(1, "dfly.fusion.hnorm", &s.dfw.fus_hnorm);
        add_w(1, "dfly.fusion.gates", &s.dfw.fus_gates);
        add_w(1, "dfly.lc.hidden_norm", &s.dfw.lc_hnorm);
        add_w(1, "dfly.lc.embed_norm", &s.dfw.lc_enorm);
        add_w(1, "dfly.lc.gate_up", &s.dfw.lc_gu);
        add_w(1, "dfly.lc.down", &s.dfw.lc_dn);
        add_w(1, "dfly.lc.out_proj", &s.dfw.lc_out);
        add_w(1, "dfly.lc.slot_scale", &s.dfw.lc_slot_sc);
        add_w(1, "dfly.conf.weight", &s.dfw.conf_w);
        add_w(1, "dfly.conf.bias", &s.dfw.conf_b);
        for (uint32_t dl = 0; dl < 5u; ++dl) {
            const std::string bp = "dfly." + std::to_string(dl) + ".";
            auto& dw = s.dfw.layers[dl];
            add_w(1, bp + "in_norm", &dw.in_norm);
            add_w(1, bp + "post_attn_norm", &dw.post_attn_norm);
            add_w(1, bp + "post_proj_norm", &dw.post_proj_norm);
            add_w(1, bp + "attn.q_a", &dw.q_a);
            add_w(1, bp + "attn.q_a_norm", &dw.q_a_norm);
            add_w(1, bp + "attn.q_b", &dw.q_b);
            add_w(1, bp + "attn.kv_a", &dw.kv_a);
            add_w(1, bp + "attn.kv_a_norm", &dw.kv_a_norm);
            add_w(1, bp + "attn.w_uk", &dw.w_uk);
            add_w(1, bp + "attn.w_uv", &dw.w_uv);
            add_w(1, bp + "attn.gate", &dw.gate);
            add_w(1, bp + "attn.o", &dw.o_proj);
            add_w(1, bp + "attn.sinks", &dw.sinks);
            add_w(1, bp + "mlp.w_gu", &dw.mlp_gu);
            add_w(1, bp + "mlp.w_dn", &dw.mlp_dn);
        }
        s.dfw.loaded = true;
        s.dfly_on = !(std::getenv("G2E_HY4_NO_DFLY") && std::getenv("G2E_HY4_NO_DFLY")[0] == '1');
    }

    // 5. Allocate weight arenas + relocate pointers + stream IN PARALLEL onto Card 0 & Card 1!
    for (int c = 0; c < 2; ++c) {
        s.weight_arena[c] = ScalHbmBuffer(*s.rt[c], hy4_align_up(arena_cur[c], 4096));
        const uint64_t base = s.weight_arena[c].address();
        for (auto& it : up_items[c]) *it.target_ptr += base;
    }

    std::exception_ptr up_err;
    std::mutex up_mu;
    auto stream_card = [&](int c) {
        try {
            RawFd f(s.pack_path);
            constexpr uint64_t kStage = 128ull << 20;
            void* stage = nullptr;
            if (::posix_memalign(&stage, 4096, kStage) != 0 || !stage) throw std::bad_alloc();
            const uint64_t st_va = s.rt[c]->map_host_memory(stage, kStage);
            const uint64_t base = s.weight_arena[c].address();
            try {
                uint64_t cur_len = 0, batch_dst = 0;
                std::vector<std::pair<uint64_t, uint64_t>> uploaded_ranges;
                uploaded_ranges.reserve(up_items[c].size());
                auto flush = [&]() {
                    if (cur_len > 0) {
                        s.rt[c]->pdma_h2d_mapped_sync(st_va, base + batch_dst, cur_len);
                        cur_len = 0;
                    }
                    // Immediately evict already-uploaded HBM weights from Host page cache so 60.24 GiB Engram stays 100% RAM-resident!
                    for (const auto& [fo, nb] : uploaded_ranges) {
                        (void)::posix_fadvise(f.fd, off_t(fo), off_t(nb), POSIX_FADV_DONTNEED);
                    }
                    uploaded_ranges.clear();
                };
                std::vector<float> tmp_f32;
                for (const auto& it : up_items[c]) {
                    if (it.bytes == 0) continue;
                    const uint64_t out_bytes = it.f32_to_bf16 ? (it.bytes / 2ull) : it.bytes;
                    auto load_item = [&](void* dst_p) {
                        if (it.f32_to_bf16) {
                            const size_t nf = size_t(it.bytes / sizeof(float));
                            if (tmp_f32.size() < nf) tmp_f32.resize(nf);
                            f.pread_all(tmp_f32.data(), it.bytes, it.file_off);
                            uint16_t* out_bf = static_cast<uint16_t*>(dst_p);
                            for (size_t i = 0; i < nf; ++i) out_bf[i] = f32_to_bf16(tmp_f32[i]);
                        } else {
                            f.pread_all(dst_p, it.bytes, it.file_off);
                            if (it.interleave_128) interleave_f32_128_inplace(dst_p, it.bytes);
                            if (it.f32_hc8_to_bf16_16) convert_hc8_f32_to_bf16_16_inplace(dst_p, it.bytes);
                        }
                    };
                    if (cur_len > 0 && (it.dst_off == batch_dst + cur_len) && (cur_len + out_bytes <= kStage)) {
                        load_item(static_cast<char*>(stage) + cur_len);
                        uploaded_ranges.push_back({it.file_off, it.bytes});
                        cur_len += out_bytes;
                        continue;
                    }
                    flush();
                    if (out_bytes <= kStage) {
                        batch_dst = it.dst_off;
                        load_item(stage);
                        uploaded_ranges.push_back({it.file_off, it.bytes});
                        cur_len = out_bytes;
                    } else {
                        for (uint64_t off = 0; off < it.bytes; off += kStage) {
                            const uint64_t chunk = std::min(kStage, it.bytes - off);
                            f.pread_all(stage, chunk, it.file_off + off);
                            if (it.interleave_128) interleave_f32_128_inplace(stage, chunk);
                            s.rt[c]->pdma_h2d_mapped_sync(st_va, base + it.dst_off + off, chunk);
                            (void)::posix_fadvise(f.fd, off_t(it.file_off + off), off_t(chunk), POSIX_FADV_DONTNEED);
                        }
                    }
                }
                flush();
                s.rt[c]->unmap_host_memory(st_va);
                ::free(stage);
            } catch (...) {
                s.rt[c]->unmap_host_memory(st_va);
                ::free(stage);
                throw;
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(up_mu);
            if (!up_err) up_err = std::current_exception();
        }
    };
    std::thread th0(stream_card, 0), th1(stream_card, 1);
    th0.join();
    th1.join();
    if (up_err) std::rethrow_exception(up_err);

    // 5b. Pin all Host-RAM Engram tables (60.24 GiB) into 2 MiB THP anonymous RAM (ZERO NVMe page faults forever + 512x fewer dTLB misses!)
    const bool prefault_engram = s.cfg.engram_has_tables && !s.engrams.empty() &&
                                 !(std::getenv("G2E_HY4_NO_PREFAULT_ENGRAM") && std::getenv("G2E_HY4_NO_PREFAULT_ENGRAM")[0] == '1');
    if (prefault_engram) {
        const auto te0 = std::chrono::steady_clock::now();
        const uint64_t phys_bytes = uint64_t(::sysconf(_SC_PHYS_PAGES)) * uint64_t(::sysconf(_SC_PAGE_SIZE));
        const bool force_mmap = (std::getenv("G2E_HY4_ENGRAM_MMAP") && std::getenv("G2E_HY4_ENGRAM_MMAP")[0] == '1');
        uint64_t eng_total = 0;
        for (const auto& eh : s.engrams) eng_total += eh.emb_f8_bytes + eh.emb_sc_bytes;
        const bool use_anon_thp = !force_mmap && (phys_bytes >= eng_total + (48ull << 30));

        std::vector<std::thread> eths;
        eths.reserve(s.engrams.size());
        std::exception_ptr eng_err;
        std::mutex eng_mu;
        for (auto& eh : s.engrams) {
            eths.emplace_back([&]() {
                try {
                    if (use_anon_thp && eh.emb_f8_bytes > 0) {
                        const uint64_t f8_al = hy4_align_up(eh.emb_f8_bytes, 4096);
                        const uint64_t sc_al = hy4_align_up(eh.emb_sc_bytes, 4096);
                        const uint64_t tot = hy4_align_up(f8_al + sc_al, 2ull << 20);
                        void* buf = ::mmap(nullptr, tot, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                        if (buf != MAP_FAILED) {
#ifdef MADV_HUGEPAGE
                            (void)::madvise(buf, tot, MADV_HUGEPAGE);
#endif
                            RawFd rf(s.pack_path);
                            constexpr uint64_t kChunk = 64ull << 20;
                            auto read_sec = [&](uint8_t* dst, uint64_t nb, uint64_t foff) {
                                for (uint64_t o = 0; o < nb; o += kChunk) {
                                    const uint64_t c = std::min(kChunk, nb - o);
                                    rf.pread_all(dst + o, c, foff + o);
                                }
                                (void)::posix_fadvise(rf.fd, off_t(foff), off_t(nb), POSIX_FADV_DONTNEED);
                            };
                            uint8_t* base_p = static_cast<uint8_t*>(buf);
                            read_sec(base_p, eh.emb_f8_bytes, eh.emb_f8_file_off);
                            if (eh.emb_sc_bytes > 0) read_sec(base_p + f8_al, eh.emb_sc_bytes, eh.emb_sc_file_off);
                            eh.anon_buf = buf;
                            eh.anon_bytes = tot;
                            eh.emb_f8 = base_p;
                            eh.emb_sc = reinterpret_cast<const uint16_t*>(base_p + f8_al);
                            return;
                        }
                    }
                    auto warm_region = [](const uint8_t* ptr, uint64_t nb) {
                        if (!ptr || nb == 0) return;
                        const uintptr_t p0 = reinterpret_cast<uintptr_t>(ptr) & ~uintptr_t(4095);
                        const uint64_t len = nb + (reinterpret_cast<uintptr_t>(ptr) - p0);
                        (void)::madvise(reinterpret_cast<void*>(p0), len, MADV_SEQUENTIAL);
                        (void)::madvise(reinterpret_cast<void*>(p0), len, MADV_WILLNEED);
                        volatile uint64_t sink = 0;
                        uint64_t acc = 0;
                        for (uint64_t off = 0; off < nb; off += 4096ull) acc += ptr[off];
                        sink = acc;
                        (void)sink;
                        (void)::madvise(reinterpret_cast<void*>(p0), len, MADV_RANDOM);
                    };
                    warm_region(eh.emb_f8, eh.emb_f8_bytes);
                    warm_region(reinterpret_cast<const uint8_t*>(eh.emb_sc), eh.emb_sc_bytes);
                } catch (...) {
                    std::lock_guard<std::mutex> lk(eng_mu);
                    if (!eng_err) eng_err = std::current_exception();
                }
            });
        }
        for (auto& th : eths) th.join();
        if (eng_err) std::rethrow_exception(eng_err);
        const double esec = std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();
        std::printf("[Hy4Flash] Loaded %zu Host-RAM Engram tables (%.2f GiB, %s) in %.1fs\n",
                    s.engrams.size(), double(eng_total) / double(1ull << 30),
                    use_anon_thp ? "2MiB-THP-anon, 0-fault" : "mmap-prefault", esec);
        std::fflush(stdout);
    }

    // 5b. Optional Card-0 Vision Tower (0.83 GiB weights + 0.36 GiB scratch, shares Card 0 SRAM cleanly!)
    if (vision_pack) {
        s.vision = std::make_unique<Hy4Vision>(*s.rt[0], *vision_pack);
    }

    // 6. Allocate SharedIO + Scratch + Multi-Slot KV arenas (auto-capped to fit cleanly in 96 GiB/card!)
    alloc_shared_io(s.sio, *s.rt[0], *s.rt[1]);
    alloc_card_scratch(s.scr[0], *s.rt[0], 0);
    alloc_card_scratch(s.scr[1], *s.rt[1], 1);
    uint32_t eff_cap = init_cap;
    if (s.num_slots > 1u) {
        // Compute max per-slot KV capacity that fits ALL num_slots simultaneously inside both cards' 96 GiB HBM!
        for (int c = 0; c < 2; ++c) {
            const uint64_t vis_bytes = (c == 0 && s.vision) ? (1350ull << 20) : 0ull;
            const uint64_t used = s.weight_arena[c].size() + s.scr[c].buf.size() + vis_bytes + (3ull << 30);
            const uint64_t avail = (used < (96ull << 30)) ? ((96ull << 30) - used) : (1ull << 30);
            uint32_t n_swa = 0, n_sp = 0;
            const uint32_t l0 = (c == 0) ? 0u : s.split;
            const uint32_t l1 = (c == 0) ? s.split : s.cfg.num_layers;
            for (uint32_t l = l0; l < l1; ++l) { if (s.cfg.is_swa[l]) ++n_swa; else ++n_sp; }
            const uint64_t fixed_per_slot = uint64_t(n_swa) * (2048ull * (576ull + 512ull) * 2ull) +
                                            uint64_t(n_sp) * (2048ull * 512ull * 2ull + (128ull << 10)) +
                                            ((c == 1) ? (4ull << 20) : 0ull);
            const uint64_t per_slot_budget = avail / uint64_t(s.num_slots);
            if (n_sp > 0 && per_slot_budget > fixed_per_slot) {
                const uint64_t var_bytes = per_slot_budget - fixed_per_slot;
                const uint64_t bytes_per_tok = uint64_t(n_sp) * (576ull * 2ull + 64ull);  // kv + idx_k/4
                const uint32_t max_c_cap = uint32_t((var_bytes / bytes_per_tok) & ~1023ull);
                eff_cap = std::min(eff_cap, std::max<uint32_t>(4096u, max_c_cap));
            }
        }
    }
    s.allocate_kv_and_gsc(eff_cap);
    // Pre-build tiny rollback & chained DFly2.1 step plans at startup (0 first-round latency spike!)
    (void)s.get_or_build_idx_rollback(0);
    (void)s.get_or_build_idx_rollback(1);
    if (s.dfw.loaded) {
        (void)s.get_or_build_dfly_fuse();
        (void)s.get_or_build_dfly_lmhead();
        for (uint32_t stp = 0; stp < 7u; ++stp) {
            (void)s.get_or_build_dfly_lc_step_i(stp);
            (void)s.get_or_build_dfly_sm_step_i(stp);
            if (s.hw.embed_c1 != 0 && stp < 6u) {
                (void)s.get_or_build_dfly_emb_step(false, stp);
                (void)s.get_or_build_dfly_emb_step(true, stp);
            }
        }
    }

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_init).count();
    std::printf("[Hy4Flash] Ready in %.1fs: %s (sram=%.1f/%.1f MiB, slots=%u, kv=%.2f/%.2f GiB)\n",
                sec, engine_summary().c_str(),
                double(s.rt[0]->sram_usable()) / double(1ull << 20),
                double(s.rt[1]->sram_usable()) / double(1ull << 20),
                s.num_slots,
                double(s.kv_arena[0].size()) / double(1ull << 30),
                double(s.kv_arena[1].size()) / double(1ull << 30));
    std::fflush(stdout);
}

Hy4Flash::~Hy4Flash() {
    if (!impl_) return;
    auto& s = *impl_;
    s.vision.reset();
    for (int c = 0; c < 2; ++c) {
        if (s.rt[c] && s.sio.dev_va[c]) {
            s.rt[c]->unmap_host_memory(s.sio.dev_va[c]);
            s.sio.dev_va[c] = 0;
        }
    }
    if (s.sio.base) {
        ::munlock(s.sio.base, s.sio.total_bytes);
        ::free(s.sio.base);
        s.sio.base = nullptr;
    }
    for (auto& eh : s.engrams) {
        if (eh.anon_buf) {
            ::munmap(eh.anon_buf, eh.anon_bytes);
            eh.anon_buf = nullptr;
            eh.anon_bytes = 0;
        }
    }
    if (s.pack_mmap) {
        ::munmap(s.pack_mmap, s.pack_file_size);
        s.pack_mmap = nullptr;
    }
    if (s.pack_fd >= 0) {
        ::close(s.pack_fd);
        s.pack_fd = -1;
    }
}

const Hy4FlashConfig& Hy4Flash::config() const { return impl_->cfg; }
uint32_t Hy4Flash::position() const { return impl_->slots[impl_->active_slot].pos; }
uint32_t Hy4Flash::max_context() const { return impl_->max_ctx; }
uint32_t Hy4Flash::capacity() const { return impl_->cap; }
uint32_t Hy4Flash::split_layer() const { return impl_->split; }
uint32_t Hy4Flash::num_slots() const { return impl_->num_slots; }
uint32_t Hy4Flash::active_slot() const { return impl_->active_slot; }
uint32_t Hy4Flash::slot_position(uint32_t slot) const {
    if (slot >= impl_->num_slots) throw std::out_of_range("hy4: slot out of range");
    return impl_->slots[slot].pos;
}
void Hy4Flash::set_active_slot(uint32_t slot) {
    auto& s = *impl_;
    if (slot >= s.num_slots) throw std::out_of_range("hy4: slot out of range");
    if (slot == s.active_slot) return;
    s.sync_legacy_to_active_slot();
    s.active_slot = slot;
    s.sync_active_slot_to_legacy();
    s.tok_history = s.slots[slot].tok_history;
}
bool Hy4Flash::dfly_enabled() const { return impl_->dfw.loaded && impl_->dfly_on; }
void Hy4Flash::set_dfly_enabled(bool on) { impl_->dfly_on = on && impl_->dfw.loaded; }
void Hy4Flash::set_sparse_tile16(bool on) {
    if (impl_->sparse_tile16 != on) {
        impl_->sparse_tile16 = on;
        impl_->pf_shared_attn[0].clear();
        impl_->pf_shared_attn[1].clear();
        for (uint32_t kt : {16u, 32u, 64u, 128u, 256u, 512u, 1024u, 2048u, 4096u}) {
            (void)impl_->pf_shared_attn[0][kt];
            (void)impl_->pf_shared_attn[1][kt];
        }
    }
}
double Hy4Flash::last_ms() const { return impl_->last_ms; }

void Hy4Flash::reset_slot(uint32_t slot) {
    auto& s = *impl_;
    if (slot >= s.num_slots) throw std::out_of_range("hy4: slot out of range");
    auto& sl = s.slots[slot];
    sl.pos = 0;
    sl.has_pending_verify = false;
    sl.last_dfly_row = 0;
    sl.pending_c0_rollback = false;
    sl.tok_history.clear();
    sl.media_spans.clear();
    sl.mrope_delta = 0;
    if (slot == s.active_slot) {
        s.pos = 0;
        s.has_pending_verify = false;
        s.last_dfly_row = 0;
        s.tok_history.clear();
    }
    for (uint32_t l = 0; l < s.cfg.num_layers; ++l) {
        if (!s.cfg.is_swa[l]) {
            const int c = s.lw[l].card;
            s.rt[c]->zero_hbm_sync(sl.lc[l].idx_tail_tk, 4ull * 128ull * 2ull);
            s.rt[c]->zero_hbm_sync(sl.lc[l].idx_tail_cs, 2ull * 64ull * 4ull);
        }
    }
}

void Hy4Flash::reset() {
    reset_slot(impl_->active_slot);
}

bool Hy4Flash::has_vision() const { return bool(impl_->vision); }

const Hy4VisionConfig& Hy4Flash::vision_config() const {
    if (!impl_->vision) throw std::logic_error("hy4: vision tower not loaded");
    return impl_->vision->config();
}

std::vector<uint16_t> Hy4Flash::encode_image(const VisionImage& img) {
    if (!impl_->vision) throw std::logic_error("hy4: vision tower not loaded");
    return impl_->vision->encode_to_host(img);
}

void Hy4Flash::set_slot_media(uint32_t slot, std::vector<Hy4SlotMediaSpan> spans) {
    auto& s = *impl_;
    if (slot >= s.num_slots) throw std::out_of_range("hy4: slot out of range");
    std::sort(spans.begin(), spans.end(),
              [](const Hy4SlotMediaSpan& a, const Hy4SlotMediaSpan& b) { return a.tok_start < b.tok_start; });
    int32_t cum_delta = 0;
    for (auto& sp : spans) {
        sp.mrope_start = int32_t(sp.tok_start) + cum_delta;
        cum_delta += sp.pos_advance() - int32_t(sp.tok_len());
    }
    auto& sl = s.slots[slot];
    sl.media_spans = std::move(spans);
    sl.mrope_delta = cum_delta;
}

void Hy4Flash::clear_slot_media(uint32_t slot) {
    auto& s = *impl_;
    if (slot >= s.num_slots) return;
    s.slots[slot].media_spans.clear();
    s.slots[slot].mrope_delta = 0;
}

void Hy4Flash::drop_slot_media_embeddings(uint32_t slot) {
    auto& s = *impl_;
    if (slot >= s.num_slots) return;
    for (auto& sp : s.slots[slot].media_spans) sp.emb_bf16.reset();
}

bool Hy4Flash::rewind_slot_hbm(uint32_t slot, uint32_t prefix_len) {
    auto& s = *impl_;
    if (slot >= s.num_slots) return false;
    auto& sl = s.slots[slot];
    if (prefix_len == 0u || prefix_len > sl.pos) return false;
    if (prefix_len == sl.pos) return true;
    // Exactness: SWA ring size=2048 & window=512 => [prefix_len-512..prefix_len-1] intact iff (sl.pos - prefix_len) <= 1536!
    // Sparse layers linear + 4-tok group boundary => (prefix_len & 3) == 0 needs zero idx_tail!
    if ((prefix_len & 3u) != 0u || (sl.pos - prefix_len) > 1536u) return false;
    s.flush_slot_c0_rollback(slot);
    for (uint32_t l = 0; l < s.cfg.num_layers; ++l) {
        if (!s.cfg.is_swa[l]) {
            const int c = s.lw[l].card;
            s.rt[c]->zero_hbm_sync(sl.lc[l].idx_tail_tk, 4ull * 128ull * 2ull);
            s.rt[c]->zero_hbm_sync(sl.lc[l].idx_tail_cs, 2ull * 64ull * 4ull);
        }
    }
    sl.pos = prefix_len;
    sl.last_dfly_row = 0u;
    sl.has_pending_verify = false;
    sl.pending_c0_rollback = false;
    sl.tok_history.resize(prefix_len);
    {
        std::vector<Hy4SlotMediaSpan> kept;
        for (auto& sp : sl.media_spans) {
            if (sp.tok_start + sp.tok_len() <= prefix_len) {
                sp.emb_bf16.reset();
                kept.push_back(std::move(sp));
            }
        }
        set_slot_media(slot, std::move(kept));
    }
    if (slot == s.active_slot) {
        s.sync_active_slot_to_legacy();
        s.tok_history = sl.tok_history;
    }
    return true;
}

bool Hy4Flash::copy_slot_prefix_hbm(uint32_t dst_slot, uint32_t src_slot, uint32_t prefix_len) {
    auto& s = *impl_;
    if (dst_slot >= s.num_slots || src_slot >= s.num_slots || dst_slot == src_slot) return false;
    auto& src = s.slots[src_slot];
    auto& dst = s.slots[dst_slot];
    if (prefix_len == 0u || prefix_len > src.pos) return false;
    // Exactness: SWA 2048-ring holds 512 window intact whenever (src.pos - prefix_len) <= 1536; Sparse 4-tok aligned needs 0 tail!
    if (prefix_len != src.pos && ((prefix_len & 3u) != 0u || (src.pos - prefix_len) > 1536u)) return false;

    s.flush_slot_c0_rollback(src_slot);
    const uint32_t g_cnt = prefix_len >> 2;
    const bool exact_end = (prefix_len == src.pos);
    const uint32_t df_row = src.last_dfly_row;

    std::exception_ptr ep0, ep1;
    auto copy_card = [&](int c, std::exception_ptr* ep) {
        try {
            const uint32_t l0 = (c == 0) ? 0u : s.split;
            const uint32_t l1 = (c == 0) ? s.split : s.cfg.num_layers;
            for (uint32_t l = l0; l < l1; ++l) {
                const auto& sc = src.lc[l];
                const auto& dc = dst.lc[l];
                if (s.cfg.is_swa[l]) {
                    s.rt[c]->copy_sync(sc.kv_cache,  dc.kv_cache,  2048ull * 576ull * 2ull);
                    s.rt[c]->copy_sync(sc.kv_c_fast, dc.kv_c_fast, 2048ull * 512ull * 2ull);
                } else {
                    s.rt[c]->copy_sync(sc.kv_cache, dc.kv_cache, uint64_t(prefix_len) * 576ull * 2ull);
                    s.rt[c]->copy_sync(sc.kv_c_fast, dc.kv_c_fast, uint64_t(std::min(prefix_len, 2048u)) * 512ull * 2ull);
                    if (g_cnt > 0u) s.rt[c]->copy_sync(sc.idx_k_cache, dc.idx_k_cache, uint64_t(g_cnt) * 128ull * 2ull);
                    if (exact_end) {
                        s.rt[c]->copy_sync(sc.idx_tail_tk, dc.idx_tail_tk, 4ull * 128ull * 2ull);
                        s.rt[c]->copy_sync(sc.idx_tail_cs, dc.idx_tail_cs, 2ull * 64ull * 4ull);
                        if (sc.dfly_sel != 0) {
                            s.rt[c]->copy_sync(sc.dfly_sel + uint64_t(df_row) * 2048ull * 4ull,
                                               dc.dfly_sel, 2048ull * 4ull);
                        }
                    } else {
                        s.rt[c]->zero_hbm_sync(dc.idx_tail_tk, 4ull * 128ull * 2ull);
                        s.rt[c]->zero_hbm_sync(dc.idx_tail_cs, 2ull * 64ull * 4ull);
                    }
                }
            }
            if (c == 1 && exact_end && src.h_fin_saved != 0 && dst.h_fin_saved != 0) {
                s.rt[1]->copy_sync(src.h_fin_saved + uint64_t(df_row) * 3072ull * 2ull,
                                   dst.h_fin_saved, 3072ull * 2ull);
            }
        } catch (...) {
            *ep = std::current_exception();
        }
    };
    std::thread t0(copy_card, 0, &ep0), t1(copy_card, 1, &ep1);
    t0.join();
    t1.join();
    if (ep0) std::rethrow_exception(ep0);
    if (ep1) std::rethrow_exception(ep1);

    dst.pos = prefix_len;
    dst.last_dfly_row = 0u;
    dst.has_pending_verify = false;
    dst.pending_c0_rollback = false;
    dst.tok_history.assign(src.tok_history.begin(), src.tok_history.begin() + long(prefix_len));
    {
        std::vector<Hy4SlotMediaSpan> kept;
        for (const auto& sp : src.media_spans) {
            if (sp.tok_start + sp.tok_len() <= prefix_len) {
                Hy4SlotMediaSpan cp = sp;
                cp.emb_bf16.reset();
                kept.push_back(std::move(cp));
            }
        }
        set_slot_media(dst_slot, std::move(kept));
    }
    if (dst_slot == s.active_slot) {
        s.sync_active_slot_to_legacy();
        s.tok_history = dst.tok_history;
    }
    return true;
}

Hy4PreparedMb Hy4Flash::prepare_microbatch(int io_slot, std::vector<Hy4MbSlice> slices,
                                           Hy4MbHeadMode head_mode, std::span<const float> slice_inv_t) {
    auto& s = *impl_;
    if (slices.empty()) throw std::invalid_argument("hy4: empty microbatch");
    Hy4PreparedMb mb;
    mb.io_slot = ((io_slot % 3) + 3) % 3;
    mb.head_mode = head_mode;

    // Pack verify/decode slices FIRST at [0 .. T_head-1], prefill slices AFTER at [T_head .. T_valid-1]!
    std::vector<size_t> order;
    order.reserve(slices.size());
    for (size_t i = 0; i < slices.size(); ++i) if (slices[i].is_verify) order.push_back(i);
    for (size_t i = 0; i < slices.size(); ++i) if (!slices[i].is_verify) order.push_back(i);

    mb.slices.reserve(slices.size());
    mb.slice_inv_t.reserve(slices.size());
    uint32_t cur_off = 0u;
    uint32_t t_head = 0u;
    for (size_t idx : order) {
        auto sl = std::move(slices[idx]);
        if (sl.slot >= s.num_slots) throw std::out_of_range("hy4: mb slice slot out of range");
        if (sl.tokens.empty()) throw std::invalid_argument("hy4: mb empty slice");
        auto& st = s.slots[sl.slot];
        sl.start_pos = (sl.explicit_pos != 0xFFFFFFFFu) ? sl.explicit_pos : st.pos;
        const uint32_t n_tok = uint32_t(sl.tokens.size());
        if (sl.start_pos + n_tok > s.cap) {
            throw std::runtime_error("hy4: mb slot " + std::to_string(sl.slot) + " pos " +
                                     std::to_string(sl.start_pos + n_tok) + " exceeds cap " + std::to_string(s.cap));
        }
        sl.t_off = cur_off;
        if (sl.is_verify) {
            // Reserve aligned QT rows (1, 4, or 8) for each verify slice so tile attention never reads across slices!
            const uint32_t qt = (n_tok == 1u) ? 1u : ((n_tok <= 4u) ? 4u : 8u);
            cur_off += qt;
            t_head = cur_off;
            st.pending_verify_anchor = sl.start_pos;
            st.pending_verify_n = n_tok;
            st.has_pending_verify = true;
        } else {
            cur_off += n_tok;
        }
        // Append tokens to slot.tok_history on main thread BEFORE spawning Card 0 / Card 1 threads!
        if (st.tok_history.size() < sl.start_pos + n_tok) {
            if (st.tok_history.size() > sl.start_pos) st.tok_history.resize(sl.start_pos);
            st.tok_history.insert(st.tok_history.end(), sl.tokens.begin(), sl.tokens.end());
        }
        if (sl.slot == s.active_slot) s.tok_history = st.tok_history;
        mb.slices.push_back(std::move(sl));
        const float it = (idx < slice_inv_t.size()) ? slice_inv_t[idx] : 1.0f;
        mb.slice_inv_t.push_back(it);
    }

    mb.T_valid = cur_off;
    mb.T_head = t_head;
    if (mb.slices.size() == 1u && mb.slices[0].is_verify && mb.slices[0].tokens.size() <= 8u) {
        mb.is_solo_dec = true;
        const uint32_t n = uint32_t(mb.slices[0].tokens.size());
        mb.T_pad = (n == 1u) ? 1u : ((n <= 4u) ? 4u : 8u);
        s.fill_slot_host_inputs(mb.io_slot, mb.slices[0].tokens, mb.slices[0].start_pos, mb.T_pad, mb.slices[0].slot);
    } else if (mb.slices.size() == 1u && !mb.slices[0].is_verify && mb.slices[0].tokens.size() >= 16u) {
        mb.is_solo_pf = true;
        static constexpr uint32_t kPfBkts[] = {16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
        mb.T_pad = 4096u;
        for (uint32_t b : kPfBkts) if (b >= mb.T_valid) { mb.T_pad = b; break; }
        // Pre-resize pf_plans on main thread so parallel Card 0 || Card 1 threads never race on map insertion!
        auto& v1 = s.pf_plans[mb.T_pad];
        if (v1.empty()) v1.resize(s.cfg.num_layers);
        const uint32_t ts = std::min<uint32_t>(mb.T_pad, 1024u);
        auto& v2 = s.pf_plans[ts];
        if (v2.empty()) v2.resize(s.cfg.num_layers);
        s.fill_slot_host_inputs(mb.io_slot, mb.slices[0].tokens, mb.slices[0].start_pos, mb.T_pad, mb.slices[0].slot);
    } else {
        static constexpr uint32_t kMbBkts[] = {4, 8, 16, 32, 64, 128, 256, 512, 1024};
        mb.T_pad = 1024u;
        for (uint32_t b : kMbBkts) if (b >= mb.T_valid) { mb.T_pad = b; break; }
        // Pre-resize mb_plans & pf_plans[T_pad] on main thread so Card 0 || Card 1 threads never race on map!
        auto& mv = s.mb_plans[mb.T_pad];
        if (mv.empty()) mv.resize(s.cfg.num_layers);
        auto& pv = s.pf_plans[mb.T_pad];
        if (pv.empty()) pv.resize(s.cfg.num_layers);
        s.fill_mb_host_inputs(mb);
    }
    return mb;
}

void Hy4Flash::run_microbatch_card0(const Hy4PreparedMb& mb) {
    auto& s = *impl_;
    for (const auto& sl : mb.slices) s.flush_slot_c0_rollback(sl.slot);
    if (mb.is_solo_dec)     s.run_solo_dec_card(0, mb);
    else if (mb.is_solo_pf) s.run_solo_pf_card(0, mb, false, nullptr, nullptr);
    else                    s.run_packed_mb_card(0, mb);
}

Hy4MbHeadOut Hy4Flash::run_microbatch_card1(const Hy4PreparedMb& mb) {
    auto& s = *impl_;
    const auto& S = s.scr[1];
    const uint32_t V = s.cfg.vocab;
    Hy4MbHeadOut out;
    out.argmax.resize(mb.slices.size());
    out.Z.resize(mb.slices.size());
    out.max_lg.resize(mb.slices.size());
    out.tok_lg.resize(mb.slices.size());
    out.topk.resize(mb.slices.size());
    out.logits.resize(mb.slices.size());

    if (mb.is_solo_pf) {
        int32_t am = 0;
        const bool wl = mb.slices[0].want_last_logit;
        s.run_solo_pf_card(1, mb, wl, wl ? &am : nullptr, wl ? &out.logits[0] : nullptr);
        if (wl) out.argmax[0] = {am};
        auto& st = s.slots[mb.slices[0].slot];
        st.pos = mb.slices[0].start_pos + uint32_t(mb.slices[0].tokens.size());
        st.last_dfly_row = 0u;
        if (mb.slices[0].slot == s.active_slot) s.sync_active_slot_to_legacy();
        return out;
    }

    if (mb.is_solo_dec) {
        const auto& sl = mb.slices[0];
        const uint32_t T = mb.T_pad;
        const uint32_t n_tok = uint32_t(sl.tokens.size());
        const float inv_t = mb.slice_inv_t.empty() ? 1.0f : mb.slice_inv_t[0];

        if (mb.head_mode == Hy4MbHeadMode::StochStats && T >= 4u) {
            int32_t* tin = s.sio.host_ptr<int32_t>(s.sio.sm_tok_in);
            for (uint32_t i = 0; i < T; ++i) tin[i] = (i + 1u < n_tok) ? sl.tokens[i + 1u] : 0;
            DirectPlan* pv = s.get_or_build_sm_verify_stats(T);
            pv->patch_addr(kTagAddrSmLogitsP, S.logits);
            pv->patch_addr(kTagAddrSmMaxP,    S.argmax_val);
            pv->patch_addr(kTagAddrSmTokIn,   S.sm_tok_in);
            pv->patch_srf(kTagSrfSmInvT, hy4_f32_bits(inv_t));
            const DirectMappedXfer ex_h2d[] = {{s.sio.va(1, s.sio.sm_tok_in), S.sm_tok_in, T * 4u}};
            const DirectMappedXfer ex_d2h[] = {{s.sio.va(1, s.sio.sm_stats), S.sm_out_stats, T * 64u * 4u}};
            s.run_solo_dec_card(1, mb, pv, ex_h2d, ex_d2h);
            const float* stp = s.sio.host_ptr<float>(s.sio.sm_stats);
            out.Z[0].resize(n_tok); out.max_lg[0].resize(n_tok); out.tok_lg[0].resize(n_tok);
            for (uint32_t i = 0; i < n_tok; ++i) {
                out.Z[0][i]      = stp[i * 64u + 0u];
                out.max_lg[0][i] = stp[i * 64u + 1u];
                out.tok_lg[0][i] = stp[i * 64u + 2u];
            }
        } else if (mb.head_mode == Hy4MbHeadMode::CertifiedTopK && T >= 4u) {
            const uint32_t Pn = (T == 4u) ? 6u : 3u;
            DirectPlan* ptk = s.get_or_build_tk_verify(T);
            ptk->patch_addr(kTagAddrSmLogitsP, S.logits);
            ptk->patch_addr(kTagAddrSmMaxP,    S.argmax_val);
            ptk->patch_addr(kTagAddrSmTokIn,   S.argmax_idx);
            ptk->patch_srf(kTagSrfSmInvT, hy4_f32_bits(inv_t));
            const DirectMappedXfer ex_d2h[] = {
                {s.sio.va(1, s.sio.tk_val),   S.tk_part_val,  T * Pn * 256u * 4u},
                {s.sio.va(1, s.sio.tk_idx),   S.tk_part_idx,  T * Pn * 256u * 4u},
                {s.sio.va(1, s.sio.tk_meta),  S.tk_part_meta, T * Pn * 64u * 4u},
                {s.sio.va(1, s.sio.sm_stats), S.sm_out_stats, T * 64u * 4u},
            };
            s.run_solo_dec_card(1, mb, ptk, {}, ex_d2h);
            const float* vp   = s.sio.host_ptr<float>(s.sio.tk_val);
            const int32_t* ip = s.sio.host_ptr<int32_t>(s.sio.tk_idx);
            const float* mp   = s.sio.host_ptr<float>(s.sio.tk_meta);
            const float* sp   = s.sio.host_ptr<float>(s.sio.sm_stats);
            const uint32_t nc = Pn * 256u;
            out.topk[0].resize(n_tok);
            for (uint32_t r = 0; r < n_tok; ++r) {
                auto& tk = out.topk[0][r];
                tk.vals.assign(vp + size_t(r) * nc, vp + size_t(r + 1u) * nc);
                tk.idxs.assign(ip + size_t(r) * nc, ip + size_t(r + 1u) * nc);
                float m5 = -3.402823466e+38f, m1 = -3.402823466e+38f;
                for (uint32_t p = 0; p < Pn; ++p) {
                    m5 = std::max(m5, mp[(r * Pn + p) * 64u + 0u]);
                    m1 = std::max(m1, mp[(r * Pn + p) * 64u + 1u]);
                }
                tk.max_m5 = m5; tk.max_m1 = m1; tk.Z = sp[r * 64u + 0u];
            }
        } else {
            s.run_solo_dec_card(1, mb);
            if (mb.head_mode == Hy4MbHeadMode::FullLogits) {
                out.logits[0].assign(s.sio.host_ptr<float>(s.sio.out_logits),
                                     s.sio.host_ptr<float>(s.sio.out_logits) + size_t(n_tok) * V);
            }
        }

        const int32_t* ap = s.sio.host_ptr<int32_t>(s.sio.out_argmax_i);
        out.argmax[0].assign(ap, ap + n_tok);
        auto& st = s.slots[sl.slot];
        st.pos = sl.start_pos + n_tok;
        if (sl.slot == s.active_slot) s.sync_active_slot_to_legacy();
        return out;
    }

    // Packed multi-slice microbatch (C>=4 batched verify AND/OR Mixed Prefill+Decode!)
    s.run_packed_mb_card(1, mb);

    // 1. Run Head for ALL verify slices packed at [0 .. mb.T_head - 1] (<= 32 rows, in <= 2 head_t16 chunks!)
    if (mb.T_head > 0u) {
        uint32_t row_off = 0u;
        while (row_off < mb.T_head) {
            const uint32_t rem = mb.T_head - row_off;
            const uint32_t hT = (rem == 1u) ? 1u : ((rem <= 4u) ? 4u : ((rem <= 8u) ? 8u : 16u));
            DirectPlan* head = s.get_or_build_head(hT);
            head->patch_addr(kTagAddrKvCache,      S.x_cur      + uint64_t(row_off) * 12288ull * 2ull);
            head->patch_addr(kTagAddrHFinOut,      S.h_fin      + uint64_t(row_off) * 3072ull * 2ull);
            head->patch_addr(kTagAddrLogitsOut,    S.logits     + uint64_t(row_off) * uint64_t(V) * 4ull);
            head->patch_addr(kTagAddrArgmaxIdxOut, S.argmax_idx + uint64_t(row_off) * 4ull);
            head->patch_addr(kTagAddrArgmaxValOut, S.argmax_val + uint64_t(row_off) * 4ull);
            std::vector<DirectMappedXfer> d2h;
            d2h.push_back({s.sio.va(1, s.sio.out_argmax_i) + uint64_t(row_off) * 4ull,
                           S.argmax_idx + uint64_t(row_off) * 4ull, hT * 4u});
            d2h.push_back({s.sio.va(1, s.sio.out_argmax_v) + uint64_t(row_off) * 4ull,
                           S.argmax_val + uint64_t(row_off) * 4ull, hT * 4u});
            if (mb.head_mode == Hy4MbHeadMode::FullLogits) {
                d2h.push_back({s.sio.va(1, s.sio.out_logits) + uint64_t(row_off) * uint64_t(V) * 4ull,
                               S.logits + uint64_t(row_off) * uint64_t(V) * 4ull, hT * V * 4u});
            }
            DirectPlan* one[] = {head};
            s.rt[1]->run_chain_mapped_io(one, {}, d2h);
            row_off += hT;
        }

        // Copy each verify slice's h_fin -> slot.h_fin_saved + populate argmax/logits + optional on-device StochStats/TopK!
        const int32_t* ap = s.sio.host_ptr<int32_t>(s.sio.out_argmax_i);
        // Check if all verify slices share one inv_t for 1-shot StochStats / TopK!
        bool uniform_inv_t = true;
        float first_inv_t = -1.0f;
        for (size_t i = 0; i < mb.slices.size(); ++i) {
            if (!mb.slices[i].is_verify) continue;
            if (first_inv_t < 0.0f) first_inv_t = mb.slice_inv_t[i];
            else if (std::fabs(mb.slice_inv_t[i] - first_inv_t) > 1e-6f) uniform_inv_t = false;
        }

        if (mb.head_mode == Hy4MbHeadMode::StochStats) {
            if (uniform_inv_t && mb.T_head >= 4u) {
                int32_t* tin = s.sio.host_ptr<int32_t>(s.sio.sm_tok_in);
                std::memset(tin, 0, 32u * 4u);
                for (const auto& sl : mb.slices) {
                    if (!sl.is_verify) continue;
                    for (uint32_t j = 0; j + 1u < uint32_t(sl.tokens.size()); ++j)
                        tin[sl.t_off + j] = sl.tokens[j + 1u];
                }
                uint32_t ro = 0u;
                while (ro < mb.T_head) {
                    const uint32_t rem = mb.T_head - ro;
                    const uint32_t sT = (rem <= 4u) ? 4u : ((rem <= 8u) ? 8u : 16u);
                    DirectPlan* pv = s.get_or_build_sm_verify_stats(sT);
                    pv->patch_addr(kTagAddrSmLogitsP, S.logits     + uint64_t(ro) * uint64_t(V) * 4ull);
                    pv->patch_addr(kTagAddrSmMaxP,    S.argmax_val + uint64_t(ro) * 4ull);
                    pv->patch_addr(kTagAddrSmTokIn,   S.sm_tok_in);
                    pv->patch_srf(kTagSrfSmInvT, hy4_f32_bits(first_inv_t));
                    const DirectMappedXfer h2d_st[] = {{s.sio.va(1, s.sio.sm_tok_in) + uint64_t(ro) * 4ull, S.sm_tok_in, sT * 4u}};
                    const DirectMappedXfer d2h_st[] = {{s.sio.va(1, s.sio.sm_stats) + uint64_t(ro) * 64ull * 4ull, S.sm_out_stats, sT * 64u * 4u}};
                    DirectPlan* one[] = {pv};
                    s.rt[1]->run_chain_mapped_io(one, h2d_st, d2h_st);
                    ro += sT;
                }
                const float* stp = s.sio.host_ptr<float>(s.sio.sm_stats);
                for (size_t i = 0; i < mb.slices.size(); ++i) {
                    const auto& sl = mb.slices[i];
                    if (!sl.is_verify) continue;
                    const uint32_t n_tok = uint32_t(sl.tokens.size());
                    out.Z[i].resize(n_tok); out.max_lg[i].resize(n_tok); out.tok_lg[i].resize(n_tok);
                    for (uint32_t j = 0; j < n_tok; ++j) {
                        const uint32_t r = sl.t_off + j;
                        out.Z[i][j]      = stp[r * 64u + 0u];
                        out.max_lg[i][j] = stp[r * 64u + 1u];
                        out.tok_lg[i][j] = stp[r * 64u + 2u];
                    }
                }
            } else {
                // Per-slice inv_t (handles heterogeneous temperatures cleanly with 0 logit D2H!)
                for (size_t i = 0; i < mb.slices.size(); ++i) {
                    const auto& sl = mb.slices[i];
                    if (!sl.is_verify) continue;
                    const uint32_t n_tok = uint32_t(sl.tokens.size());
                    const uint32_t sT = (n_tok <= 4u) ? 4u : 8u;
                    int32_t* tin = s.sio.host_ptr<int32_t>(s.sio.sm_tok_in);
                    for (uint32_t j = 0; j < sT; ++j) tin[j] = (j + 1u < n_tok) ? sl.tokens[j + 1u] : 0;
                    DirectPlan* pv = s.get_or_build_sm_verify_stats(sT);
                    pv->patch_addr(kTagAddrSmLogitsP, S.logits     + uint64_t(sl.t_off) * uint64_t(V) * 4ull);
                    pv->patch_addr(kTagAddrSmMaxP,    S.argmax_val + uint64_t(sl.t_off) * 4ull);
                    pv->patch_addr(kTagAddrSmTokIn,   S.sm_tok_in);
                    pv->patch_srf(kTagSrfSmInvT, hy4_f32_bits(mb.slice_inv_t[i]));
                    const DirectMappedXfer h2d_st[] = {{s.sio.va(1, s.sio.sm_tok_in), S.sm_tok_in, sT * 4u}};
                    const DirectMappedXfer d2h_st[] = {{s.sio.va(1, s.sio.sm_stats), S.sm_out_stats, sT * 64u * 4u}};
                    DirectPlan* one[] = {pv};
                    s.rt[1]->run_chain_mapped_io(one, h2d_st, d2h_st);
                    const float* stp = s.sio.host_ptr<float>(s.sio.sm_stats);
                    out.Z[i].resize(n_tok); out.max_lg[i].resize(n_tok); out.tok_lg[i].resize(n_tok);
                    for (uint32_t j = 0; j < n_tok; ++j) {
                        out.Z[i][j]      = stp[j * 64u + 0u];
                        out.max_lg[i][j] = stp[j * 64u + 1u];
                        out.tok_lg[i][j] = stp[j * 64u + 2u];
                    }
                }
            }
        } else if (mb.head_mode == Hy4MbHeadMode::CertifiedTopK) {
            for (size_t i = 0; i < mb.slices.size(); ++i) {
                const auto& sl = mb.slices[i];
                if (!sl.is_verify) continue;
                const uint32_t n_tok = uint32_t(sl.tokens.size());
                const uint32_t sT = (n_tok <= 4u) ? 4u : 8u;
                const uint32_t Pn = (sT == 4u) ? 6u : 3u;
                DirectPlan* ptk = s.get_or_build_tk_verify(sT);
                ptk->patch_addr(kTagAddrSmLogitsP, S.logits     + uint64_t(sl.t_off) * uint64_t(V) * 4ull);
                ptk->patch_addr(kTagAddrSmMaxP,    S.argmax_val + uint64_t(sl.t_off) * 4ull);
                ptk->patch_addr(kTagAddrSmTokIn,   S.argmax_idx + uint64_t(sl.t_off) * 4ull);
                ptk->patch_srf(kTagSrfSmInvT, hy4_f32_bits(mb.slice_inv_t[i]));
                const DirectMappedXfer d2h_tk[] = {
                    {s.sio.va(1, s.sio.tk_val),   S.tk_part_val,  sT * Pn * 256u * 4u},
                    {s.sio.va(1, s.sio.tk_idx),   S.tk_part_idx,  sT * Pn * 256u * 4u},
                    {s.sio.va(1, s.sio.tk_meta),  S.tk_part_meta, sT * Pn * 64u * 4u},
                    {s.sio.va(1, s.sio.sm_stats), S.sm_out_stats, sT * 64u * 4u},
                };
                DirectPlan* one[] = {ptk};
                s.rt[1]->run_chain_mapped_io(one, {}, d2h_tk);
                const float* vp   = s.sio.host_ptr<float>(s.sio.tk_val);
                const int32_t* ip = s.sio.host_ptr<int32_t>(s.sio.tk_idx);
                const float* mp   = s.sio.host_ptr<float>(s.sio.tk_meta);
                const float* sp   = s.sio.host_ptr<float>(s.sio.sm_stats);
                const uint32_t nc = Pn * 256u;
                out.topk[i].resize(n_tok);
                for (uint32_t r = 0; r < n_tok; ++r) {
                    auto& tk = out.topk[i][r];
                    tk.vals.assign(vp + size_t(r) * nc, vp + size_t(r + 1u) * nc);
                    tk.idxs.assign(ip + size_t(r) * nc, ip + size_t(r + 1u) * nc);
                    float m5 = -3.402823466e+38f, m1 = -3.402823466e+38f;
                    for (uint32_t p = 0; p < Pn; ++p) {
                        m5 = std::max(m5, mp[(r * Pn + p) * 64u + 0u]);
                        m1 = std::max(m1, mp[(r * Pn + p) * 64u + 1u]);
                    }
                    tk.max_m5 = m5; tk.max_m1 = m1; tk.Z = sp[r * 64u + 0u];
                }
            }
        }

        for (size_t i = 0; i < mb.slices.size(); ++i) {
            const auto& sl = mb.slices[i];
            if (!sl.is_verify) continue;
            const uint32_t n_tok = uint32_t(sl.tokens.size());
            out.argmax[i].assign(ap + sl.t_off, ap + sl.t_off + n_tok);
            if (mb.head_mode == Hy4MbHeadMode::FullLogits) {
                const float* lp = s.sio.host_ptr<float>(s.sio.out_logits) + size_t(sl.t_off) * V;
                out.logits[i].assign(lp, lp + size_t(n_tok) * V);
            }
            auto& st = s.slots[sl.slot];
            if (st.h_fin_saved != 0) {
                s.rt[1]->copy_sync(S.h_fin + uint64_t(sl.t_off) * 3072ull * 2ull,
                                   st.h_fin_saved, uint64_t(n_tok) * 3072ull * 2ull);
            }
            st.pos = sl.start_pos + n_tok;
            if (sl.slot == s.active_slot) s.sync_active_slot_to_legacy();
        }
    }

    // 2. Run Head(1) for any finished prefill slice(s) (want_last_logit) -> writes directly into slot.h_fin_saved[0]!
    for (size_t i = 0; i < mb.slices.size(); ++i) {
        const auto& sl = mb.slices[i];
        if (sl.is_verify) continue;
        const uint32_t n_tok = uint32_t(sl.tokens.size());
        auto& st = s.slots[sl.slot];
        if (sl.want_last_logit) {
            const uint32_t last_row = sl.t_off + n_tok - 1u;
            DirectPlan* h1 = s.get_or_build_head(1u);
            h1->patch_addr(kTagAddrKvCache,      S.x_cur + uint64_t(last_row) * 12288ull * 2ull);
            h1->patch_addr(kTagAddrHFinOut,      st.h_fin_saved ? st.h_fin_saved : S.h_fin);
            h1->patch_addr(kTagAddrLogitsOut,    S.logits + 32ull * uint64_t(V) * 4ull);
            h1->patch_addr(kTagAddrArgmaxIdxOut, S.argmax_idx + 32ull * 4ull);
            h1->patch_addr(kTagAddrArgmaxValOut, S.argmax_val + 32ull * 4ull);
            const DirectMappedXfer d2h[] = {
                {s.sio.va(1, s.sio.out_argmax_i) + 32ull * 4ull, S.argmax_idx + 32ull * 4ull, 4u},
                {s.sio.va(1, s.sio.out_logits) + 32ull * uint64_t(V) * 4ull, S.logits + 32ull * uint64_t(V) * 4ull, V * 4u},
            };
            DirectPlan* one[] = {h1};
            s.rt[1]->run_chain_mapped_io(one, {}, d2h);
            out.argmax[i] = {s.sio.host_ptr<int32_t>(s.sio.out_argmax_i)[32]};
            const float* lp = s.sio.host_ptr<float>(s.sio.out_logits) + 32ull * V;
            out.logits[i].assign(lp, lp + V);
        }
        st.pos = sl.start_pos + n_tok;
        st.last_dfly_row = 0u;
        if (sl.slot == s.active_slot) s.sync_active_slot_to_legacy();
    }

    return out;
}

void Hy4Flash::commit_verify_slot_c1(uint32_t slot, uint32_t n_keep) {
    auto& s = *impl_;
    if (slot >= s.num_slots) throw std::out_of_range("hy4: slot out of range");
    auto& sl = s.slots[slot];
    if (!sl.has_pending_verify) return;
    sl.has_pending_verify = false;
    if (n_keep < 1u || n_keep > sl.pending_verify_n) {
        throw std::invalid_argument("hy4: commit_verify_slot_c1 n_keep out of range");
    }
    const uint32_t anchor = sl.pending_verify_anchor;
    const uint32_t new_pos = anchor + n_keep;
    sl.pos = new_pos;
    sl.last_dfly_row = n_keep - 1u;
    sl.tok_history.resize(new_pos);
    if (slot == s.active_slot) {
        s.sync_active_slot_to_legacy();
        s.tok_history.resize(new_pos);
    }

    if (n_keep == sl.pending_verify_n) return;
    const uint32_t new_rem = new_pos & 3u;
    if (new_rem == 0u) return;

    const uint32_t g_start = new_pos & ~3u;
    const uint32_t anchor_g_start = anchor & ~3u;
    const uint32_t stream_off = g_start - anchor_g_start;

    // Defer Card-0 rollback until this slot's next Card-0 pass (ZERO cross-card lock/wait during 2-MB PP-2!)
    sl.pending_c0_rollback = true;
    sl.c0_rb_stream_off = stream_off;
    sl.c0_rb_new_rem = new_rem;
    sl.c0_rb_g_start = g_start;

    // Restore Card-1 Sparse layers on-device immediately on Card-1 thread (1 tiny 512B H2D + 1 TPC plan, 0 D2H!)
    s.run_idx_rollback_card(1, sl, stream_off, new_rem, g_start);
}

void Hy4Flash::set_capacity(uint32_t capacity) {
    auto& s = *impl_;
    if (capacity <= s.cap) return;
    if (s.pos > 0) {
        // Save and restore existing state cleanly
        std::vector<uint8_t> snap(state_bytes(s.pos));
        save_state_host(snap.data());
        const uint32_t saved_pos = s.pos;
        s.allocate_kv_and_gsc(capacity);
        load_state_host(snap.data(), saved_pos);
    } else {
        s.allocate_kv_and_gsc(capacity);
    }
}

size_t Hy4Flash::forward_prefill_yieldable(std::span<const int32_t> tokens, bool want_logits,
                                           std::vector<float>* out_logits,
                                           const std::function<bool()>& should_yield) {
    if (tokens.empty()) return 0u;
    auto& s = *impl_;
    const uint32_t need = s.pos + uint32_t(tokens.size());
    if (need > s.cap) {
        uint32_t new_cap = s.cap;
        while (new_cap < need) new_cap = std::min(s.max_ctx, new_cap * 2u);
        set_capacity(new_cap);
    }
    const auto t0 = std::chrono::steady_clock::now();
    int32_t dummy = 0;
    size_t processed = 0u;
    if (tokens.size() <= 8u) {
        s.run_decode_step(tokens, want_logits, &dummy, want_logits ? out_logits : nullptr);
        processed = tokens.size();
    } else {
        s.run_prefill_pipeline(tokens, want_logits, &dummy, want_logits ? out_logits : nullptr,
                               &should_yield, &processed);
    }
    s.last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return processed;
}

std::vector<float> Hy4Flash::forward(std::span<const int32_t> tokens, bool want_logits) {
    if (tokens.empty()) return {};
    auto& s = *impl_;
    const uint32_t need = s.pos + uint32_t(tokens.size());
    if (need > s.cap) {
        uint32_t new_cap = s.cap;
        while (new_cap < need) new_cap = std::min(s.max_ctx, new_cap * 2u);
        set_capacity(new_cap);
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> logits;
    int32_t dummy = 0;
    if (tokens.size() <= 8u) {
        s.run_decode_step(tokens, want_logits, &dummy, want_logits ? &logits : nullptr);
    } else {
        s.run_prefill_pipeline(tokens, want_logits, &dummy, want_logits ? &logits : nullptr);
    }
    s.last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return logits;
}

int32_t Hy4Flash::forward_argmax(std::span<const int32_t> tokens) {
    if (tokens.empty()) return -1;
    auto& s = *impl_;
    const uint32_t need = s.pos + uint32_t(tokens.size());
    if (need > s.cap) {
        uint32_t new_cap = s.cap;
        while (new_cap < need) new_cap = std::min(s.max_ctx, new_cap * 2u);
        set_capacity(new_cap);
    }
    const auto t0 = std::chrono::steady_clock::now();
    int32_t best = -1;
    if (tokens.size() <= 8u) {
        s.run_decode_step(tokens, false, &best, nullptr);
    } else {
        s.run_prefill_pipeline(tokens, false, &best, nullptr);
    }
    s.last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return best;
}

std::array<int32_t, 7> Hy4Flash::dfly_draft(int32_t anchor_tok, uint32_t source_row,
                                            std::array<float, 7>* conf_probs,
                                            std::vector<float>* draft_logits_out,
                                            const std::function<int32_t(int, const float*)>& sample_step,
                                            float conf_early_stop,
                                            uint32_t* out_k_draft) {
    auto& s = *impl_;
    if (!s.dfw.loaded) throw std::runtime_error("hy4: DFly2.1 weights not loaded on Card 1");
    const uint32_t anchor = s.pos;
    if (anchor == 0) throw std::runtime_error("hy4: dfly_draft requires pos >= 1");
    if (source_row == 0xFFFFFFFFu) source_row = s.last_dfly_row;

    const uint32_t is_sparse = (anchor > 2048u) ? 1u : 0u;
    uint32_t s_idx = 4u;  // 2176
    if (!is_sparse) {
        const uint32_t need_s = anchor + 7u;
        if (need_s <= 256u)       s_idx = 0u;
        else if (need_s <= 512u)  s_idx = 1u;
        else if (need_s <= 1024u) s_idx = 2u;
        else if (need_s <= 2048u) s_idx = 3u;
        else                      s_idx = 4u;
    }

    // 1. Prepare 7-token embeddings [anchor_tok, MASK x 6] + positions [anchor..anchor+6] + Sparse M-RoPE
    uint16_t* emb_dst = s.sio.host_ptr<uint16_t>(s.sio.dfly_emb);
    int32_t* pos_dst = s.sio.host_ptr<int32_t>(s.sio.dfly_pos);
    float* chi = s.sio.host_ptr<float>(s.sio.dfly_cos_hi);
    float* shi = s.sio.host_ptr<float>(s.sio.dfly_sin_hi);
    float* clo = s.sio.host_ptr<float>(s.sio.dfly_cos_lo);
    float* slo = s.sio.host_ptr<float>(s.sio.dfly_sin_lo);

    const uint32_t V = s.cfg.vocab;
    const int32_t a_clamped = std::clamp<int32_t>(anchor_tok, 0, int32_t(V) - 1);
    const int32_t m_clamped = std::clamp<int32_t>(s.cfg.dfly_mask_token_id, 0, int32_t(V) - 1);
    std::memcpy(emb_dst, s.embed_bf16.data() + size_t(a_clamped) * 3072u, 3072u * 2u);
    const uint16_t* mask_emb = s.embed_bf16.data() + size_t(m_clamped) * 3072u;
    for (uint32_t i = 1; i < 7u; ++i) {
        std::memcpy(emb_dst + size_t(i) * 3072u, mask_emb, 3072u * 2u);
    }
    for (uint32_t i = 0; i < 7u; ++i) {
        const uint32_t p = anchor + i;
        pos_dst[i] = int32_t(p);
        int32_t pt = 0, ph = 0, pw = 0;
        s.slots[s.active_slot].resolve_mrope_and_emb(p, pt, ph, pw);
        const double pd = double(pt);
        float* cp_hi = chi + i * 64u; float* sp_hi = shi + i * 64u;
        float* cp_lo = clo + i * 64u; float* sp_lo = slo + i * 64u;
        for (int k = 0; k < 32; ++k) {
            const double ap = pd * s.inv_freq_sp[k];
            const float cp = float(std::cos(ap)), sp = float(std::sin(ap));
            cp_hi[k] = 1.0f; sp_hi[k] = 0.0f;
            cp_hi[32 + k] = cp; sp_hi[32 + k] = sp;
            cp_lo[k] = cp; sp_lo[k] = sp;
            cp_lo[32 + k] = 1.0f; sp_lo[32 + k] = 0.0f;
        }
    }

    // 2. Run DFly backbone (fuse + 5 layers + df7_lmhead) in ONE single Card-1 hardware chain!
    const auto& S = s.scr[1];
    const auto& act_sl = s.slots[s.active_slot];
    DirectPlan* pfuse = s.get_or_build_dfly_fuse();
    const uint64_t h_src = act_sl.h_fin_saved ? act_sl.h_fin_saved : S.h_fin;
    pfuse->patch_addr(kTagAddrDflyTargetH, h_src + uint64_t(source_row) * 3072ull * 2ull);
    std::vector<DirectPlan*> chain;
    chain.reserve(7);
    chain.push_back(pfuse);
    for (uint32_t dl = 0; dl < 5u; ++dl) {
        const uint32_t tgt_l = s.cfg.dfly_target_kv_layers[dl];
        const auto& tlc = act_sl.lc[tgt_l];
        DirectPlan* pl = s.get_or_build_dfly_layer(dl, s_idx);
        pl->patch_addr(kTagAddrKvCache, tlc.kv_cache);
        pl->patch_addr(kTagAddrDflyTargetSel, tlc.dfly_sel ? tlc.dfly_sel : S.idx_sel);
        pl->patch_srf(kTagSrfDflyAnchor, anchor);
        pl->patch_srf(kTagSrfDflySrcRow, source_row);
        pl->patch_srf(kTagSrfDflyIsSparse, is_sparse);
        chain.push_back(pl);
    }
    chain.push_back(s.get_or_build_dfly_lmhead());

    const bool need_lg = (draft_logits_out != nullptr) || bool(sample_step);
    const bool want_conf = (conf_probs != nullptr) || (conf_early_stop > 0.0f);
    if (draft_logits_out) draft_logits_out->resize(7u * size_t(V));

    // Fast 1-to-2 submit chained greedy DFly2.1 using on-device Card-1 embed_c1 (8 round-trips -> 1 or 2!)
    if (!need_lg && s.hw.embed_c1 != 0) {
        uint16_t* prev_dst = s.sio.host_ptr<uint16_t>(s.sio.dfly_prev);
        std::memcpy(prev_dst, s.embed_bf16.data() + size_t(a_clamped) * 3072u, 3072u * 2u);
        const uint32_t first_n = (conf_early_stop > 0.0f) ? 3u : 7u;
        chain.reserve(7u + 2u * first_n);
        for (uint32_t step = 0; step < first_n; ++step) {
            if (step > 0u) chain.push_back(s.get_or_build_dfly_emb_step(false, step - 1u));
            DirectPlan* plci = s.get_or_build_dfly_lc_step_i(step);
            plci->patch_srf(kTagSrfDflyWriteDst, 0u);
            plci->patch_addr(kTagAddrDflyCorrDst, S.dfly_corr_lg);
            chain.push_back(plci);
        }
        const DirectMappedXfer h2d_all[] = {
            {s.sio.va(1, s.sio.dfly_emb),    S.dfly_x,    7u * 3072u * 2u},
            {s.sio.va(1, s.sio.dfly_prev),   S.dfly_prev, 3072u * 2u},
            {s.sio.va(1, s.sio.dfly_pos),    S.pos,       7u * 4u},
            {s.sio.va(1, s.sio.dfly_cos_hi), S.cos_hi_sp, 7u * 64u * 4u},
            {s.sio.va(1, s.sio.dfly_sin_hi), S.sin_hi_sp, 7u * 64u * 4u},
            {s.sio.va(1, s.sio.dfly_cos_lo), S.cos_lo_sp, 7u * 64u * 4u},
            {s.sio.va(1, s.sio.dfly_sin_lo), S.sin_lo_sp, 7u * 64u * 4u},
        };
        std::vector<DirectMappedXfer> d2h1;
        d2h1.push_back({s.sio.va(1, s.sio.out_argmax_i), S.argmax_idx, first_n * 4u});
        if (want_conf) d2h1.push_back({s.sio.va(1, s.sio.dfly_conf), S.dfly_conf, first_n * 4u});
        s.rt[1]->run_chain_mapped_io(chain, h2d_all, d2h1);

        std::array<int32_t, 7> out_draft{};
        uint32_t n_draft = 0;
        float cum_p = 1.0f;
        bool stopped = false;
        const int32_t* am_p = s.sio.host_ptr<int32_t>(s.sio.out_argmax_i);
        const float* cf_p   = s.sio.host_ptr<float>(s.sio.dfly_conf);
        for (uint32_t step = 0; step < first_n; ++step) {
            out_draft[step] = am_p[step];
            n_draft = step + 1u;
            if (want_conf) {
                const float cprob = 1.0f / (1.0f + std::exp(-cf_p[step]));
                if (conf_probs) (*conf_probs)[step] = cprob;
                cum_p *= cprob;
                if (conf_early_stop > 0.0f) {
                    if (step == 0u && cprob < conf_early_stop * 0.35f) { stopped = true; break; }
                    if (step == 1u && cum_p < conf_early_stop * 0.45f) { stopped = true; break; }
                    if (step == 2u && cum_p < conf_early_stop)         { stopped = true; break; }
                }
            }
        }
        if (!stopped && first_n < 7u) {
            std::vector<DirectPlan*> chain2;
            chain2.reserve(8);
            for (uint32_t step = first_n; step < 7u; ++step) {
                chain2.push_back(s.get_or_build_dfly_emb_step(false, step - 1u));
                DirectPlan* plci = s.get_or_build_dfly_lc_step_i(step);
                plci->patch_srf(kTagSrfDflyWriteDst, 0u);
                plci->patch_addr(kTagAddrDflyCorrDst, S.dfly_corr_lg);
                chain2.push_back(plci);
            }
            std::vector<DirectMappedXfer> d2h2;
            d2h2.push_back({s.sio.va(1, s.sio.out_argmax_i), S.argmax_idx, 7u * 4u});
            if (want_conf) d2h2.push_back({s.sio.va(1, s.sio.dfly_conf), S.dfly_conf, 7u * 4u});
            s.rt[1]->run_chain_mapped_io(chain2, {}, d2h2);
            for (uint32_t step = first_n; step < 7u; ++step) {
                out_draft[step] = am_p[step];
                n_draft = step + 1u;
                if (want_conf) {
                    const float cprob = 1.0f / (1.0f + std::exp(-cf_p[step]));
                    if (conf_probs) (*conf_probs)[step] = cprob;
                    cum_p *= cprob;
                    if (conf_early_stop > 0.0f && cum_p < conf_early_stop * 0.40f) break;
                }
            }
        }
        if (out_k_draft) *out_k_draft = n_draft;
        return out_draft;
    }

    const DirectMappedXfer h2d_bb[] = {
        {s.sio.va(1, s.sio.dfly_emb),    S.dfly_x,    7u * 3072u * 2u},
        {s.sio.va(1, s.sio.dfly_pos),    S.pos,       7u * 4u},
        {s.sio.va(1, s.sio.dfly_cos_hi), S.cos_hi_sp, 7u * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_sin_hi), S.sin_hi_sp, 7u * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_cos_lo), S.cos_lo_sp, 7u * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_sin_lo), S.sin_lo_sp, 7u * 64u * 4u},
    };
    s.rt[1]->run_chain_mapped_io(chain, h2d_bb, {});

    // 3. Fallback step-by-step LC when full logits / custom host sampler is requested
    DirectPlan* plc = s.get_or_build_dfly_lc_step();
    plc->patch_srf(kTagSrfDflyWriteDst, need_lg ? 1u : 0u);
    plc->patch_addr(kTagAddrDflyCorrDst, S.dfly_corr_lg);
    DirectPlan* lc_one[] = {plc};
    uint16_t* prev_dst = s.sio.host_ptr<uint16_t>(s.sio.dfly_prev);
    int32_t prev_tok = anchor_tok;
    std::array<int32_t, 7> out_draft{};
    uint32_t n_draft = 0;
    float cum_p = 1.0f;

    for (uint32_t step = 0; step < 7u; ++step) {
        const int32_t pc = std::clamp<int32_t>(prev_tok, 0, int32_t(V) - 1);
        std::memcpy(prev_dst, s.embed_bf16.data() + size_t(pc) * 3072u, 3072u * 2u);

        plc->patch_srf(kTagSrfDflyStep, step);
        plc->patch_addr(kTagAddrDflySlotH, S.dfly_h + uint64_t(step) * 3072ull * 2ull);
        plc->patch_addr(kTagAddrDflyBaseLg, S.dfly_base_lg + uint64_t(step) * uint64_t(V) * 4ull);

        const DirectMappedXfer h2d_st[] = {{s.sio.va(1, s.sio.dfly_prev), S.dfly_prev, 3072u * 2u}};
        std::vector<DirectMappedXfer> d2h_st;
        d2h_st.push_back({s.sio.va(1, s.sio.out_argmax_i), S.argmax_idx, 4u});
        if (want_conf) d2h_st.push_back({s.sio.va(1, s.sio.dfly_conf), S.dfly_conf, 7u * 4u});
        if (need_lg)   d2h_st.push_back({s.sio.va(1, s.sio.out_logits), S.dfly_corr_lg, V * 4u});

        s.rt[1]->run_chain_mapped_io(lc_one, h2d_st, d2h_st);

        float cprob = 1.0f;
        if (want_conf) {
            const float lg_c = s.sio.host_ptr<float>(s.sio.dfly_conf)[step];
            cprob = 1.0f / (1.0f + std::exp(-lg_c));
            if (conf_probs) (*conf_probs)[step] = cprob;
            cum_p *= cprob;
        }
        const float* step_lg = need_lg ? s.sio.host_ptr<float>(s.sio.out_logits) : nullptr;
        if (draft_logits_out) {
            std::memcpy(draft_logits_out->data() + size_t(step) * V, step_lg, size_t(V) * 4u);
        }
        prev_tok = sample_step ? sample_step(int(step), step_lg)
                               : s.sio.host_ptr<int32_t>(s.sio.out_argmax_i)[0];
        out_draft[step] = prev_tok;
        n_draft = step + 1u;

        // Cumulative-confidence early stop (100% lossless!):
        //   step == 2 (k=3 -> fast T=4 verify4 ~14ms vs T=8 verify8 ~21ms!): stop if cum_p < conf_early_stop!
        //   step == 0/1: stop early if immediate confidence collapses (runs ~24..34 experts inside T=4!)
        //   step >= 3: trim unlikely tail tokens inside T=8 so MoE skips unused experts!
        if (conf_early_stop > 0.0f) {
            if (step == 0u && cprob < conf_early_stop * 0.35f) break;
            if (step == 1u && cum_p < conf_early_stop * 0.45f) break;
            if (step == 2u && cum_p < conf_early_stop)         break;
            if (step >= 3u && cum_p < conf_early_stop * 0.40f) break;
        }
    }
    if (out_k_draft) *out_k_draft = n_draft;
    return out_draft;
}

Hy4StochDraftOut Hy4Flash::dfly_draft_stoch(int32_t anchor_tok, float inv_t,
                                            const std::array<float, 7>& u_draws,
                                            float conf_early_stop,
                                            uint32_t source_row) {
    auto& s = *impl_;
    if (!s.dfw.loaded) throw std::runtime_error("hy4: DFly2.1 weights not loaded on Card 1");
    const uint32_t anchor = s.pos;
    if (anchor == 0) throw std::runtime_error("hy4: dfly_draft_stoch requires pos >= 1");
    if (source_row == 0xFFFFFFFFu) source_row = s.last_dfly_row;

    const uint32_t is_sparse = (anchor > 2048u) ? 1u : 0u;
    uint32_t s_idx = 4u;
    if (!is_sparse) {
        const uint32_t need_s = anchor + 7u;
        if (need_s <= 256u)       s_idx = 0u;
        else if (need_s <= 512u)  s_idx = 1u;
        else if (need_s <= 1024u) s_idx = 2u;
        else if (need_s <= 2048u) s_idx = 3u;
        else                      s_idx = 4u;
    }

    uint16_t* emb_dst = s.sio.host_ptr<uint16_t>(s.sio.dfly_emb);
    int32_t* pos_dst  = s.sio.host_ptr<int32_t>(s.sio.dfly_pos);
    float* chi = s.sio.host_ptr<float>(s.sio.dfly_cos_hi);
    float* shi = s.sio.host_ptr<float>(s.sio.dfly_sin_hi);
    float* clo = s.sio.host_ptr<float>(s.sio.dfly_cos_lo);
    float* slo = s.sio.host_ptr<float>(s.sio.dfly_sin_lo);

    const uint32_t V = s.cfg.vocab;
    const int32_t a_clamped = std::clamp<int32_t>(anchor_tok, 0, int32_t(V) - 1);
    const int32_t m_clamped = std::clamp<int32_t>(s.cfg.dfly_mask_token_id, 0, int32_t(V) - 1);
    std::memcpy(emb_dst, s.embed_bf16.data() + size_t(a_clamped) * 3072u, 3072u * 2u);
    const uint16_t* mask_emb = s.embed_bf16.data() + size_t(m_clamped) * 3072u;
    for (uint32_t i = 1; i < 7u; ++i) {
        std::memcpy(emb_dst + size_t(i) * 3072u, mask_emb, 3072u * 2u);
    }
    for (uint32_t i = 0; i < 7u; ++i) {
        const uint32_t p = anchor + i;
        pos_dst[i] = int32_t(p);
        int32_t pt = 0, ph = 0, pw = 0;
        s.slots[s.active_slot].resolve_mrope_and_emb(p, pt, ph, pw);
        const double pd = double(pt);
        float* cp_hi = chi + i * 64u; float* sp_hi = shi + i * 64u;
        float* cp_lo = clo + i * 64u; float* sp_lo = slo + i * 64u;
        for (int k = 0; k < 32; ++k) {
            const double ap = pd * s.inv_freq_sp[k];
            const float cp = float(std::cos(ap)), sp = float(std::sin(ap));
            cp_hi[k] = 1.0f; sp_hi[k] = 0.0f;
            cp_hi[32 + k] = cp; sp_hi[32 + k] = sp;
            cp_lo[k] = cp; sp_lo[k] = sp;
            cp_lo[32 + k] = 1.0f; sp_lo[32 + k] = 0.0f;
        }
    }

    const auto& S = s.scr[1];
    const auto& act_sl = s.slots[s.active_slot];
    DirectPlan* pfuse = s.get_or_build_dfly_fuse();
    const uint64_t h_src = act_sl.h_fin_saved ? act_sl.h_fin_saved : S.h_fin;
    pfuse->patch_addr(kTagAddrDflyTargetH, h_src + uint64_t(source_row) * 3072ull * 2ull);
    std::vector<DirectPlan*> chain;
    chain.reserve(7);
    chain.push_back(pfuse);
    for (uint32_t dl = 0; dl < 5u; ++dl) {
        const uint32_t tgt_l = s.cfg.dfly_target_kv_layers[dl];
        const auto& tlc = act_sl.lc[tgt_l];
        DirectPlan* pl = s.get_or_build_dfly_layer(dl, s_idx);
        pl->patch_addr(kTagAddrKvCache, tlc.kv_cache);
        pl->patch_addr(kTagAddrDflyTargetSel, tlc.dfly_sel ? tlc.dfly_sel : S.idx_sel);
        pl->patch_srf(kTagSrfDflyAnchor, anchor);
        pl->patch_srf(kTagSrfDflySrcRow, source_row);
        pl->patch_srf(kTagSrfDflyIsSparse, is_sparse);
        chain.push_back(pl);
    }
    chain.push_back(s.get_or_build_dfly_lmhead());

    Hy4StochDraftOut out{};
    float cum_p = 1.0f;
    float cum_pmax = 1.0f;
    static const float kPmaxThr = []() {
        if (const char* e = std::getenv("G2E_HY4_DFLY_PMAX_THR"); e && *e)
            return std::clamp(float(std::atof(e)), 0.0f, 0.99f);
        return 0.08f;  // 100% lossless entropy-gated verify4 early-stop when 3-step top1 mass < 8%
    }();

    // Fast 1-to-2 submit chained stochastic DFly2.1 using Card-1 embed_c1 (8 round-trips -> 1 or 2!)
    uint16_t* prev_dst = s.sio.host_ptr<uint16_t>(s.sio.dfly_prev);
    std::memcpy(prev_dst, s.embed_bf16.data() + size_t(a_clamped) * 3072u, 3072u * 2u);
    const uint32_t first_n = (conf_early_stop > 0.0f || kPmaxThr > 0.0f) ? 3u : 7u;
    chain.reserve(7u + 3u * first_n);
    for (uint32_t step = 0; step < first_n; ++step) {
        if (step > 0u) chain.push_back(s.get_or_build_dfly_emb_step(true, step - 1u));
        const uint64_t corr_dst = S.dfly_corr_all + uint64_t(step) * uint64_t(V) * 4ull;
        DirectPlan* plci = s.get_or_build_dfly_lc_step_i(step);
        plci->patch_srf(kTagSrfDflyWriteDst, 1u);
        plci->patch_addr(kTagAddrDflyCorrDst, corr_dst);
        DirectPlan* psmi = s.get_or_build_dfly_sm_step_i(step);
        psmi->patch_addr(kTagAddrSmLogitsP, corr_dst);
        psmi->patch_srf(kTagSrfSmInvT, hy4_f32_bits(inv_t));
        psmi->patch_srf(kTagSrfSmU, hy4_f32_bits(u_draws[step]));
        chain.push_back(plci);
        chain.push_back(psmi);
    }
    const DirectMappedXfer h2d_all[] = {
        {s.sio.va(1, s.sio.dfly_emb),    S.dfly_x,    7u * 3072u * 2u},
        {s.sio.va(1, s.sio.dfly_prev),   S.dfly_prev, 3072u * 2u},
        {s.sio.va(1, s.sio.dfly_pos),    S.pos,       7u * 4u},
        {s.sio.va(1, s.sio.dfly_cos_hi), S.cos_hi_sp, 7u * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_sin_hi), S.sin_hi_sp, 7u * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_cos_lo), S.cos_lo_sp, 7u * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_sin_lo), S.sin_lo_sp, 7u * 64u * 4u},
    };
    const DirectMappedXfer d2h_1[] = {
        {s.sio.va(1, s.sio.sm_tok_out), S.sm_out_tok,   first_n * 4u},
        {s.sio.va(1, s.sio.sm_stats),   S.sm_out_stats, first_n * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_conf),  S.dfly_conf,    first_n * 4u},
    };
    s.rt[1]->run_chain_mapped_io(chain, h2d_all, d2h_1);

    const int32_t* tok_p = s.sio.host_ptr<int32_t>(s.sio.sm_tok_out);
    const float* st_base = s.sio.host_ptr<float>(s.sio.sm_stats);
    const float* cf_p    = s.sio.host_ptr<float>(s.sio.dfly_conf);
    bool stopped = false;
    for (uint32_t step = 0; step < first_n; ++step) {
        const float* stp   = st_base + step * 64u;
        const float cprob  = 1.0f / (1.0f + std::exp(-cf_p[step]));
        const float pmax_s = (stp[0] > 1.0f) ? (1.0f / stp[0]) : 1.0f;
        cum_p *= cprob;
        cum_pmax *= pmax_s;
        out.steps[step] = {tok_p[step], stp[0], stp[1], stp[2], cprob};
        out.k = step + 1u;
        if (kPmaxThr > 0.0f && step == 2u && cum_pmax < kPmaxThr) { stopped = true; break; }
        if (conf_early_stop > 0.0f) {
            if (step == 0u && cprob < conf_early_stop * 0.35f) { stopped = true; break; }
            if (step == 1u && cum_p < conf_early_stop * 0.45f) { stopped = true; break; }
            if (step == 2u && cum_p < conf_early_stop)         { stopped = true; break; }
        }
    }
    if (!stopped && first_n < 7u) {
        std::vector<DirectPlan*> chain2;
        chain2.reserve(12);
        for (uint32_t step = first_n; step < 7u; ++step) {
            chain2.push_back(s.get_or_build_dfly_emb_step(true, step - 1u));
            const uint64_t corr_dst = S.dfly_corr_all + uint64_t(step) * uint64_t(V) * 4ull;
            DirectPlan* plci = s.get_or_build_dfly_lc_step_i(step);
            plci->patch_srf(kTagSrfDflyWriteDst, 1u);
            plci->patch_addr(kTagAddrDflyCorrDst, corr_dst);
            DirectPlan* psmi = s.get_or_build_dfly_sm_step_i(step);
            psmi->patch_addr(kTagAddrSmLogitsP, corr_dst);
            psmi->patch_srf(kTagSrfSmInvT, hy4_f32_bits(inv_t));
            psmi->patch_srf(kTagSrfSmU, hy4_f32_bits(u_draws[step]));
            chain2.push_back(plci);
            chain2.push_back(psmi);
        }
        const DirectMappedXfer d2h_2[] = {
            {s.sio.va(1, s.sio.sm_tok_out), S.sm_out_tok,   7u * 4u},
            {s.sio.va(1, s.sio.sm_stats),   S.sm_out_stats, 7u * 64u * 4u},
            {s.sio.va(1, s.sio.dfly_conf),  S.dfly_conf,    7u * 4u},
        };
        s.rt[1]->run_chain_mapped_io(chain2, {}, d2h_2);
        for (uint32_t step = first_n; step < 7u; ++step) {
            const float* stp   = st_base + step * 64u;
            const float cprob  = 1.0f / (1.0f + std::exp(-cf_p[step]));
            const float pmax_s = (stp[0] > 1.0f) ? (1.0f / stp[0]) : 1.0f;
            cum_p *= cprob;
            cum_pmax *= pmax_s;
            out.steps[step] = {tok_p[step], stp[0], stp[1], stp[2], cprob};
            out.k = step + 1u;
            if (kPmaxThr > 0.0f && cum_pmax < kPmaxThr * 0.35f) break;
            if (conf_early_stop > 0.0f && cum_p < conf_early_stop * 0.40f) break;
        }
    }
    return out;
}

Hy4StochVerifyOut Hy4Flash::verify_block_stoch(std::span<const int32_t> tokens, float inv_t) {
    auto& s = *impl_;
    if (tokens.empty() || tokens.size() > 8u) {
        throw std::invalid_argument("hy4: verify_block_stoch requires 1..8 tokens");
    }
    const uint32_t need = s.pos + uint32_t(tokens.size());
    if (need > s.cap) {
        uint32_t new_cap = s.cap;
        while (new_cap < need) new_cap = std::min(s.max_ctx, new_cap * 2u);
        set_capacity(new_cap);
    }
    const auto t0 = std::chrono::steady_clock::now();
    s.pending_verify_anchor = s.pos;
    s.pending_verify_n = uint32_t(tokens.size());
    s.has_pending_verify = true;

    // Fold sm_verify_stats(T) directly onto Card 1's [pb(41), head_t, sm_verify_stats] chain (0 extra round-trip!)
    const uint32_t T = (tokens.size() <= 4u) ? 4u : 8u;
    int32_t* tin = s.sio.host_ptr<int32_t>(s.sio.sm_tok_in);
    for (uint32_t i = 0; i < 8u; ++i) {
        tin[i] = (i + 1u < tokens.size()) ? tokens[i + 1u] : 0;
    }
    DirectPlan* pv = s.get_or_build_sm_verify_stats(T);
    const auto& S = s.scr[1];
    pv->patch_addr(kTagAddrSmLogitsP, S.logits);
    pv->patch_addr(kTagAddrSmMaxP,    S.argmax_val);
    pv->patch_addr(kTagAddrSmTokIn,   S.sm_tok_in);
    pv->patch_srf(kTagSrfSmInvT, hy4_f32_bits(inv_t));
    const DirectMappedXfer ex_h2d[] = {{s.sio.va(1, s.sio.sm_tok_in), S.sm_tok_in, 8u * 4u}};
    const DirectMappedXfer ex_d2h[] = {{s.sio.va(1, s.sio.sm_stats), S.sm_out_stats, T * 64u * 4u}};

    Hy4StochVerifyOut out{};
    out.n_rows = uint32_t(tokens.size());
    s.run_decode_step(tokens, /*want_logits=*/false, nullptr, nullptr, /*full_head_rows=*/true, &out.argmax,
                      pv, ex_h2d, ex_d2h);

    const float* st = s.sio.host_ptr<float>(s.sio.sm_stats);
    for (uint32_t i = 0; i < out.n_rows; ++i) {
        out.Z[i]      = st[i * 64u + 0u];
        out.max_lg[i] = st[i * 64u + 1u];
        out.tok_lg[i] = st[i * 64u + 2u];
    }
    s.last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

int32_t Hy4Flash::sample_verify_row_stoch(uint32_t row, float inv_t, float u_draw) {
    auto& s = *impl_;
    const auto& S = s.scr[1];
    const uint32_t V = s.cfg.vocab;
    DirectPlan* psm = s.get_or_build_sm_sample_1();
    psm->patch_addr(kTagAddrSmLogitsP, S.logits + uint64_t(row) * uint64_t(V) * 4ull);
    psm->patch_addr(kTagAddrSmMaxP,    S.argmax_val + uint64_t(row) * 4ull);
    psm->patch_addr(kTagAddrSmTokIn,   S.argmax_idx + uint64_t(row) * 4ull);
    psm->patch_srf(kTagSrfSmInvT, hy4_f32_bits(inv_t));
    psm->patch_srf(kTagSrfSmU,    hy4_f32_bits(u_draw));
    DirectPlan* one[] = {psm};
    const DirectMappedXfer d2h[] = {{s.sio.va(1, s.sio.sm_tok_out), S.sm_out_tok, 4u}};
    s.rt[1]->run_chain_mapped_io(one, {}, d2h);
    return s.sio.host_ptr<int32_t>(s.sio.sm_tok_out)[0];
}

int32_t Hy4Flash::sample_residual_stoch(uint32_t row, uint32_t dfly_step, float inv_t, float u_draw,
                                        float max_q, float inv_zp, float inv_zq) {
    auto& s = *impl_;
    const auto& S = s.scr[1];
    const uint32_t V = s.cfg.vocab;
    DirectPlan* pr = s.get_or_build_sm_residual();
    pr->patch_addr(kTagAddrSmLogitsP, S.logits + uint64_t(row) * uint64_t(V) * 4ull);
    pr->patch_addr(kTagAddrSmLogitsQ, S.dfly_corr_all + uint64_t(dfly_step) * uint64_t(V) * 4ull);
    pr->patch_addr(kTagAddrSmMaxP,    S.argmax_val + uint64_t(row) * 4ull);
    pr->patch_addr(kTagAddrSmTokIn,   S.argmax_idx + uint64_t(row) * 4ull);
    pr->patch_srf(kTagSrfSmInvT,  hy4_f32_bits(inv_t));
    pr->patch_srf(kTagSrfSmU,     hy4_f32_bits(u_draw));
    pr->patch_srf(kTagSrfSmMaxQ,  hy4_f32_bits(max_q));
    pr->patch_srf(kTagSrfSmInvZp, hy4_f32_bits(inv_zp));
    pr->patch_srf(kTagSrfSmInvZq, hy4_f32_bits(inv_zq));
    DirectPlan* one[] = {pr};
    const DirectMappedXfer d2h[] = {{s.sio.va(1, s.sio.sm_tok_out), S.sm_out_tok, 4u}};
    s.rt[1]->run_chain_mapped_io(one, {}, d2h);
    return s.sio.host_ptr<int32_t>(s.sio.sm_tok_out)[0];
}

std::array<int32_t, 7> Hy4Flash::dfly_draft_topk(int32_t anchor_tok, float inv_t,
                                                 const std::function<int32_t(int, const Hy4LogitsTopK&)>& sample_step,
                                                 float conf_early_stop,
                                                 uint32_t* out_k_draft,
                                                 uint32_t source_row) {
    auto& s = *impl_;
    if (!s.dfw.loaded) throw std::runtime_error("hy4: DFly2.1 weights not loaded on Card 1");
    const uint32_t anchor = s.pos;
    if (anchor == 0) throw std::runtime_error("hy4: dfly_draft_topk requires pos >= 1");
    if (source_row == 0xFFFFFFFFu) source_row = s.last_dfly_row;

    const uint32_t is_sparse = (anchor > 2048u) ? 1u : 0u;
    uint32_t s_idx = 4u;
    if (!is_sparse) {
        const uint32_t need_s = anchor + 7u;
        if (need_s <= 256u)       s_idx = 0u;
        else if (need_s <= 512u)  s_idx = 1u;
        else if (need_s <= 1024u) s_idx = 2u;
        else if (need_s <= 2048u) s_idx = 3u;
        else                      s_idx = 4u;
    }

    uint16_t* emb_dst = s.sio.host_ptr<uint16_t>(s.sio.dfly_emb);
    int32_t* pos_dst  = s.sio.host_ptr<int32_t>(s.sio.dfly_pos);
    float* chi = s.sio.host_ptr<float>(s.sio.dfly_cos_hi);
    float* shi = s.sio.host_ptr<float>(s.sio.dfly_sin_hi);
    float* clo = s.sio.host_ptr<float>(s.sio.dfly_cos_lo);
    float* slo = s.sio.host_ptr<float>(s.sio.dfly_sin_lo);

    const uint32_t V = s.cfg.vocab;
    const int32_t a_clamped = std::clamp<int32_t>(anchor_tok, 0, int32_t(V) - 1);
    const int32_t m_clamped = std::clamp<int32_t>(s.cfg.dfly_mask_token_id, 0, int32_t(V) - 1);
    std::memcpy(emb_dst, s.embed_bf16.data() + size_t(a_clamped) * 3072u, 3072u * 2u);
    const uint16_t* mask_emb = s.embed_bf16.data() + size_t(m_clamped) * 3072u;
    for (uint32_t i = 1; i < 7u; ++i) std::memcpy(emb_dst + size_t(i) * 3072u, mask_emb, 3072u * 2u);
    for (uint32_t i = 0; i < 7u; ++i) {
        const uint32_t p = anchor + i;
        pos_dst[i] = int32_t(p);
        int32_t pt = 0, ph = 0, pw = 0;
        s.slots[s.active_slot].resolve_mrope_and_emb(p, pt, ph, pw);
        const double pd = double(pt);
        float* cp_hi = chi + i * 64u; float* sp_hi = shi + i * 64u;
        float* cp_lo = clo + i * 64u; float* sp_lo = slo + i * 64u;
        for (int k = 0; k < 32; ++k) {
            const double ap = pd * s.inv_freq_sp[k];
            const float cp = float(std::cos(ap)), sp = float(std::sin(ap));
            cp_hi[k] = 1.0f; sp_hi[k] = 0.0f; cp_hi[32 + k] = cp; sp_hi[32 + k] = sp;
            cp_lo[k] = cp; sp_lo[k] = sp; cp_lo[32 + k] = 1.0f; sp_lo[32 + k] = 0.0f;
        }
    }

    const auto& S = s.scr[1];
    const auto& act_sl = s.slots[s.active_slot];
    DirectPlan* pfuse = s.get_or_build_dfly_fuse();
    const uint64_t h_src = act_sl.h_fin_saved ? act_sl.h_fin_saved : S.h_fin;
    pfuse->patch_addr(kTagAddrDflyTargetH, h_src + uint64_t(source_row) * 3072ull * 2ull);
    std::vector<DirectPlan*> chain;
    chain.reserve(7);
    chain.push_back(pfuse);
    for (uint32_t dl = 0; dl < 5u; ++dl) {
        const uint32_t tgt_l = s.cfg.dfly_target_kv_layers[dl];
        const auto& tlc = act_sl.lc[tgt_l];
        DirectPlan* pl = s.get_or_build_dfly_layer(dl, s_idx);
        pl->patch_addr(kTagAddrKvCache, tlc.kv_cache);
        pl->patch_addr(kTagAddrDflyTargetSel, tlc.dfly_sel ? tlc.dfly_sel : S.idx_sel);
        pl->patch_srf(kTagSrfDflyAnchor, anchor);
        pl->patch_srf(kTagSrfDflySrcRow, source_row);
        pl->patch_srf(kTagSrfDflyIsSparse, is_sparse);
        chain.push_back(pl);
    }
    chain.push_back(s.get_or_build_dfly_lmhead());
    const DirectMappedXfer h2d_bb[] = {
        {s.sio.va(1, s.sio.dfly_emb),    S.dfly_x,    7u * 3072u * 2u},
        {s.sio.va(1, s.sio.dfly_pos),    S.pos,       7u * 4u},
        {s.sio.va(1, s.sio.dfly_cos_hi), S.cos_hi_sp, 7u * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_sin_hi), S.sin_hi_sp, 7u * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_cos_lo), S.cos_lo_sp, 7u * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_sin_lo), S.sin_lo_sp, 7u * 64u * 4u},
    };
    s.rt[1]->run_chain_mapped_io(chain, h2d_bb, {});

    DirectPlan* plc = s.get_or_build_dfly_lc_step();
    DirectPlan* ptk = s.get_or_build_tk_sample_1();
    plc->patch_srf(kTagSrfDflyWriteDst, 1u);
    ptk->patch_addr(kTagAddrSmMaxP, S.argmax_val);
    ptk->patch_addr(kTagAddrSmTokIn, S.argmax_idx);
    ptk->patch_srf(kTagSrfSmInvT, hy4_f32_bits(inv_t));

    DirectPlan* step_chain[] = {plc, ptk};
    uint16_t* prev_dst = s.sio.host_ptr<uint16_t>(s.sio.dfly_prev);
    int32_t prev_tok = anchor_tok;
    std::array<int32_t, 7> out_draft{};
    uint32_t n_draft = 0;
    float cum_p = 1.0f;
    float cum_pmax = 1.0f;
    static const float kPmaxThr = []() {
        if (const char* e = std::getenv("G2E_HY4_DFLY_PMAX_THR"); e && *e)
            return std::clamp(float(std::atof(e)), 0.0f, 0.99f);
        return 0.08f;
    }();

    Hy4LogitsTopK tk;
    tk.vals.resize(6u * 256u);
    tk.idxs.resize(6u * 256u);

    for (uint32_t step = 0; step < 7u; ++step) {
        const int32_t pc = std::clamp<int32_t>(prev_tok, 0, int32_t(V) - 1);
        std::memcpy(prev_dst, s.embed_bf16.data() + size_t(pc) * 3072u, 3072u * 2u);

        const uint64_t corr_dst = S.dfly_corr_all + uint64_t(step) * uint64_t(V) * 4ull;
        plc->patch_srf(kTagSrfDflyStep, step);
        plc->patch_addr(kTagAddrDflySlotH, S.dfly_h + uint64_t(step) * 3072ull * 2ull);
        plc->patch_addr(kTagAddrDflyBaseLg, S.dfly_base_lg + uint64_t(step) * uint64_t(V) * 4ull);
        plc->patch_addr(kTagAddrDflyCorrDst, corr_dst);
        ptk->patch_addr(kTagAddrSmLogitsP, corr_dst);

        const DirectMappedXfer h2d_st[] = {{s.sio.va(1, s.sio.dfly_prev), S.dfly_prev, 3072u * 2u}};
        const DirectMappedXfer d2h_st[] = {
            {s.sio.va(1, s.sio.tk_val),    S.tk_part_val,  6u * 256u * 4u},
            {s.sio.va(1, s.sio.tk_idx),    S.tk_part_idx,  6u * 256u * 4u},
            {s.sio.va(1, s.sio.tk_meta),   S.tk_part_meta, 6u * 64u * 4u},
            {s.sio.va(1, s.sio.sm_stats),  S.sm_out_stats, 2u * 4u},
            {s.sio.va(1, s.sio.dfly_conf), S.dfly_conf,    7u * 4u},
        };
        s.rt[1]->run_chain_mapped_io(step_chain, h2d_st, d2h_st);

        std::memcpy(tk.vals.data(), s.sio.host_ptr<float>(s.sio.tk_val), 6u * 256u * 4u);
        std::memcpy(tk.idxs.data(), s.sio.host_ptr<int32_t>(s.sio.tk_idx), 6u * 256u * 4u);
        const float* mp = s.sio.host_ptr<float>(s.sio.tk_meta);
        float m5 = -3.402823466e+38f, m1 = -3.402823466e+38f;
        for (uint32_t p = 0; p < 6u; ++p) {
            m5 = std::max(m5, mp[p * 64u + 0u]);
            m1 = std::max(m1, mp[p * 64u + 1u]);
        }
        tk.max_m5 = m5;
        tk.max_m1 = m1;
        tk.Z      = s.sio.host_ptr<float>(s.sio.sm_stats)[0];

        const float lg_c   = s.sio.host_ptr<float>(s.sio.dfly_conf)[step];
        const float cprob  = 1.0f / (1.0f + std::exp(-lg_c));
        const float pmax_s = (tk.Z > 1.0f) ? (1.0f / tk.Z) : 1.0f;
        cum_p *= cprob;
        cum_pmax *= pmax_s;

        prev_tok = sample_step(int(step), tk);
        out_draft[step] = prev_tok;
        n_draft = step + 1u;

        if (kPmaxThr > 0.0f) {
            if (step == 2u && cum_pmax < kPmaxThr)         break;
            if (step >= 3u && cum_pmax < kPmaxThr * 0.35f) break;
        }
        if (conf_early_stop > 0.0f) {
            if (step == 0u && cprob < conf_early_stop * 0.35f) break;
            if (step == 1u && cum_p < conf_early_stop * 0.45f) break;
            if (step == 2u && cum_p < conf_early_stop)         break;
            if (step >= 3u && cum_p < conf_early_stop * 0.40f) break;
        }
    }
    if (out_k_draft) *out_k_draft = n_draft;
    return out_draft;
}

std::vector<Hy4LogitsTopK> Hy4Flash::verify_block_topk(std::span<const int32_t> tokens, float inv_t,
                                                       std::array<int32_t, 8>* out_argmax) {
    auto& s = *impl_;
    if (tokens.empty() || tokens.size() > 8u) {
        throw std::invalid_argument("hy4: verify_block_topk requires 1..8 tokens");
    }
    const uint32_t need = s.pos + uint32_t(tokens.size());
    if (need > s.cap) {
        uint32_t new_cap = s.cap;
        while (new_cap < need) new_cap = std::min(s.max_ctx, new_cap * 2u);
        set_capacity(new_cap);
    }
    const auto t0 = std::chrono::steady_clock::now();
    s.pending_verify_anchor = s.pos;
    s.pending_verify_n = uint32_t(tokens.size());
    s.has_pending_verify = true;

    const uint32_t T = (tokens.size() <= 4u) ? 4u : 8u;
    const uint32_t Pn = (T == 4u) ? 6u : 3u;
    DirectPlan* ptk = s.get_or_build_tk_verify(T);
    const auto& S = s.scr[1];
    ptk->patch_addr(kTagAddrSmLogitsP, S.logits);
    ptk->patch_addr(kTagAddrSmMaxP,    S.argmax_val);
    ptk->patch_addr(kTagAddrSmTokIn,   S.argmax_idx);
    ptk->patch_srf(kTagSrfSmInvT, hy4_f32_bits(inv_t));
    const DirectMappedXfer ex_d2h[] = {
        {s.sio.va(1, s.sio.tk_val),   S.tk_part_val,  T * Pn * 256u * 4u},
        {s.sio.va(1, s.sio.tk_idx),   S.tk_part_idx,  T * Pn * 256u * 4u},
        {s.sio.va(1, s.sio.tk_meta),  S.tk_part_meta, T * Pn * 64u * 4u},
        {s.sio.va(1, s.sio.sm_stats), S.sm_out_stats, T * 64u * 4u},
    };
    std::array<int32_t, 8> am{};
    s.run_decode_step(tokens, /*want_logits=*/false, nullptr, nullptr, /*full_head_rows=*/true, &am,
                      ptk, {}, ex_d2h);
    if (out_argmax) *out_argmax = am;

    const float* vp   = s.sio.host_ptr<float>(s.sio.tk_val);
    const int32_t* ip = s.sio.host_ptr<int32_t>(s.sio.tk_idx);
    const float* mp   = s.sio.host_ptr<float>(s.sio.tk_meta);
    const float* sp   = s.sio.host_ptr<float>(s.sio.sm_stats);
    const uint32_t nc = Pn * 256u;
    std::vector<Hy4LogitsTopK> res(tokens.size());
    for (uint32_t r = 0; r < uint32_t(tokens.size()); ++r) {
        auto& tk = res[r];
        tk.vals.assign(vp + size_t(r) * nc, vp + size_t(r + 1u) * nc);
        tk.idxs.assign(ip + size_t(r) * nc, ip + size_t(r + 1u) * nc);
        float m5 = -3.402823466e+38f, m1 = -3.402823466e+38f;
        for (uint32_t p = 0; p < Pn; ++p) {
            m5 = std::max(m5, mp[(r * Pn + p) * 64u + 0u]);
            m1 = std::max(m1, mp[(r * Pn + p) * 64u + 1u]);
        }
        tk.max_m5 = m5;
        tk.max_m1 = m1;
        tk.Z      = sp[r * 64u + 0u];
    }
    s.last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

std::vector<float> Hy4Flash::download_dfly_logits_step(uint32_t step) const {
    const auto& s = *impl_;
    const uint32_t V = s.cfg.vocab;
    std::vector<float> out(V);
    s.rt[1]->pdma_d2h_sync(s.scr[1].dfly_corr_all + uint64_t(step) * uint64_t(V) * 4ull,
                           out.data(), uint64_t(V) * 4ull);
    return out;
}

std::vector<float> Hy4Flash::download_verify_logits_row(uint32_t row) const {
    const auto& s = *impl_;
    const uint32_t V = s.cfg.vocab;
    std::vector<float> out(V);
    s.rt[1]->pdma_d2h_sync(s.scr[1].logits + uint64_t(row) * uint64_t(V) * 4ull,
                           out.data(), uint64_t(V) * 4ull);
    return out;
}

Hy4VerifyOut Hy4Flash::verify_block(std::span<const int32_t> tokens, bool want_logits) {
    auto& s = *impl_;
    if (tokens.empty() || tokens.size() > 8u) {
        throw std::invalid_argument("hy4: verify_block requires 1..8 tokens");
    }
    const uint32_t need = s.pos + uint32_t(tokens.size());
    if (need > s.cap) {
        uint32_t new_cap = s.cap;
        while (new_cap < need) new_cap = std::min(s.max_ctx, new_cap * 2u);
        set_capacity(new_cap);
    }
    const auto t0 = std::chrono::steady_clock::now();
    s.pending_verify_anchor = s.pos;
    s.pending_verify_n = uint32_t(tokens.size());
    s.has_pending_verify = true;

    Hy4VerifyOut out;
    out.n_rows = uint32_t(tokens.size());
    s.run_decode_step(tokens, want_logits, nullptr, want_logits ? &out.logits : nullptr,
                      /*full_head_rows=*/true, &out.argmax);
    s.last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

void Hy4Flash::commit_verify(uint32_t n_keep) {
    auto& s = *impl_;
    if (!s.has_pending_verify) return;
    s.has_pending_verify = false;
    if (n_keep < 1u || n_keep > s.pending_verify_n) {
        throw std::invalid_argument("hy4: commit_verify n_keep out of range");
    }
    const uint32_t anchor = s.pending_verify_anchor;
    const uint32_t new_pos = anchor + n_keep;
    s.pos = new_pos;
    s.last_dfly_row = n_keep - 1u;
    s.tok_history.resize(new_pos);
    s.slots[s.active_slot].tok_history.resize(new_pos);
    s.sync_legacy_to_active_slot();

    if (n_keep == s.pending_verify_n) return;  // all tokens accepted -> idx_tail already exact!

    // Restore Sparse Compressed Indexer 4-token rolling tail (idx_tail_tk & idx_tail_cs) for `new_pos`!
    const uint32_t new_rem = new_pos & 3u;
    if (new_rem == 0u) return;  // exact 4-token group boundary -> idx_tail unused on next step!

    const uint32_t g_start = new_pos & ~3u;
    const uint32_t anchor_g_start = anchor & ~3u;
    const uint32_t stream_off = g_start - anchor_g_start;  // 0, 4, or 8 inside idx_v8_tk[12]

    // Parallel on-device restore across Card 0 & Card 1 (1 tiny 512B H2D + 1 TPC plan per card, 0 D2H!)
    const auto& act_sl = s.slots[s.active_slot];
    std::thread t0([&]() { s.run_idx_rollback_card(0, act_sl, stream_off, new_rem, g_start); });
    std::thread t1([&]() { s.run_idx_rollback_card(1, act_sl, stream_off, new_rem, g_start); });
    t0.join();
    t1.join();
}

void Hy4Flash::set_dump(bool on) { impl_->dump_on = on; }
const std::vector<std::vector<uint16_t>>& Hy4Flash::dumps() const { return impl_->layer_dumps; }
const std::vector<uint16_t>& Hy4Flash::dump_h_final() const { return impl_->hfin_dump; }

uint64_t Hy4Flash::state_bytes(uint32_t p) const {
    const auto& s = *impl_;
    uint64_t tot = uint64_t(p) * sizeof(int32_t);  // tok_history
    const uint32_t g_cnt = p >> 2;
    for (uint32_t l = 0; l < s.cfg.num_layers; ++l) {
        if (s.cfg.is_swa[l]) {
            tot += 2048ull * 576ull * 2ull + 2048ull * 512ull * 2ull;
        } else {
            tot += uint64_t(p) * 576ull * 2ull;
            tot += uint64_t(std::min(p, 2048u)) * 512ull * 2ull;
            tot += uint64_t(g_cnt) * 128ull * 2ull;
            tot += 4ull * 128ull * 2ull + 2ull * 64ull * 4ull;
            if (s.lc[l].dfly_sel != 0) tot += 2048ull * 4ull;
        }
    }
    tot += 3072ull * 2ull;  // Card 1 h_fin[last_dfly_row] for immediate DFly2.1 resume
    return tot;
}

// ========================= Slot-Explicit Card-1 DFly2.1, Sampling & Snapshots =========================

std::array<int32_t, 7> Hy4Flash::dfly_draft_slot(uint32_t slot, int32_t anchor_tok, uint32_t max_k,
                                                 float conf_early_stop, uint32_t* out_k_draft) {
    auto& s = *impl_;
    if (!s.dfw.loaded) throw std::runtime_error("hy4: DFly2.1 weights not loaded on Card 1");
    if (slot >= s.num_slots) throw std::out_of_range("hy4: slot out of range");
    const auto& sl = s.slots[slot];
    const uint32_t anchor = sl.pos;
    if (anchor == 0) throw std::runtime_error("hy4: dfly_draft_slot requires pos >= 1");
    const uint32_t source_row = sl.last_dfly_row;
    const uint32_t k_lim = std::clamp<uint32_t>(max_k, 1u, 7u);

    const uint32_t is_sparse = (anchor > 2048u) ? 1u : 0u;
    uint32_t s_idx = 4u;
    if (!is_sparse) {
        const uint32_t need_s = anchor + 7u;
        if (need_s <= 256u)       s_idx = 0u;
        else if (need_s <= 512u)  s_idx = 1u;
        else if (need_s <= 1024u) s_idx = 2u;
        else if (need_s <= 2048u) s_idx = 3u;
    }

    uint16_t* emb_dst = s.sio.host_ptr<uint16_t>(s.sio.dfly_emb);
    int32_t* pos_dst  = s.sio.host_ptr<int32_t>(s.sio.dfly_pos);
    float* chi = s.sio.host_ptr<float>(s.sio.dfly_cos_hi);
    float* shi = s.sio.host_ptr<float>(s.sio.dfly_sin_hi);
    float* clo = s.sio.host_ptr<float>(s.sio.dfly_cos_lo);
    float* slo = s.sio.host_ptr<float>(s.sio.dfly_sin_lo);

    const uint32_t V = s.cfg.vocab;
    const int32_t a_c = std::clamp<int32_t>(anchor_tok, 0, int32_t(V) - 1);
    const int32_t m_c = std::clamp<int32_t>(s.cfg.dfly_mask_token_id, 0, int32_t(V) - 1);
    std::memcpy(emb_dst, s.embed_bf16.data() + size_t(a_c) * 3072u, 3072u * 2u);
    const uint16_t* mask_emb = s.embed_bf16.data() + size_t(m_c) * 3072u;
    for (uint32_t i = 1; i < 7u; ++i) std::memcpy(emb_dst + size_t(i) * 3072u, mask_emb, 3072u * 2u);
    for (uint32_t i = 0; i < 7u; ++i) {
        const uint32_t p = anchor + i;
        pos_dst[i] = int32_t(p);
        int32_t pt = 0, ph = 0, pw = 0;
        sl.resolve_mrope_and_emb(p, pt, ph, pw);
        const double pd = double(pt);
        float* cp_hi = chi + i * 64u; float* sp_hi = shi + i * 64u;
        float* cp_lo = clo + i * 64u; float* sp_lo = slo + i * 64u;
        for (int k = 0; k < 32; ++k) {
            const double ap = pd * s.inv_freq_sp[k];
            const float cp = float(std::cos(ap)), sp = float(std::sin(ap));
            cp_hi[k] = 1.0f; sp_hi[k] = 0.0f; cp_hi[32 + k] = cp; sp_hi[32 + k] = sp;
            cp_lo[k] = cp; sp_lo[k] = sp; cp_lo[32 + k] = 1.0f; sp_lo[32 + k] = 0.0f;
        }
    }

    const auto& S = s.scr[1];
    DirectPlan* pfuse = s.get_or_build_dfly_fuse();
    pfuse->patch_addr(kTagAddrDflyTargetH, sl.h_fin_saved + uint64_t(source_row) * 3072ull * 2ull);
    std::vector<DirectPlan*> chain;
    chain.reserve(7);
    chain.push_back(pfuse);
    for (uint32_t dl = 0; dl < 5u; ++dl) {
        const uint32_t tgt_l = s.cfg.dfly_target_kv_layers[dl];
        const auto& tlc = sl.lc[tgt_l];
        DirectPlan* pl = s.get_or_build_dfly_layer(dl, s_idx);
        pl->patch_addr(kTagAddrKvCache, tlc.kv_cache);
        pl->patch_addr(kTagAddrDflyTargetSel, tlc.dfly_sel ? tlc.dfly_sel : S.idx_sel);
        pl->patch_srf(kTagSrfDflyAnchor, anchor);
        pl->patch_srf(kTagSrfDflySrcRow, source_row);
        pl->patch_srf(kTagSrfDflyIsSparse, is_sparse);
        chain.push_back(pl);
    }
    chain.push_back(s.get_or_build_dfly_lmhead());
    // Fast 1-to-2 submit chained greedy DFly2.1 on Card 1 using on-device embed_c1!
    uint16_t* prev_dst = s.sio.host_ptr<uint16_t>(s.sio.dfly_prev);
    std::memcpy(prev_dst, s.embed_bf16.data() + size_t(a_c) * 3072u, 3072u * 2u);
    const uint32_t first_n = (conf_early_stop > 0.0f && k_lim > 3u) ? 3u : k_lim;
    chain.reserve(7u + 2u * first_n);
    for (uint32_t step = 0; step < first_n; ++step) {
        if (step > 0u) chain.push_back(s.get_or_build_dfly_emb_step(false, step - 1u));
        DirectPlan* plci = s.get_or_build_dfly_lc_step_i(step);
        plci->patch_srf(kTagSrfDflyWriteDst, 0u);
        plci->patch_addr(kTagAddrDflyCorrDst, S.dfly_corr_lg);
        chain.push_back(plci);
    }
    const DirectMappedXfer h2d_all[] = {
        {s.sio.va(1, s.sio.dfly_emb),    S.dfly_x,    7u * 3072u * 2u},
        {s.sio.va(1, s.sio.dfly_prev),   S.dfly_prev, 3072u * 2u},
        {s.sio.va(1, s.sio.dfly_pos),    S.pos,       7u * 4u},
        {s.sio.va(1, s.sio.dfly_cos_hi), S.cos_hi_sp, 7u * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_sin_hi), S.sin_hi_sp, 7u * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_cos_lo), S.cos_lo_sp, 7u * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_sin_lo), S.sin_lo_sp, 7u * 64u * 4u},
    };
    const DirectMappedXfer d2h_1[] = {
        {s.sio.va(1, s.sio.out_argmax_i), S.argmax_idx, first_n * 4u},
        {s.sio.va(1, s.sio.dfly_conf),    S.dfly_conf,  first_n * 4u},
    };
    s.rt[1]->run_chain_mapped_io(chain, h2d_all, d2h_1);

    std::array<int32_t, 7> out_draft{};
    uint32_t n_draft = 0;
    float cum_p = 1.0f;
    bool stopped = false;
    const int32_t* am_p = s.sio.host_ptr<int32_t>(s.sio.out_argmax_i);
    const float* cf_p   = s.sio.host_ptr<float>(s.sio.dfly_conf);
    for (uint32_t step = 0; step < first_n; ++step) {
        out_draft[step] = am_p[step];
        n_draft = step + 1u;
        if (conf_early_stop > 0.0f) {
            const float cprob = 1.0f / (1.0f + std::exp(-cf_p[step]));
            cum_p *= cprob;
            if (step == 2u && cum_p < conf_early_stop) { stopped = true; break; }
        }
    }
    if (!stopped && first_n < k_lim) {
        std::vector<DirectPlan*> chain2;
        chain2.reserve(8);
        for (uint32_t step = first_n; step < k_lim; ++step) {
            chain2.push_back(s.get_or_build_dfly_emb_step(false, step - 1u));
            DirectPlan* plci = s.get_or_build_dfly_lc_step_i(step);
            plci->patch_srf(kTagSrfDflyWriteDst, 0u);
            plci->patch_addr(kTagAddrDflyCorrDst, S.dfly_corr_lg);
            chain2.push_back(plci);
        }
        const DirectMappedXfer d2h_2[] = {
            {s.sio.va(1, s.sio.out_argmax_i), S.argmax_idx, k_lim * 4u},
            {s.sio.va(1, s.sio.dfly_conf),    S.dfly_conf,  k_lim * 4u},
        };
        s.rt[1]->run_chain_mapped_io(chain2, {}, d2h_2);
        for (uint32_t step = first_n; step < k_lim; ++step) {
            out_draft[step] = am_p[step];
            n_draft = step + 1u;
        }
    }
    if (out_k_draft) *out_k_draft = n_draft;
    return out_draft;
}

Hy4StochDraftOut Hy4Flash::dfly_draft_stoch_slot(uint32_t slot, int32_t anchor_tok, float inv_t,
                                                 const std::array<float, 7>& u_draws, uint32_t max_k,
                                                 float conf_early_stop) {
    auto& s = *impl_;
    if (!s.dfw.loaded) throw std::runtime_error("hy4: DFly2.1 weights not loaded on Card 1");
    if (slot >= s.num_slots) throw std::out_of_range("hy4: slot out of range");
    const auto& sl = s.slots[slot];
    const uint32_t anchor = sl.pos;
    if (anchor == 0) throw std::runtime_error("hy4: dfly_draft_stoch_slot requires pos >= 1");
    const uint32_t source_row = sl.last_dfly_row;
    const uint32_t k_lim = std::clamp<uint32_t>(max_k, 1u, 7u);

    const uint32_t is_sparse = (anchor > 2048u) ? 1u : 0u;
    uint32_t s_idx = 4u;
    if (!is_sparse) {
        const uint32_t need_s = anchor + 7u;
        if (need_s <= 256u)       s_idx = 0u;
        else if (need_s <= 512u)  s_idx = 1u;
        else if (need_s <= 1024u) s_idx = 2u;
        else if (need_s <= 2048u) s_idx = 3u;
    }

    uint16_t* emb_dst = s.sio.host_ptr<uint16_t>(s.sio.dfly_emb);
    int32_t* pos_dst  = s.sio.host_ptr<int32_t>(s.sio.dfly_pos);
    float* chi = s.sio.host_ptr<float>(s.sio.dfly_cos_hi);
    float* shi = s.sio.host_ptr<float>(s.sio.dfly_sin_hi);
    float* clo = s.sio.host_ptr<float>(s.sio.dfly_cos_lo);
    float* slo = s.sio.host_ptr<float>(s.sio.dfly_sin_lo);

    const uint32_t V = s.cfg.vocab;
    const int32_t a_c = std::clamp<int32_t>(anchor_tok, 0, int32_t(V) - 1);
    const int32_t m_c = std::clamp<int32_t>(s.cfg.dfly_mask_token_id, 0, int32_t(V) - 1);
    std::memcpy(emb_dst, s.embed_bf16.data() + size_t(a_c) * 3072u, 3072u * 2u);
    const uint16_t* mask_emb = s.embed_bf16.data() + size_t(m_c) * 3072u;
    for (uint32_t i = 1; i < 7u; ++i) std::memcpy(emb_dst + size_t(i) * 3072u, mask_emb, 3072u * 2u);
    for (uint32_t i = 0; i < 7u; ++i) {
        const uint32_t p = anchor + i;
        pos_dst[i] = int32_t(p);
        int32_t pt = 0, ph = 0, pw = 0;
        sl.resolve_mrope_and_emb(p, pt, ph, pw);
        const double pd = double(pt);
        float* cp_hi = chi + i * 64u; float* sp_hi = shi + i * 64u;
        float* cp_lo = clo + i * 64u; float* sp_lo = slo + i * 64u;
        for (int k = 0; k < 32; ++k) {
            const double ap = pd * s.inv_freq_sp[k];
            const float cp = float(std::cos(ap)), sp = float(std::sin(ap));
            cp_hi[k] = 1.0f; sp_hi[k] = 0.0f; cp_hi[32 + k] = cp; sp_hi[32 + k] = sp;
            cp_lo[k] = cp; sp_lo[k] = sp; cp_lo[32 + k] = 1.0f; sp_lo[32 + k] = 0.0f;
        }
    }

    const auto& S = s.scr[1];
    DirectPlan* pfuse = s.get_or_build_dfly_fuse();
    pfuse->patch_addr(kTagAddrDflyTargetH, sl.h_fin_saved + uint64_t(source_row) * 3072ull * 2ull);
    std::vector<DirectPlan*> chain;
    chain.reserve(7);
    chain.push_back(pfuse);
    for (uint32_t dl = 0; dl < 5u; ++dl) {
        const uint32_t tgt_l = s.cfg.dfly_target_kv_layers[dl];
        const auto& tlc = sl.lc[tgt_l];
        DirectPlan* pl = s.get_or_build_dfly_layer(dl, s_idx);
        pl->patch_addr(kTagAddrKvCache, tlc.kv_cache);
        pl->patch_addr(kTagAddrDflyTargetSel, tlc.dfly_sel ? tlc.dfly_sel : S.idx_sel);
        pl->patch_srf(kTagSrfDflyAnchor, anchor);
        pl->patch_srf(kTagSrfDflySrcRow, source_row);
        pl->patch_srf(kTagSrfDflyIsSparse, is_sparse);
        chain.push_back(pl);
    }
    chain.push_back(s.get_or_build_dfly_lmhead());
    Hy4StochDraftOut out{};
    float cum_p = 1.0f;
    float cum_pmax = 1.0f;
    static const float kPmaxThr = []() {
        if (const char* e = std::getenv("G2E_HY4_DFLY_PMAX_THR"); e && *e)
            return std::clamp(float(std::atof(e)), 0.0f, 0.99f);
        return 0.08f;
    }();

    // Fast 1-to-2 submit chained stochastic DFly2.1 on Card 1 using on-device embed_c1!
    uint16_t* prev_dst = s.sio.host_ptr<uint16_t>(s.sio.dfly_prev);
    std::memcpy(prev_dst, s.embed_bf16.data() + size_t(a_c) * 3072u, 3072u * 2u);
    const uint32_t first_n = ((conf_early_stop > 0.0f || (k_lim == 7u && kPmaxThr > 0.0f)) && k_lim > 3u) ? 3u : k_lim;
    chain.reserve(7u + 3u * first_n);
    for (uint32_t step = 0; step < first_n; ++step) {
        if (step > 0u) chain.push_back(s.get_or_build_dfly_emb_step(true, step - 1u));
        const uint64_t corr_dst = sl.dfly_corr_all + uint64_t(step) * uint64_t(V) * 4ull;
        DirectPlan* plci = s.get_or_build_dfly_lc_step_i(step);
        plci->patch_srf(kTagSrfDflyWriteDst, 1u);
        plci->patch_addr(kTagAddrDflyCorrDst, corr_dst);
        DirectPlan* psmi = s.get_or_build_dfly_sm_step_i(step);
        psmi->patch_addr(kTagAddrSmLogitsP, corr_dst);
        psmi->patch_srf(kTagSrfSmInvT, hy4_f32_bits(inv_t));
        psmi->patch_srf(kTagSrfSmU, hy4_f32_bits(u_draws[step]));
        chain.push_back(plci);
        chain.push_back(psmi);
    }
    const DirectMappedXfer h2d_all[] = {
        {s.sio.va(1, s.sio.dfly_emb),    S.dfly_x,    7u * 3072u * 2u},
        {s.sio.va(1, s.sio.dfly_prev),   S.dfly_prev, 3072u * 2u},
        {s.sio.va(1, s.sio.dfly_pos),    S.pos,       7u * 4u},
        {s.sio.va(1, s.sio.dfly_cos_hi), S.cos_hi_sp, 7u * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_sin_hi), S.sin_hi_sp, 7u * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_cos_lo), S.cos_lo_sp, 7u * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_sin_lo), S.sin_lo_sp, 7u * 64u * 4u},
    };
    const DirectMappedXfer d2h_1[] = {
        {s.sio.va(1, s.sio.sm_tok_out), S.sm_out_tok,   first_n * 4u},
        {s.sio.va(1, s.sio.sm_stats),   S.sm_out_stats, first_n * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_conf),  S.dfly_conf,    first_n * 4u},
    };
    s.rt[1]->run_chain_mapped_io(chain, h2d_all, d2h_1);

    const int32_t* tok_p = s.sio.host_ptr<int32_t>(s.sio.sm_tok_out);
    const float* st_base = s.sio.host_ptr<float>(s.sio.sm_stats);
    const float* cf_p    = s.sio.host_ptr<float>(s.sio.dfly_conf);
    bool stopped = false;
    for (uint32_t step = 0; step < first_n; ++step) {
        const float* stp   = st_base + step * 64u;
        const float cprob  = 1.0f / (1.0f + std::exp(-cf_p[step]));
        const float pmax_s = (stp[0] > 1.0f) ? (1.0f / stp[0]) : 1.0f;
        cum_p *= cprob;
        cum_pmax *= pmax_s;
        out.steps[step] = {tok_p[step], stp[0], stp[1], stp[2], cprob};
        out.k = step + 1u;
        if (k_lim == 7u && kPmaxThr > 0.0f && step == 2u && cum_pmax < kPmaxThr) { stopped = true; break; }
        if (conf_early_stop > 0.0f && step == 2u && cum_p < conf_early_stop) { stopped = true; break; }
    }
    if (!stopped && first_n < k_lim) {
        std::vector<DirectPlan*> chain2;
        chain2.reserve(12);
        for (uint32_t step = first_n; step < k_lim; ++step) {
            chain2.push_back(s.get_or_build_dfly_emb_step(true, step - 1u));
            const uint64_t corr_dst = sl.dfly_corr_all + uint64_t(step) * uint64_t(V) * 4ull;
            DirectPlan* plci = s.get_or_build_dfly_lc_step_i(step);
            plci->patch_srf(kTagSrfDflyWriteDst, 1u);
            plci->patch_addr(kTagAddrDflyCorrDst, corr_dst);
            DirectPlan* psmi = s.get_or_build_dfly_sm_step_i(step);
            psmi->patch_addr(kTagAddrSmLogitsP, corr_dst);
            psmi->patch_srf(kTagSrfSmInvT, hy4_f32_bits(inv_t));
            psmi->patch_srf(kTagSrfSmU, hy4_f32_bits(u_draws[step]));
            chain2.push_back(plci);
            chain2.push_back(psmi);
        }
        const DirectMappedXfer d2h_2[] = {
            {s.sio.va(1, s.sio.sm_tok_out), S.sm_out_tok,   k_lim * 4u},
            {s.sio.va(1, s.sio.sm_stats),   S.sm_out_stats, k_lim * 64u * 4u},
            {s.sio.va(1, s.sio.dfly_conf),  S.dfly_conf,    k_lim * 4u},
        };
        s.rt[1]->run_chain_mapped_io(chain2, {}, d2h_2);
        for (uint32_t step = first_n; step < k_lim; ++step) {
            const float* stp   = st_base + step * 64u;
            const float cprob  = 1.0f / (1.0f + std::exp(-cf_p[step]));
            const float pmax_s = (stp[0] > 1.0f) ? (1.0f / stp[0]) : 1.0f;
            cum_p *= cprob;
            cum_pmax *= pmax_s;
            out.steps[step] = {tok_p[step], stp[0], stp[1], stp[2], cprob};
            out.k = step + 1u;
            if (k_lim == 7u && kPmaxThr > 0.0f && cum_pmax < kPmaxThr * 0.35f) break;
        }
    }
    return out;
}

std::array<int32_t, 7> Hy4Flash::dfly_draft_topk_slot(uint32_t slot, int32_t anchor_tok, float inv_t,
                                                      const std::function<int32_t(int, const Hy4LogitsTopK&)>& sample_step,
                                                      uint32_t max_k, float conf_early_stop, uint32_t* out_k_draft) {
    auto& s = *impl_;
    if (!s.dfw.loaded) throw std::runtime_error("hy4: DFly2.1 weights not loaded on Card 1");
    if (slot >= s.num_slots) throw std::out_of_range("hy4: slot out of range");
    const auto& sl = s.slots[slot];
    const uint32_t anchor = sl.pos;
    if (anchor == 0) throw std::runtime_error("hy4: dfly_draft_topk_slot requires pos >= 1");
    const uint32_t source_row = sl.last_dfly_row;
    const uint32_t k_lim = std::clamp<uint32_t>(max_k, 1u, 7u);

    const uint32_t is_sparse = (anchor > 2048u) ? 1u : 0u;
    uint32_t s_idx = 4u;
    if (!is_sparse) {
        const uint32_t need_s = anchor + 7u;
        if (need_s <= 256u)       s_idx = 0u;
        else if (need_s <= 512u)  s_idx = 1u;
        else if (need_s <= 1024u) s_idx = 2u;
        else if (need_s <= 2048u) s_idx = 3u;
    }

    uint16_t* emb_dst = s.sio.host_ptr<uint16_t>(s.sio.dfly_emb);
    int32_t* pos_dst  = s.sio.host_ptr<int32_t>(s.sio.dfly_pos);
    float* chi = s.sio.host_ptr<float>(s.sio.dfly_cos_hi);
    float* shi = s.sio.host_ptr<float>(s.sio.dfly_sin_hi);
    float* clo = s.sio.host_ptr<float>(s.sio.dfly_cos_lo);
    float* slo = s.sio.host_ptr<float>(s.sio.dfly_sin_lo);

    const uint32_t V = s.cfg.vocab;
    const int32_t a_c = std::clamp<int32_t>(anchor_tok, 0, int32_t(V) - 1);
    const int32_t m_c = std::clamp<int32_t>(s.cfg.dfly_mask_token_id, 0, int32_t(V) - 1);
    std::memcpy(emb_dst, s.embed_bf16.data() + size_t(a_c) * 3072u, 3072u * 2u);
    const uint16_t* mask_emb = s.embed_bf16.data() + size_t(m_c) * 3072u;
    for (uint32_t i = 1; i < 7u; ++i) std::memcpy(emb_dst + size_t(i) * 3072u, mask_emb, 3072u * 2u);
    for (uint32_t i = 0; i < 7u; ++i) {
        const uint32_t p = anchor + i;
        pos_dst[i] = int32_t(p);
        int32_t pt = 0, ph = 0, pw = 0;
        sl.resolve_mrope_and_emb(p, pt, ph, pw);
        const double pd = double(pt);
        float* cp_hi = chi + i * 64u; float* sp_hi = shi + i * 64u;
        float* cp_lo = clo + i * 64u; float* sp_lo = slo + i * 64u;
        for (int k = 0; k < 32; ++k) {
            const double ap = pd * s.inv_freq_sp[k];
            const float cp = float(std::cos(ap)), sp = float(std::sin(ap));
            cp_hi[k] = 1.0f; sp_hi[k] = 0.0f; cp_hi[32 + k] = cp; sp_hi[32 + k] = sp;
            cp_lo[k] = cp; sp_lo[k] = sp; cp_lo[32 + k] = 1.0f; sp_lo[32 + k] = 0.0f;
        }
    }

    const auto& S = s.scr[1];
    DirectPlan* pfuse = s.get_or_build_dfly_fuse();
    pfuse->patch_addr(kTagAddrDflyTargetH, sl.h_fin_saved + uint64_t(source_row) * 3072ull * 2ull);
    std::vector<DirectPlan*> chain;
    chain.reserve(7);
    chain.push_back(pfuse);
    for (uint32_t dl = 0; dl < 5u; ++dl) {
        const uint32_t tgt_l = s.cfg.dfly_target_kv_layers[dl];
        const auto& tlc = sl.lc[tgt_l];
        DirectPlan* pl = s.get_or_build_dfly_layer(dl, s_idx);
        pl->patch_addr(kTagAddrKvCache, tlc.kv_cache);
        pl->patch_addr(kTagAddrDflyTargetSel, tlc.dfly_sel ? tlc.dfly_sel : S.idx_sel);
        pl->patch_srf(kTagSrfDflyAnchor, anchor);
        pl->patch_srf(kTagSrfDflySrcRow, source_row);
        pl->patch_srf(kTagSrfDflyIsSparse, is_sparse);
        chain.push_back(pl);
    }
    chain.push_back(s.get_or_build_dfly_lmhead());
    const DirectMappedXfer h2d_bb[] = {
        {s.sio.va(1, s.sio.dfly_emb),    S.dfly_x,    7u * 3072u * 2u},
        {s.sio.va(1, s.sio.dfly_pos),    S.pos,       7u * 4u},
        {s.sio.va(1, s.sio.dfly_cos_hi), S.cos_hi_sp, 7u * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_sin_hi), S.sin_hi_sp, 7u * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_cos_lo), S.cos_lo_sp, 7u * 64u * 4u},
        {s.sio.va(1, s.sio.dfly_sin_lo), S.sin_lo_sp, 7u * 64u * 4u},
    };
    s.rt[1]->run_chain_mapped_io(chain, h2d_bb, {});

    DirectPlan* plc = s.get_or_build_dfly_lc_step();
    DirectPlan* ptk = s.get_or_build_tk_sample_1();
    plc->patch_srf(kTagSrfDflyWriteDst, 1u);
    ptk->patch_addr(kTagAddrSmMaxP, S.argmax_val);
    ptk->patch_addr(kTagAddrSmTokIn, S.argmax_idx);
    ptk->patch_srf(kTagSrfSmInvT, hy4_f32_bits(inv_t));

    DirectPlan* step_chain[] = {plc, ptk};
    uint16_t* prev_dst = s.sio.host_ptr<uint16_t>(s.sio.dfly_prev);
    int32_t prev_tok = anchor_tok;
    std::array<int32_t, 7> out_draft{};
    uint32_t n_draft = 0;
    float cum_p = 1.0f;
    float cum_pmax = 1.0f;
    static const float kPmaxThr = []() {
        if (const char* e = std::getenv("G2E_HY4_DFLY_PMAX_THR"); e && *e)
            return std::clamp(float(std::atof(e)), 0.0f, 0.99f);
        return 0.08f;
    }();
    Hy4LogitsTopK tk;
    tk.vals.resize(6u * 256u);
    tk.idxs.resize(6u * 256u);

    for (uint32_t step = 0; step < k_lim; ++step) {
        const int32_t pc = std::clamp<int32_t>(prev_tok, 0, int32_t(V) - 1);
        std::memcpy(prev_dst, s.embed_bf16.data() + size_t(pc) * 3072u, 3072u * 2u);
        const uint64_t corr_dst = sl.dfly_corr_all + uint64_t(step) * uint64_t(V) * 4ull;
        plc->patch_srf(kTagSrfDflyStep, step);
        plc->patch_addr(kTagAddrDflySlotH, S.dfly_h + uint64_t(step) * 3072ull * 2ull);
        plc->patch_addr(kTagAddrDflyBaseLg, S.dfly_base_lg + uint64_t(step) * uint64_t(V) * 4ull);
        plc->patch_addr(kTagAddrDflyCorrDst, corr_dst);
        ptk->patch_addr(kTagAddrSmLogitsP, corr_dst);

        const DirectMappedXfer h2d_st[] = {{s.sio.va(1, s.sio.dfly_prev), S.dfly_prev, 3072u * 2u}};
        const DirectMappedXfer d2h_st[] = {
            {s.sio.va(1, s.sio.tk_val),    S.tk_part_val,  6u * 256u * 4u},
            {s.sio.va(1, s.sio.tk_idx),    S.tk_part_idx,  6u * 256u * 4u},
            {s.sio.va(1, s.sio.tk_meta),   S.tk_part_meta, 6u * 64u * 4u},
            {s.sio.va(1, s.sio.sm_stats),  S.sm_out_stats, 2u * 4u},
            {s.sio.va(1, s.sio.dfly_conf), S.dfly_conf,    7u * 4u},
        };
        s.rt[1]->run_chain_mapped_io(step_chain, h2d_st, d2h_st);

        std::memcpy(tk.vals.data(), s.sio.host_ptr<float>(s.sio.tk_val), 6u * 256u * 4u);
        std::memcpy(tk.idxs.data(), s.sio.host_ptr<int32_t>(s.sio.tk_idx), 6u * 256u * 4u);
        const float* mp = s.sio.host_ptr<float>(s.sio.tk_meta);
        float m5 = -3.402823466e+38f, m1 = -3.402823466e+38f;
        for (uint32_t p = 0; p < 6u; ++p) {
            m5 = std::max(m5, mp[p * 64u + 0u]);
            m1 = std::max(m1, mp[p * 64u + 1u]);
        }
        tk.max_m5 = m5; tk.max_m1 = m1; tk.Z = s.sio.host_ptr<float>(s.sio.sm_stats)[0];
        const float cprob = 1.0f / (1.0f + std::exp(-s.sio.host_ptr<float>(s.sio.dfly_conf)[step]));
        const float pmax_s = (tk.Z > 1.0f) ? (1.0f / tk.Z) : 1.0f;
        cum_p *= cprob;
        cum_pmax *= pmax_s;
        prev_tok = sample_step(int(step), tk);
        out_draft[step] = prev_tok;
        n_draft = step + 1u;

        if (k_lim == 7u && kPmaxThr > 0.0f) {
            if (step == 2u && cum_pmax < kPmaxThr) break;
            if (step >= 3u && cum_pmax < kPmaxThr * 0.35f) break;
        }
        if (conf_early_stop > 0.0f && step == 2u && cum_p < conf_early_stop) break;
    }
    if (out_k_draft) *out_k_draft = n_draft;
    return out_draft;
}

int32_t Hy4Flash::sample_verify_row_stoch_slot(uint32_t global_row, float inv_t, float u_draw) {
    return sample_verify_row_stoch(global_row, inv_t, u_draw);
}

int32_t Hy4Flash::sample_residual_stoch_slot(uint32_t slot, uint32_t global_row, uint32_t dfly_step,
                                             float inv_t, float u_draw, float max_q, float inv_zp, float inv_zq) {
    auto& s = *impl_;
    if (slot >= s.num_slots) throw std::out_of_range("hy4: slot out of range");
    const auto& S = s.scr[1];
    const auto& sl = s.slots[slot];
    const uint32_t V = s.cfg.vocab;
    DirectPlan* pr = s.get_or_build_sm_residual();
    pr->patch_addr(kTagAddrSmLogitsP, S.logits + uint64_t(global_row) * uint64_t(V) * 4ull);
    pr->patch_addr(kTagAddrSmLogitsQ, sl.dfly_corr_all + uint64_t(dfly_step) * uint64_t(V) * 4ull);
    pr->patch_addr(kTagAddrSmMaxP,    S.argmax_val + uint64_t(global_row) * 4ull);
    pr->patch_addr(kTagAddrSmTokIn,   S.argmax_idx + uint64_t(global_row) * 4ull);
    pr->patch_srf(kTagSrfSmInvT,  hy4_f32_bits(inv_t));
    pr->patch_srf(kTagSrfSmU,     hy4_f32_bits(u_draw));
    pr->patch_srf(kTagSrfSmMaxQ,  hy4_f32_bits(max_q));
    pr->patch_srf(kTagSrfSmInvZp, hy4_f32_bits(inv_zp));
    pr->patch_srf(kTagSrfSmInvZq, hy4_f32_bits(inv_zq));
    DirectPlan* one[] = {pr};
    const DirectMappedXfer d2h[] = {{s.sio.va(1, s.sio.sm_tok_out), S.sm_out_tok, 4u}};
    s.rt[1]->run_chain_mapped_io(one, {}, d2h);
    return s.sio.host_ptr<int32_t>(s.sio.sm_tok_out)[0];
}

std::vector<float> Hy4Flash::download_dfly_logits_step_slot(uint32_t slot, uint32_t step) const {
    const auto& s = *impl_;
    if (slot >= s.num_slots) throw std::out_of_range("hy4: slot out of range");
    const uint32_t V = s.cfg.vocab;
    std::vector<float> out(V);
    s.rt[1]->pdma_d2h_sync(s.slots[slot].dfly_corr_all + uint64_t(step) * uint64_t(V) * 4ull,
                           out.data(), uint64_t(V) * 4ull);
    return out;
}

void Hy4Flash::save_slot_state_host(uint32_t slot, uint8_t* dst) const {
    const auto& s = *impl_;
    if (slot >= s.num_slots) throw std::out_of_range("hy4: slot out of range");
    const_cast<Impl&>(s).flush_slot_c0_rollback(slot);
    const auto& sl = s.slots[slot];
    const uint32_t p = sl.pos;
    const uint32_t g_cnt = p >> 2;
    const uint32_t df_row = sl.last_dfly_row;
    if (p > 0) std::memcpy(dst, sl.tok_history.data(), size_t(p) * sizeof(int32_t));
    uint64_t card0_bytes = 0;
    for (uint32_t l = 0; l < s.split; ++l) {
        if (s.cfg.is_swa[l]) {
            card0_bytes += 2048ull * 576ull * 2ull + 2048ull * 512ull * 2ull;
        } else {
            card0_bytes += uint64_t(p) * 576ull * 2ull + uint64_t(std::min(p, 2048u)) * 512ull * 2ull +
                           uint64_t(g_cnt) * 128ull * 2ull + 4ull * 128ull * 2ull + 2ull * 64ull * 4ull;
        }
    }
    uint8_t* base0 = dst + uint64_t(p) * sizeof(int32_t);
    uint8_t* base1 = base0 + card0_bytes;
    auto chunked_d2h = [&](int c, uint64_t src_addr, uint8_t* dst_ptr, uint64_t total_b) {
        constexpr uint64_t kChunk = 16ull << 20;
        for (uint64_t off = 0; off < total_b; off += kChunk) {
            const uint64_t nb = std::min(kChunk, total_b - off);
            s.rt[c]->pdma_d2h_sync(src_addr + off, dst_ptr + off, nb);
        }
    };
    std::exception_ptr ep0, ep1;
    auto save_card = [&](int c, uint8_t* ptr, std::exception_ptr* ep) {
        try {
            const uint32_t l0 = (c == 0) ? 0u : s.split;
            const uint32_t l1 = (c == 0) ? s.split : s.cfg.num_layers;
            for (uint32_t l = l0; l < l1; ++l) {
                const auto& cl = sl.lc[l];
                if (s.cfg.is_swa[l]) {
                    const uint64_t n1 = 2048ull * 576ull * 2ull, n2 = 2048ull * 512ull * 2ull;
                    chunked_d2h(c, cl.kv_cache, ptr, n1); ptr += n1;
                    chunked_d2h(c, cl.kv_c_fast, ptr, n2); ptr += n2;
                } else {
                    const uint64_t n1 = uint64_t(p) * 576ull * 2ull;
                    const uint64_t n2 = uint64_t(std::min(p, 2048u)) * 512ull * 2ull;
                    const uint64_t n3 = uint64_t(g_cnt) * 128ull * 2ull;
                    const uint64_t n4 = 4ull * 128ull * 2ull, n5 = 2ull * 64ull * 4ull;
                    if (n1) { chunked_d2h(c, cl.kv_cache, ptr, n1); ptr += n1; }
                    if (n2) { chunked_d2h(c, cl.kv_c_fast, ptr, n2); ptr += n2; }
                    if (n3) { chunked_d2h(c, cl.idx_k_cache, ptr, n3); ptr += n3; }
                    chunked_d2h(c, cl.idx_tail_tk, ptr, n4); ptr += n4;
                    chunked_d2h(c, cl.idx_tail_cs, ptr, n5); ptr += n5;
                    if (cl.dfly_sel != 0) {
                        chunked_d2h(c, cl.dfly_sel + uint64_t(df_row) * 2048ull * 4ull, ptr, 2048ull * 4ull);
                        ptr += 2048ull * 4ull;
                    }
                }
            }
            if (c == 1) {
                const uint64_t h_src = sl.h_fin_saved ? sl.h_fin_saved : s.scr[1].h_fin;
                chunked_d2h(1, h_src + uint64_t(df_row) * 3072ull * 2ull, ptr, 3072ull * 2ull);
            }
        } catch (...) { *ep = std::current_exception(); }
    };
    std::thread t0(save_card, 0, base0, &ep0), t1(save_card, 1, base1, &ep1);
    t0.join(); t1.join();
    if (ep0) std::rethrow_exception(ep0);
    if (ep1) std::rethrow_exception(ep1);
}

void Hy4Flash::load_slot_state_host(uint32_t slot, const uint8_t* src, uint32_t p) {
    auto& s = *impl_;
    if (slot >= s.num_slots) throw std::out_of_range("hy4: slot out of range");
    if (p > s.cap) s.allocate_kv_and_gsc(p);
    auto& sl = s.slots[slot];
    const uint32_t g_cnt = p >> 2;
    sl.tok_history.resize(p);
    if (p > 0) std::memcpy(sl.tok_history.data(), src, size_t(p) * sizeof(int32_t));
    uint64_t card0_bytes = 0;
    for (uint32_t l = 0; l < s.split; ++l) {
        if (s.cfg.is_swa[l]) {
            card0_bytes += 2048ull * 576ull * 2ull + 2048ull * 512ull * 2ull;
        } else {
            card0_bytes += uint64_t(p) * 576ull * 2ull + uint64_t(std::min(p, 2048u)) * 512ull * 2ull +
                           uint64_t(g_cnt) * 128ull * 2ull + 4ull * 128ull * 2ull + 2ull * 64ull * 4ull;
        }
    }
    const uint8_t* base0 = src + uint64_t(p) * sizeof(int32_t);
    const uint8_t* base1 = base0 + card0_bytes;
    auto chunked_h2d = [&](int c, const uint8_t* src_ptr, uint64_t dst_addr, uint64_t total_b) {
        constexpr uint64_t kChunk = 16ull << 20;
        for (uint64_t off = 0; off < total_b; off += kChunk) {
            const uint64_t nb = std::min(kChunk, total_b - off);
            s.rt[c]->pdma_h2d_sync(src_ptr + off, dst_addr + off, nb);
        }
    };
    std::exception_ptr ep0, ep1;
    auto load_card = [&](int c, const uint8_t* ptr, std::exception_ptr* ep) {
        try {
            const uint32_t l0 = (c == 0) ? 0u : s.split;
            const uint32_t l1 = (c == 0) ? s.split : s.cfg.num_layers;
            for (uint32_t l = l0; l < l1; ++l) {
                const auto& cl = sl.lc[l];
                if (s.cfg.is_swa[l]) {
                    const uint64_t n1 = 2048ull * 576ull * 2ull, n2 = 2048ull * 512ull * 2ull;
                    chunked_h2d(c, ptr, cl.kv_cache, n1); ptr += n1;
                    chunked_h2d(c, ptr, cl.kv_c_fast, n2); ptr += n2;
                } else {
                    const uint64_t n1 = uint64_t(p) * 576ull * 2ull;
                    const uint64_t n2 = uint64_t(std::min(p, 2048u)) * 512ull * 2ull;
                    const uint64_t n3 = uint64_t(g_cnt) * 128ull * 2ull;
                    const uint64_t n4 = 4ull * 128ull * 2ull, n5 = 2ull * 64ull * 4ull;
                    if (n1) { chunked_h2d(c, ptr, cl.kv_cache, n1); ptr += n1; }
                    if (n2) { chunked_h2d(c, ptr, cl.kv_c_fast, n2); ptr += n2; }
                    if (n3) { chunked_h2d(c, ptr, cl.idx_k_cache, n3); ptr += n3; }
                    chunked_h2d(c, ptr, cl.idx_tail_tk, n4); ptr += n4;
                    chunked_h2d(c, ptr, cl.idx_tail_cs, n5); ptr += n5;
                    if (cl.dfly_sel != 0) {
                        chunked_h2d(c, ptr, cl.dfly_sel, 2048ull * 4ull);
                        ptr += 2048ull * 4ull;
                    }
                }
            }
            if (c == 1) {
                if (sl.h_fin_saved != 0) chunked_h2d(1, ptr, sl.h_fin_saved, 3072ull * 2ull);
                chunked_h2d(1, ptr, s.scr[1].h_fin, 3072ull * 2ull);
            }
        } catch (...) { *ep = std::current_exception(); }
    };
    std::thread t0(load_card, 0, base0, &ep0), t1(load_card, 1, base1, &ep1);
    t0.join(); t1.join();
    if (ep0) std::rethrow_exception(ep0);
    if (ep1) std::rethrow_exception(ep1);
    sl.pos = p;
    sl.last_dfly_row = 0u;
    sl.has_pending_verify = false;
    sl.pending_c0_rollback = false;
    if (slot == s.active_slot) {
        s.sync_active_slot_to_legacy();
        s.tok_history = sl.tok_history;
    }
}

bool Hy4Flash::load_slot_state_host_prefix(uint32_t slot, const uint8_t* src,
                                           uint32_t saved_pos, uint32_t restore_len) {
    auto& s = *impl_;
    if (slot >= s.num_slots || restore_len == 0u || restore_len > saved_pos) return false;
    if (restore_len == saved_pos) {
        load_slot_state_host(slot, src, saved_pos);
        return true;
    }
    if ((restore_len & 3u) != 0u || (saved_pos - restore_len) > 1536u) return false;
    if (restore_len > s.cap) s.allocate_kv_and_gsc(restore_len);

    auto& sl = s.slots[slot];
    const uint32_t g_saved = saved_pos >> 2;
    const uint32_t g_rest  = restore_len >> 2;
    sl.tok_history.resize(restore_len);
    std::memcpy(sl.tok_history.data(), src, size_t(restore_len) * sizeof(int32_t));
    uint64_t card0_bytes = 0;
    for (uint32_t l = 0; l < s.split; ++l) {
        if (s.cfg.is_swa[l]) {
            card0_bytes += 2048ull * 576ull * 2ull + 2048ull * 512ull * 2ull;
        } else {
            card0_bytes += uint64_t(saved_pos) * 576ull * 2ull + uint64_t(std::min(saved_pos, 2048u)) * 512ull * 2ull +
                           uint64_t(g_saved) * 128ull * 2ull + 4ull * 128ull * 2ull + 2ull * 64ull * 4ull;
        }
    }
    const uint8_t* base0 = src + uint64_t(saved_pos) * sizeof(int32_t);
    const uint8_t* base1 = base0 + card0_bytes;
    auto chunked_h2d = [&](int c, const uint8_t* src_ptr, uint64_t dst_addr, uint64_t total_b) {
        constexpr uint64_t kChunk = 16ull << 20;
        for (uint64_t off = 0; off < total_b; off += kChunk) {
            const uint64_t nb = std::min(kChunk, total_b - off);
            s.rt[c]->pdma_h2d_sync(src_ptr + off, dst_addr + off, nb);
        }
    };
    std::exception_ptr ep0, ep1;
    auto load_card = [&](int c, const uint8_t* ptr, std::exception_ptr* ep) {
        try {
            const uint32_t l0 = (c == 0) ? 0u : s.split;
            const uint32_t l1 = (c == 0) ? s.split : s.cfg.num_layers;
            for (uint32_t l = l0; l < l1; ++l) {
                const auto& cl = sl.lc[l];
                if (s.cfg.is_swa[l]) {
                    const uint64_t n1 = 2048ull * 576ull * 2ull, n2 = 2048ull * 512ull * 2ull;
                    chunked_h2d(c, ptr, cl.kv_cache, n1); ptr += n1;
                    chunked_h2d(c, ptr, cl.kv_c_fast, n2); ptr += n2;
                } else {
                    const uint64_t n1_s = uint64_t(saved_pos) * 576ull * 2ull;
                    const uint64_t n1_r = uint64_t(restore_len) * 576ull * 2ull;
                    const uint64_t n2_s = uint64_t(std::min(saved_pos, 2048u)) * 512ull * 2ull;
                    const uint64_t n2_r = uint64_t(std::min(restore_len, 2048u)) * 512ull * 2ull;
                    const uint64_t n3_s = uint64_t(g_saved) * 128ull * 2ull;
                    const uint64_t n3_r = uint64_t(g_rest) * 128ull * 2ull;
                    const uint64_t n4 = 4ull * 128ull * 2ull, n5 = 2ull * 64ull * 4ull;
                    if (n1_r) chunked_h2d(c, ptr, cl.kv_cache, n1_r);
                    ptr += n1_s;
                    if (n2_r) chunked_h2d(c, ptr, cl.kv_c_fast, n2_r);
                    ptr += n2_s;
                    if (n3_r) chunked_h2d(c, ptr, cl.idx_k_cache, n3_r);
                    ptr += n3_s;
                    s.rt[c]->zero_hbm_sync(cl.idx_tail_tk, n4);
                    s.rt[c]->zero_hbm_sync(cl.idx_tail_cs, n5);
                    ptr += n4 + n5;
                    if (cl.dfly_sel != 0) ptr += 2048ull * 4ull;
                }
            }
        } catch (...) {
            *ep = std::current_exception();
        }
    };
    std::thread t0(load_card, 0, base0, &ep0), t1(load_card, 1, base1, &ep1);
    t0.join(); t1.join();
    if (ep0) std::rethrow_exception(ep0);
    if (ep1) std::rethrow_exception(ep1);

    sl.pos = restore_len;
    sl.has_pending_verify = false;
    sl.pending_c0_rollback = false;
    sl.last_dfly_row = 0u;
    if (slot == s.active_slot) {
        s.sync_active_slot_to_legacy();
        s.tok_history = sl.tok_history;
    }
    return true;
}

void Hy4Flash::save_state_host(uint8_t* dst) const {
    save_slot_state_host(impl_->active_slot, dst);
}

void Hy4Flash::load_state_host(const uint8_t* src, uint32_t p) {
    load_slot_state_host(impl_->active_slot, src, p);
}

std::string Hy4Flash::engine_summary() const {
    const auto& s = *impl_;
    std::ostringstream oss;
    oss << "Hy4.1-flash PP-2 Dual-Gaudi2 (" << s.pci_ids[0] << " L0.." << (s.split - 1)
        << " [" << (double(s.weight_arena[0].size()) / double(1ull << 30)) << " GiB] / "
        << s.pci_ids[1] << " L" << s.split << ".." << (s.cfg.num_layers - 1) << "+Head"
        << " [" << (double(s.weight_arena[1].size()) / double(1ull << 30)) << " GiB])"
        << " attn=" << (s.cfg.attn_fp8 ? "FP8" : "BF16")
        << " pp=" << (s.pp_bf16 ? "BF16" : "G256-I8")
        << " engrams=" << s.engrams.size()
        << " dfly=" << (s.dfw.loaded ? (s.dfly_on ? "ON" : "OFF") : "none")
        << " cap=" << s.cap << "/" << s.max_ctx;
    return oss.str();
}

}  // namespace g2e
