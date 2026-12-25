// SPDX-License-Identifier: Apache-2.0
// Tencent Hy4.1-flash (220B-A12B, 2x Gaudi2 PP-2: C0=L0..21 / C1=L22..41+LM+DFly2.1) MME capture tool.
// Compiles one-node Synapse GEMM graphs for every required PP-2 geometry and saves verified
// descriptor dumps under tools/mme_descs_hy4/<name>/.
#include "g2e/direct_mme.hpp"
#include "g2e/graph.hpp"
#include "g2e/runtime.hpp"

#include <perf_lib_layer_params.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

using namespace g2e;
namespace fs = std::filesystem;

namespace {

struct GemmSpec {
    std::string name;
    uint64_t B = 0;  // 0 => 2D gemm, >0 => 3D batch_gemm
    uint64_t M = 0, K = 0, N = 0;
    DType a = DType::BF16;
    DType b = DType::BF16;
    DType out = DType::BF16;
    bool ta = false;
    bool tb = true;
};

std::vector<GemmSpec> make_specs() {
    const auto BF  = DType::BF16;
    const auto F8  = DType::F8;
    const auto F32 = DType::F32;
    std::vector<GemmSpec> v;
    auto add = [&](const std::string& name, uint64_t M, uint64_t K, uint64_t N,
                   DType in_dt, DType out_dt, bool tb) {
        v.push_back({name, 0, M, K, N, in_dt, in_dt, out_dt, false, tb});
    };
    auto add_bg = [&](const std::string& name, uint64_t B, uint64_t M, uint64_t K, uint64_t N,
                      DType in_dt, DType out_dt, bool ta, bool tb) {
        v.push_back({name, B, M, K, N, in_dt, in_dt, out_dt, ta, tb});
    };

    // 1. Full-layer PP-2 linear projections across decode (1,2,4,8), DFly (7), and prefill/mixed (16..2048).
    const std::vector<std::pair<uint64_t, std::string>> ts = {
        {1, "d1_"}, {2, "d2_"}, {4, "d4_"}, {7, "df7_"}, {8, "v8_"},
        {16, "pf16_"}, {32, "pf32_"}, {64, "pf64_"}, {128, "pf128_"},
        {256, "pf256_"}, {512, "pf512_"}, {1024, "pf1024_"}, {2048, "pf2048_"}
    };
    for (const auto& [T, p] : ts) {
        // MLA compression + Compressed Indexer + Engram + MoE aux + iHC projection (BF16->F32)
        add(p + "hc_proj",    T, 12288, 16,   BF,  F32, true);
        add(p + "q_a",        T, 3072, 1024,  BF,  BF,  true);
        add(p + "kv_a",       T, 3072, 576,   BF,  BF,  true);
        add(p + "idx_wq",     T, 1024, 2048,  BF,  BF,  true);
        add(p + "idx_wk",     T, 3072, 128,   BF,  BF,  true);
        add(p + "idx_wp",     T, 3072, 16,    BF,  BF,  true);
        add(p + "eng_kv",     T, 1536, 15360, BF,  BF,  true);
        add(p + "moe_gate",   T, 3072, 512,   F32, F32, true);
        add(p + "moe_pre",    T, 3072, 1536,  BF,  BF,  true);
        add(p + "moe_post",   T, 1536, 3072,  BF,  BF,  true);

        // Full 32H Sparse MLA (L0/DFly BF16 + L1..41 FP8)
        add(p + "sp_qb_bf16",   T, 1024, 8192, BF, BF, true);
        add(p + "sp_gate_bf16", T, 3072, 8192, BF, BF, true);
        add(p + "sp_o_bf16",    T, 8192, 3072, BF, BF, true);
        add(p + "sp_qb_f8",     T, 1024, 8192, F8, BF, true);
        add(p + "sp_gate_f8",   T, 3072, 8192, F8, BF, true);
        add(p + "sp_o_f8",      T, 8192, 3072, F8, BF, true);

        // Full 64H SWA MLA (FP8 default + BF16 option)
        add(p + "sw_qb_bf16",   T, 1024, 16384, BF, BF, true);
        add(p + "sw_gate_bf16", T, 3072, 16384, BF, BF, true);
        add(p + "sw_o_bf16",    T, 16384, 3072, BF, BF, true);
        add(p + "sw_qb_f8",     T, 1024, 16384, F8, BF, true);
        add(p + "sw_gate_f8",   T, 3072, 16384, F8, BF, true);
        add(p + "sw_o_f8",      T, 16384, 3072, F8, BF, true);

        // Full Dense L0 (inter=13824) + Shared Expert (inter=1536)
        add(p + "dns_gu", T, 3072,  27648, BF, BF, true);
        add(p + "dns_dn", T, 13824, 3072,  BF, BF, true);
        add(p + "sh_gu",  T, 3072,  3072,  BF, BF, true);
        add(p + "sh_dn",  T, 1536,  3072,  BF, BF, true);
    }

    // 2. Absorbed MLA per-head W_UK / W_UV batch_gemm (B=32 Sparse/DFly, B=64 SWA)
    for (const auto& [T, p] : std::vector<std::pair<uint64_t, std::string>>{
             {1, "d1_"}, {2, "d2_"}, {4, "d4_"}, {7, "df7_"}, {8, "v8_"},
             {16, "pf16_"}, {32, "pf32_"}, {64, "pf64_"}, {128, "pf128_"}, {256, "pf256_"}, {512, "pf512_"}, {1024, "pf1024_"}, {2048, "pf2048_"}}) {
        add_bg(p + "sp_qabs", 32, T, 192, 512, BF, BF, false, false);
        add_bg(p + "sp_vout", 32, T, 512, 256, BF, BF, false, true);
        add_bg(p + "sw_qabs", 64, T, 192, 512, BF, BF, false, false);
        add_bg(p + "sw_vout", 64, T, 512, 256, BF, BF, false, true);
    }

    // 3. Absorbed MLA Attention QK^T (BF16->F32 + BF16->BF16 fast prefill & decode!) and PV (BF16->BF16)
    //    3a. Sparse & DFly (32H): M = 32*QT
    for (const auto& [T, p] : std::vector<std::pair<uint64_t, std::string>>{
             {1, "d1_"}, {4, "d4_"}, {7, "df7_"}, {8, "v8_"}, {16, "pf16_"}, {32, "pf32_"}, {64, "pf64_"}}) {
        const uint64_t M = 32ull * T;
        for (uint64_t S : {256ull, 512ull, 1024ull, 2048ull}) {
            if (T <= 32) add(p + "sp_qk_" + std::to_string(S), M, 576, S, BF, F32, true);
            if (T == 4 || T == 8 || T >= 16) add(p + "sp_qk_" + std::to_string(S) + "_bf", M, 576, S, BF, BF, true);
            add(p + "sp_pv_" + std::to_string(S), M, S,   512, BF, BF,  false);
        }
    }
    // DFly2.1 extra S=2176 bucket (2048 history + 7 local draft KV)
    add("df7_sp_qk_2176", 32ull * 7ull, 576, 2176, BF, F32, true);
    add("df7_sp_pv_2176", 32ull * 7ull, 2176, 512, BF, BF,  false);
    // Sparse prefill >2048 batched gather (B=8 & B=4 2-slot SRAM ping-pong, F32 + BF16 scores!)
    add_bg("pf8b_sp_qk_2048",    8, 32, 576, 2048, BF, F32, false, true);
    add_bg("pf8b_sp_qk_2048_bf", 8, 32, 576, 2048, BF, BF,  false, true);
    add_bg("pf8b_sp_pv_2048",    8, 32, 2048, 512, BF, BF,  false, false);
    add_bg("pf4b_sp_qk_2048_bf", 4, 32, 576, 2048, BF, BF,  false, true);
    add_bg("pf4b_sp_pv_2048",    4, 32, 2048, 512, BF, BF,  false, false);

    //    3b. SWA (64H): M = 64*QT, window <= 512 (+ QT keys -> S in {256, 512, 640})
    for (const auto& [T, p] : std::vector<std::pair<uint64_t, std::string>>{
             {1, "d1_"}, {4, "d4_"}, {8, "v8_"}, {16, "pf16_"}, {32, "pf32_"}, {64, "pf64_"}, {128, "pf128_"}}) {
        const uint64_t M = 64ull * T;
        for (uint64_t S : {256ull, 512ull, 640ull}) {
            if (T <= 32) add(p + "sw_qk_" + std::to_string(S), M, 576, S, BF, F32, true);
            if (T == 4 || T == 8 || T >= 16) add(p + "sw_qk_" + std::to_string(S) + "_bf", M, 576, S, BF, BF, true);
            add(p + "sw_pv_" + std::to_string(S), M, S,   512, BF, BF,  false);
        }
    }

    // 4. 4x Compressed Indexer Scoring (16H, D=128, G = group keys up to 65536 = 256K tokens!)
    for (const auto& [T, p] : std::vector<std::pair<uint64_t, std::string>>{
             {1, "d1_"}, {4, "d4_"}, {8, "v8_"}, {16, "pf16_"}, {32, "pf32_"}, {64, "pf64_"}}) {
        const uint64_t M = 16ull * T;
        const DType out_dt = (T <= 8) ? F32 : BF;
        for (uint64_t G : {1024ull, 2048ull, 4096ull, 8192ull, 16384ull, 32768ull, 65536ull}) {
            if (T == 64 && G > 16384ull) continue;
            add(p + "idx_sc_" + std::to_string(G), M, 128, G, BF, out_dt, true);
        }
    }

    // 5. Prefill MoE Native FP8 MME GEMMs (B=[K, N] linear in HBM, tb=false!) + large moe_post
    //    Dense 16-row spacing up to 256 guarantees 1 single MME job per expert (ZERO split weight re-reads!).
    for (uint64_t M : {16ull, 32ull, 48ull, 64ull, 80ull, 96ull, 112ull, 128ull,
                       144ull, 160ull, 176ull, 192ull, 208ull, 224ull, 240ull, 256ull,
                       288ull, 320ull, 352ull, 384ull, 448ull, 512ull, 768ull, 1024ull}) {
        add("moe_w1_f8_" + std::to_string(M), M, 1536, 3072, F8, BF, false);
        add("moe_w2_f8_" + std::to_string(M), M, 1536, 1536, F8, BF, false);
    }
    add("pf4096_moe_post", 4096, 1536, 3072, BF, BF, true);

    // 6. Full Vocab LM Head on Card 1 (V = 120832, BF16 -> F32 logits, zero AllGather!)
    for (const auto& [T, p] : std::vector<std::pair<uint64_t, std::string>>{
             {1, "d1_"}, {2, "d2_"}, {4, "d4_"}, {7, "df7_"}, {8, "v8_"}, {16, "v16_"}, {32, "v32_"}}) {
        add(p + "lmhead", T, 3072, 120832, BF, F32, true);
    }

    // 7. Full DFly2.1 on Card 1 (100% local, zero cross-card sync!)
    add("df7_mlp_gu",  7, 3072, 18432,  BF, BF,  true);
    add("df7_mlp_dn",  7, 9216, 3072,   BF, BF,  true);
    add("df1_eh_proj", 1, 6144, 3072,   BF, BF,  true);
    add("df1_lc_gu",   1, 6144, 6144,   BF, BF,  true);
    add("df1_lc_dn",   1, 3072, 128,    BF, BF,  true);
    add("df1_lc_out",  1, 128,  120832, BF, F32, true);

    // 8. Hy4.1-flash Vision Tower (27L ViT-1152/4304/16H/72d + Perceive 2x2 Merger on Card 0!)
    for (uint64_t T : {256ull, 1024ull}) {
        const std::string s = std::to_string(T);
        add("vit_pe_"  + s, T, 768,  1152, BF, BF, true);
        add("vit_qkv_" + s, T, 1152, 3456, BF, BF, true);
        add("vit_o_"   + s, T, 1152, 1152, BF, BF, true);
        add("vit_fc1_" + s, T, 1152, 4304, BF, BF, true);
        add("vit_fc2_" + s, T, 4304, 1152, BF, BF, true);
    }
    for (uint64_t T : {64ull, 256ull, 1024ull}) {
        const std::string s = std::to_string(T);
        add("vit_p0_" + s, T, 4608, 4608, BF, BF, true);
        add("vit_p2_" + s, T, 4608, 3072, BF, BF, true);
    }
    for (uint64_t KV : {256ull, 1024ull}) {
        const std::string s = "256x" + std::to_string(KV);
        add_bg("vit_qk_" + s, 16, 256, 72, KV, BF, F32, false, true);
        add_bg("vit_pv_" + s, 16, 256, KV, 72, BF, BF,  false, false);
    }

    return v;
}

void ensure_capture_env(const std::string& log_dir, char** argv) {
    const char* done = std::getenv("G2E_HY4_CAPTURE_ENV");
    if (done && done[0] == '1') return;
    std::error_code ec;
    fs::remove_all(log_dir, ec);
    fs::create_directories(log_dir);
    setenv("HABANA_LOGS", log_dir.c_str(), 1);
    setenv("ENABLE_EXPERIMENTAL_FLAGS", "1", 1);
    setenv("PRINT_MME_DESCRIPTORS", "1", 1);
    setenv("ENABLE_HUGE_TENSOR_SLICING", "false", 1);
    setenv("ENABLE_HUGE_TENSOR_NON_BATCH_SLICING", "false", 1);
    setenv("ENABLE_LAYERED_PIPELINE_BRAIN", "false", 1);
    setenv("SRAM_SLICER_MAX_CAPACITY_BYTES", "0", 1);
    setenv("MME_DESCRIPTORS_CACHE_SIZE", "0", 1);
    setenv("LOG_LEVEL_ALL", "0", 1);
    setenv("LOG_LEVEL_MME_DESC_DUMP", "0", 1);
    setenv("LOG_LEVEL_MME", "0", 1);
    unsetenv("G2E_RECIPE_CACHE");
    setenv("G2E_HY4_CAPTURE_ENV", "1", 1);
    std::fflush(stdout);
    std::fflush(stderr);
    execv("/proc/self/exe", argv);
    throw std::runtime_error("hy4_mme_capture: execv self failed");
}

void clear_dir(const fs::path& d) {
    std::error_code ec;
    if (!fs::exists(d, ec)) return;
    for (const auto& e : fs::directory_iterator(d, ec)) {
        std::error_code e2;
        fs::remove_all(e.path(), e2);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_dir = std::string(G2E_SOURCE_DIR) + "/tools/mme_descs_hy4";
    std::string filter;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--filter" && i + 1 < argc) filter = argv[++i];
        else if (a[0] != '-') out_dir = a;
    }

    const fs::path log_dir = fs::path(out_dir) / "_tmp_logs";
    ensure_capture_env(log_dir.string(), argv);
    set_recipe_cache_dir("");

    const fs::path dump_dir = log_dir / "mme_debug";
    fs::create_directories(out_dir);

    Device dev;
    auto specs = make_specs();
    std::printf("[hy4_mme_capture] capturing %zu PP-2 MME geometries into %s\n", specs.size(), out_dir.c_str());

    const auto t0 = std::chrono::steady_clock::now();
    size_t done = 0, skipped = 0;
    for (const auto& sp : specs) {
        if (!filter.empty() && sp.name.find(filter) == std::string::npos) continue;
        const fs::path dst_dir = fs::path(out_dir) / sp.name;
        if (fs::exists(dst_dir) && !fs::is_empty(dst_dir)) {
            try {
                auto tmpl = MmeTemplate::load_dir(dst_dir.string());
                if (!tmpl.descs.empty()) { ++skipped; continue; }
            } catch (...) {}
        }

        clear_dir(dump_dir);

        GraphBuilder g(dev);
        if (sp.B > 0) {
            const auto a = sp.ta ? g.input("a", sp.a, {sp.B, sp.K, sp.M}) : g.input("a", sp.a, {sp.B, sp.M, sp.K});
            const auto b = sp.tb ? g.input("b", sp.b, {sp.B, sp.N, sp.K}) : g.input("b", sp.b, {sp.B, sp.K, sp.N});
            const auto c = g.input("c", sp.out, {sp.B, sp.M, sp.N});
            g.batch_gemm(a, b, c, sp.ta, sp.tb);
        } else {
            const auto a = g.input("a", sp.a, {sp.M, sp.K});
            const auto b = sp.tb ? g.input("b", sp.b, {sp.N, sp.K}) : g.input("b", sp.b, {sp.K, sp.N});
            const auto c = g.input("c", sp.out, {sp.M, sp.N});
            if (sp.a == DType::F8) {
                g.fp8_bias(a, 7, 1.0);
                g.fp8_bias(b, 7, 1.0);
                ns_Fp8Gemm::ParamsV2 p{};
                p.transpose_a = false;
                p.transpose_b = sp.tb;
                const char* guid = (sp.out == DType::F32) ? "fp8_gemm_f32" : "fp8_gemm_bf16";
                g.op(guid, {a, b, kNoTensor, kNoTensor, kNoTensor, kNoTensor, kNoTensor}, {c}, &p, sizeof(p));
            } else {
                g.gemm(a, b, c, false, sp.tb);
            }
        }
        auto r = g.compile("hy4_cap_" + sp.name);
        (void)r;

        fs::create_directories(dst_dir);
        clear_dir(dst_dir);
        size_t copied = 0;
        if (fs::exists(dump_dir)) {
            for (const auto& entry : fs::directory_iterator(dump_dir)) {
                const std::string fn = entry.path().filename().string();
                if (fn.find("mme_descriptor_dump") != std::string::npos) {
                    fs::copy_file(entry.path(), dst_dir / fn, fs::copy_options::overwrite_existing);
                    ++copied;
                }
            }
        }
        if (copied == 0) {
            std::fprintf(stderr, "ERROR: no MME descriptors emitted for %s in %s\n", sp.name.c_str(), dump_dir.c_str());
            return 1;
        }
        auto tmpl = MmeTemplate::load_dir(dst_dir.string());
        if (sp.a == DType::F8) {
            for (const auto& d : tmpl.descs) {
                const uint32_t bias = d.words[(0x298u - 8u) / 4u];
                if ((bias & 0xfu) != 7u || ((bias >> 4) & 0xfu) != 7u) {
                    std::fprintf(stderr, "ERROR: FP8 exponent bias != 7 in %s (0x%x)\n", sp.name.c_str(), bias);
                    return 2;
                }
            }
        }
        ++done;
        if (done % 25 == 0 || done == 1) {
            double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("  [%zu/%zu] %s: %zu descs, sigs=%u (%.1fs)\n",
                        done + skipped, specs.size(), sp.name.c_str(), tmpl.descs.size(), tmpl.signal_count, sec);
            std::fflush(stdout);
        }
    }

    std::error_code ec;
    fs::remove_all(log_dir, ec);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[hy4_mme_capture] DONE: captured=%zu skipped=%zu total=%.1fs\n", done, skipped, sec);
    return 0;
}
