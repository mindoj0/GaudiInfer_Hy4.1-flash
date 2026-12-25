// SPDX-License-Identifier: Apache-2.0
// Dual-Gaudi2 Direct-SCAL PP-2 parity & hardware self-test for Tencent Hy4.1-flash (g2e::Hy4Flash).
// Usage:
//   ./build/test_hy4_flash [pack.g2w] [parity4.npz] [--no-dump] [--only short|swa|sparse]
//   ./build/test_hy4_flash --full-test [pack.g2w] [model_dir] [--gen N] [--ctx C]
//   ./build/test_hy4_flash --tok-test [model_dir]
#include "g2e/direct_mme.hpp"
#include "g2e/hy4_flash.hpp"
#include "g2e/hy4_vision.hpp"
#include "g2e/tokenizer.hpp"
#include "g2e/weights.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <thread>
#include <stdexcept>
#include <string>
#include <vector>

using namespace g2e;

namespace {

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct NpyArray {
    std::string descr;
    std::vector<uint64_t> shape;
    std::vector<uint8_t> data;

    template <typename T>
    const T* ptr() const { return reinterpret_cast<const T*>(data.data()); }
    template <typename T>
    size_t count() const { return data.size() / sizeof(T); }
};

std::map<std::string, NpyArray> load_npz(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) throw std::runtime_error("cannot open npz: " + path);
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(ifs)), {});
    std::map<std::string, NpyArray> out;

    // Locate End of Central Directory (PK\x05\x06) from end of file (handles data descriptors & ZIP64 cleanly)
    size_t eocd = std::string::npos;
    const size_t min_pos = (buf.size() > 65558) ? (buf.size() - 65558) : 0;
    for (size_t i = buf.size() - 22; ; --i) {
        if (buf[i] == 0x50 && buf[i + 1] == 0x4b && buf[i + 2] == 0x05 && buf[i + 3] == 0x06) {
            eocd = i;
            break;
        }
        if (i == min_pos) break;
    }
    if (eocd == std::string::npos) throw std::runtime_error("bad npz (no EOCD)");

    uint16_t n_entries = 0;
    uint32_t cd_size = 0, cd_off = 0;
    std::memcpy(&n_entries, buf.data() + eocd + 10, 2);
    std::memcpy(&cd_size,   buf.data() + eocd + 12, 4);
    std::memcpy(&cd_off,    buf.data() + eocd + 16, 4);

    size_t pos = cd_off;
    for (uint16_t ei = 0; ei < n_entries && pos + 46 <= buf.size(); ++ei) {
        uint32_t sig = 0;
        std::memcpy(&sig, buf.data() + pos, 4);
        if (sig != 0x02014b50u) break;
        uint16_t method = 0, name_len = 0, extra_len = 0, cmt_len = 0;
        uint32_t comp_sz = 0, lfh_off = 0;
        std::memcpy(&method,    buf.data() + pos + 10, 2);
        std::memcpy(&comp_sz,   buf.data() + pos + 20, 4);
        std::memcpy(&name_len,  buf.data() + pos + 28, 2);
        std::memcpy(&extra_len, buf.data() + pos + 30, 2);
        std::memcpy(&cmt_len,   buf.data() + pos + 32, 2);
        std::memcpy(&lfh_off,   buf.data() + pos + 42, 4);
        if (method != 0) throw std::runtime_error("npz entry compressed (expected ZIP_STORED)");
        std::string fname(reinterpret_cast<const char*>(buf.data() + pos + 46), name_len);
        pos += 46 + name_len + extra_len + cmt_len;

        if (lfh_off + 30 > buf.size()) throw std::runtime_error("bad lfh offset");
        uint16_t l_name = 0, l_extra = 0;
        std::memcpy(&l_name,  buf.data() + lfh_off + 26, 2);
        std::memcpy(&l_extra, buf.data() + lfh_off + 28, 2);
        size_t data_off = size_t(lfh_off) + 30 + l_name + l_extra;
        if (data_off + comp_sz > buf.size()) throw std::runtime_error("truncated npz entry " + fname);

        if (fname.size() > 4 && fname.substr(fname.size() - 4) == ".npy") {
            std::string key = fname.substr(0, fname.size() - 4);
            const uint8_t* p = buf.data() + data_off;
            if (comp_sz < 10 || std::memcmp(p, "\x93NUMPY", 6) != 0)
                throw std::runtime_error("bad npy magic for " + fname);
            uint8_t v_maj = p[6];
            uint32_t hlen = 0;
            size_t hstart = 0;
            if (v_maj == 1) {
                uint16_t h16 = 0; std::memcpy(&h16, p + 8, 2);
                hlen = h16; hstart = 10;
            } else {
                std::memcpy(&hlen, p + 8, 4); hstart = 12;
            }
            std::string hdr(reinterpret_cast<const char*>(p + hstart), hlen);
            NpyArray arr;
            size_t dpos = hdr.find("'descr'");
            if (dpos != std::string::npos) {
                size_t q1 = hdr.find('\'', dpos + 7);
                size_t q2 = hdr.find('\'', q1 + 1);
                arr.descr = hdr.substr(q1 + 1, q2 - q1 - 1);
            }
            size_t spos = hdr.find("'shape'");
            if (spos != std::string::npos) {
                size_t p1 = hdr.find('(', spos);
                size_t p2 = hdr.find(')', p1);
                std::string sstr = hdr.substr(p1 + 1, p2 - p1 - 1);
                size_t cur = 0;
                while (cur < sstr.size()) {
                    while (cur < sstr.size() && (sstr[cur] == ' ' || sstr[cur] == ',')) ++cur;
                    if (cur >= sstr.size()) break;
                    size_t nxt = cur;
                    while (nxt < sstr.size() && std::isdigit(static_cast<unsigned char>(sstr[nxt]))) ++nxt;
                    if (nxt > cur) arr.shape.push_back(std::stoull(sstr.substr(cur, nxt - cur)));
                    cur = nxt;
                }
            }
            size_t payload = hstart + hlen;
            arr.data.assign(p + payload, p + comp_sz);
            out.emplace(std::move(key), std::move(arr));
        }
    }
    return out;
}

struct Metrics {
    double cos = 0.0;
    double max_abs = 0.0;
    double rel_l2 = 0.0;
};

Metrics compare_f32(const float* a, const float* b, size_t n) {
    double dot = 0, na = 0, nb = 0, diff2 = 0, mabs = 0;
    for (size_t i = 0; i < n; ++i) {
        const double va = double(a[i]), vb = double(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        const double d = std::abs(va - vb);
        if (d > mabs) mabs = d;
        diff2 += d * d;
    }
    Metrics m;
    m.cos = (na > 0 && nb > 0) ? (dot / std::sqrt(na * nb)) : 0.0;
    m.max_abs = mabs;
    m.rel_l2 = (nb > 0) ? std::sqrt(diff2 / nb) : 0.0;
    return m;
}

Metrics compare_bf16(const uint16_t* a, const uint16_t* b, size_t n) {
    double dot = 0, na = 0, nb = 0, diff2 = 0, mabs = 0;
    for (size_t i = 0; i < n; ++i) {
        const double va = double(bf16_to_f32(a[i])), vb = double(bf16_to_f32(b[i]));
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        const double d = std::abs(va - vb);
        if (d > mabs) mabs = d;
        diff2 += d * d;
    }
    Metrics m;
    m.cos = (na > 0 && nb > 0) ? (dot / std::sqrt(na * nb)) : 0.0;
    m.max_abs = mabs;
    m.rel_l2 = (nb > 0) ? std::sqrt(diff2 / nb) : 0.0;
    return m;
}

int32_t cpu_argmax(const float* v, size_t n) {
    int32_t bi = 0;
    float bv = -3.4e38f;
    for (size_t i = 0; i < n; ++i) {
        if (v[i] > bv) { bv = v[i]; bi = int32_t(i); }
    }
    return bi;
}

void print_layer_dumps(const char* tag, const Hy4Flash& m, const uint16_t* ref_layers, const uint16_t* ref_hfin,
                       uint32_t L) {
    const auto& ds = m.dumps();
    for (uint32_t l = 0; l < L && l < ds.size(); ++l) {
        auto ml = compare_bf16(ds[l].data(), ref_layers + size_t(l) * 12288u, 12288u);
        std::printf("  [%s L%u] cos=%.6f rel_l2=%.5f max_abs=%.4f\n", tag, l, ml.cos, ml.rel_l2, ml.max_abs);
    }
    if (!m.dump_h_final().empty() && ref_hfin) {
        auto mh = compare_bf16(m.dump_h_final().data(), ref_hfin, 3072u);
        std::printf("  [%s h_fin] cos=%.6f rel_l2=%.5f max_abs=%.4f\n", tag, mh.cos, mh.rel_l2, mh.max_abs);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string pack_path = "packs/hy41-flash-parity4.g2w";
    std::string npz_path  = "tests/hy4_golden/parity4.npz";
    std::string model_dir = "/models/Hy4.1-flash";
    std::string only;
    bool do_dump = true;
    bool full_test = false;
    bool tok_test = false;
    bool prof_sweep = false;
    bool op_prof = false;
    bool ab_sparse = false;
    bool mb_test = false;
    bool vit_test = false;
    uint32_t gen_n = 64u;
    uint32_t max_ctx = 8192u;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--no-dump") do_dump = false;
        else if (a == "--full-test") full_test = true;
        else if (a == "--tok-test") tok_test = true;
        else if (a == "--profile-sweep") prof_sweep = true;
        else if (a == "--op-prof") op_prof = true;
        else if (a == "--ab-sparse") ab_sparse = true;
        else if (a == "--mb-test") mb_test = true;
        else if (a == "--vit-test") vit_test = true;
        else if (a == "--gen" && i + 1 < argc) gen_n = uint32_t(std::stoul(argv[++i]));
        else if (a == "--ctx" && i + 1 < argc) max_ctx = uint32_t(std::stoul(argv[++i]));
        else if (a == "--only" && i + 1 < argc) only = argv[++i];
        else if (a.ends_with(".g2w")) pack_path = a;
        else if (a.ends_with(".npz")) npz_path = a;
        else if (!a.empty() && a[0] != '-') model_dir = a;
    }

    if (vit_test) {
        std::printf("[test_hy4_flash --vit-test] pack=%s golden=%s\n", pack_path.c_str(), npz_path.c_str());
        DirectRuntime::ensure_scal_config();
        auto pcis = DirectRuntime::enumerate_gaudi2_pci();
        if (pcis.empty()) throw std::runtime_error("no Gaudi2 found");
        DirectRuntime rt0(pcis[0]);
        WeightPack wp(pack_path);
        Hy4Vision vit(rt0, wp);
        auto npz = load_npz(npz_path);
        bool ok = true;

        auto run_one = [&](const char* name, const char* rgb_k, const char* feat_k, const char* meta_k) {
            const auto& rgb = npz.at(rgb_k);
            const auto& ref = npz.at(feat_k);
            const auto& meta = npz.at(meta_k);
            const int h = int(rgb.shape[0]), w = int(rgb.shape[1]);
            const int* mp = meta.ptr<int32_t>();
            auto img = preprocess_hy4_image(rgb.ptr<uint8_t>(), w, h, vit.config());
            auto out_bf = vit.encode_to_host(img);
            std::vector<float> out_f32(out_bf.size());
            for (size_t i = 0; i < out_bf.size(); ++i) out_f32[i] = bf16_to_f32(out_bf[i]);
            const size_t n_ref = ref.count<float>();
            bool dim_ok = (int(img.resized_h) == mp[0] && int(img.resized_w) == mp[1] &&
                           int(img.grid_h) == mp[2] && int(img.grid_w) == mp[3] &&
                           out_f32.size() == n_ref);
            auto m = dim_ok ? compare_f32(out_f32.data(), ref.ptr<float>(), n_ref) : Metrics{};
            const bool pass = dim_ok && (m.cos >= 0.999);
            std::printf("  [%s %dx%d -> %ux%u grid=%ux%u tok=%u] cos=%.6f rel_l2=%.5f max_abs=%.4f (%.2f ms) %s\n",
                        name, w, h, img.resized_w, img.resized_h, img.grid_w, img.grid_h, img.tokens(),
                        m.cos, m.rel_l2, m.max_abs, vit.last_ms(), pass ? "PASS" : "FAIL");
            return pass;
        };
        ok = run_one("img1_320x224", "img1_rgb", "img1_feat", "img1_meta") && ok;
        ok = run_one("img2_640x480", "img2_rgb", "img2_feat", "img2_meta") && ok;

        // Also benchmark a real 1920x1080 HD screenshot latency on Card 0!
        std::vector<uint8_t> hd_rgb(1920u * 1080u * 3u, 128u);
        auto hd_img = preprocess_hy4_image(hd_rgb.data(), 1920, 1080, vit.config());
        (void)vit.encode_to_host(hd_img);
        (void)vit.encode_to_host(hd_img);
        std::printf("  [bench 1920x1080 -> %ux%u grid=%ux%u patches=%u tok=%u] %.2f ms\n",
                    hd_img.resized_w, hd_img.resized_h, hd_img.grid_w, hd_img.grid_h,
                    hd_img.grid_h * hd_img.grid_w, hd_img.tokens(), vit.last_ms());

        std::printf("\n[test_hy4_flash --vit-test] OVERALL: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }

    if (tok_test) {
        Tokenizer tok(model_dir + "/tokenizer.json");
        std::string line;
        while (std::getline(std::cin, line)) {
            // Unescape \n and \r for multi-line test strings
            std::string s;
            for (size_t i = 0; i < line.size(); ++i) {
                if (line[i] == '\\' && i + 1 < line.size()) {
                    if (line[i + 1] == 'n') { s.push_back('\n'); ++i; continue; }
                    if (line[i + 1] == 'r') { s.push_back('\r'); ++i; continue; }
                    if (line[i + 1] == 't') { s.push_back('\t'); ++i; continue; }
                }
                s.push_back(line[i]);
            }
            auto ids = tok.encode(s, true);
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i) std::putchar(',');
                std::printf("%d", ids[i]);
            }
            std::putchar('\n');
        }
        return 0;
    }

    if (ab_sparse) {
        if (pack_path == "packs/hy41-flash-parity4.g2w") pack_path = "packs/hy41-flash.g2w";
        const uint32_t cap_max = std::max<uint32_t>(max_ctx, 20480u);
        Tokenizer tok(model_dir + "/tokenizer.json");
        WeightPack wp(pack_path);
        Hy4Flash model(wp, cap_max, cap_max);
        // Build realistic ~16K technical code/prose Needle-In-A-Haystack prompt (NEVER chop off question/assistant tag!)
        std::ifstream src_f("src/hy4_flash.cpp");
        std::string code((std::istreambuf_iterator<char>(src_f)), {});
        std::string body = code.substr(0, 14000)
            + "\n// IMPORTANT NEEDLE FACT: The secret calibration code for Gaudi2 node X7 is GAMMA-49182-DELTA.\n"
            + code.substr(14000, 34000);
        const std::string prompt_str =
            "<\xef\xbd\x9chy_start:opensource\xef\xbd\x9c>system<\xef\xbd\x9chy_middle:opensource\xef\xbd\x9c>"
            "<\xef\xbd\x9creasoning_mode:opensource\xef\xbd\x9c>reasoning_effort:no_think<\xef\xbd\x9chy_end:opensource\xef\xbd\x9c>"
            "<\xef\xbd\x9chy_start:opensource\xef\xbd\x9c>user<\xef\xbd\x9chy_middle:opensource\xef\xbd\x9c>"
            + body + "\nWhat is the exact secret calibration code for Gaudi2 node X7 mentioned in the file above? Reply with the code only."
            "<\xef\xbd\x9chy_end:opensource\xef\xbd\x9c>"
            "<\xef\xbd\x9chy_start:opensource\xef\xbd\x9c>assistant<\xef\xbd\x9chy_middle:opensource\xef\xbd\x9c><think:opensource></think:opensource>";
        auto ptoks = tok.encode(prompt_str, true);
        std::printf("[ab-sparse] prompt=%zu tokens\n", ptoks.size());

        // A: Exact per-token sparse (B=8)
        model.set_sparse_tile16(false);
        model.reset();
        auto lg_exact = model.forward(ptoks, true);
        const double ms_exact = model.last_ms();
        const int32_t am_exact = cpu_argmax(lg_exact.data(), model.config().vocab);
        std::vector<int32_t> gen_exact = {am_exact};
        int32_t cur = am_exact;
        for (int s = 1; s < 24; ++s) { cur = model.forward_argmax(std::span<const int32_t>(&cur, 1)); gen_exact.push_back(cur); }

        // B: QT=16 Tile-Max sparse
        model.set_sparse_tile16(true);
        model.reset();
        auto lg_t16 = model.forward(ptoks, true);
        const double ms_t16 = model.last_ms();
        const int32_t am_t16 = cpu_argmax(lg_t16.data(), model.config().vocab);
        std::vector<int32_t> gen_t16 = {am_t16};
        cur = am_t16;
        for (int s = 1; s < 24; ++s) { cur = model.forward_argmax(std::span<const int32_t>(&cur, 1)); gen_t16.push_back(cur); }

        auto m = compare_f32(lg_t16.data(), lg_exact.data(), model.config().vocab);
        size_t same = 0;
        for (size_t i = 0; i < gen_exact.size(); ++i) if (gen_exact[i] == gen_t16[i]) ++same;
        std::printf("[ab-sparse 16K] exact=%.1fms (%.0f tok/s) vs QT16=%.1fms (%.0f tok/s)\n",
                    ms_exact, double(ptoks.size()) * 1000.0 / ms_exact,
                    ms_t16, double(ptoks.size()) * 1000.0 / ms_t16);
        std::printf("[ab-sparse 16K] cos=%.6f rel_l2=%.5f max_abs=%.4f argmax: QT16=%d exact=%d (%s) | gen24=%zu/24\n",
                    m.cos, m.rel_l2, m.max_abs, am_t16, am_exact, (am_t16 == am_exact) ? "EXACT" : "DIFF", same);
        std::printf("[exact text]: %s\n", tok.decode(gen_exact, false).c_str());
        std::printf("[QT16  text]: %s\n", tok.decode(gen_t16, false).c_str());
        return (m.cos >= 0.999 && am_t16 == am_exact) ? 0 : 1;
    }

    if (op_prof) {
        if (pack_path == "packs/hy41-flash-parity4.g2w") pack_path = "packs/hy41-flash.g2w";
        const uint32_t cap_max = std::max<uint32_t>(max_ctx, 65536u);
        WeightPack wp(pack_path);
        Hy4Flash model(wp, cap_max, cap_max);
        model.debug_op_profile();
        return 0;
    }

    if (prof_sweep) {
        if (pack_path == "packs/hy41-flash-parity4.g2w") pack_path = "packs/hy41-flash.g2w";
        const uint32_t cap_max = std::max<uint32_t>(max_ctx, 135168u);
        std::printf("[profile-sweep] pack=%s cap=%u\n", pack_path.c_str(), cap_max);
        WeightPack wp(pack_path);
        Hy4Flash model(wp, cap_max, cap_max);
        std::printf("[engine] %s\n", model.engine_summary().c_str());

        // Synthetic non-trivial prompt tokens (no EOS/pad)
        std::vector<int32_t> toks(131072u);
        for (size_t i = 0; i < toks.size(); ++i) toks[i] = int32_t(1000 + (i * 131 + 17) % 80000);

        // Incremental 1K..128K prefill sweep with live decode probe at milestones!
        model.reset();
        const uint32_t milestones[] = {1024u, 4096u, 16384u, 65536u, 131072u};
        uint32_t cur = 0;
        for (uint32_t target : milestones) {
            const uint32_t pnow = model.position();
            const uint32_t add = (target > pnow) ? (target - pnow) : 0u;
            if (add == 0u) continue;
            auto t0 = std::chrono::steady_clock::now();
            int32_t anchor = model.forward_argmax(std::span<const int32_t>(toks.data() + pnow, add));
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            cur = model.position();
            std::printf("[PF -> %6u (+%5u)] %.1f ms (%.0f tok/s)\n", cur, add, ms, double(add) * 1000.0 / ms);

            // Probe 4 rounds of DFly2.1 draft + verify8 + T=1 decode at this context!
            if (model.dfly_enabled()) {
                double d_ms = 0, v_ms = 0;
                for (int r = 0; r < 4; ++r) {
                    auto a0 = std::chrono::steady_clock::now();
                    auto dr = model.dfly_draft(anchor);
                    auto a1 = std::chrono::steady_clock::now();
                    std::array<int32_t, 8> blk{};
                    blk[0] = anchor;
                    for (int k = 0; k < 7; ++k) blk[k + 1] = dr[k];
                    auto ver = model.verify_block(blk, false);
                    auto a2 = std::chrono::steady_clock::now();
                    model.commit_verify(1u);
                    anchor = ver.argmax[0];
                    if (r >= 1) {
                        d_ms += std::chrono::duration<double, std::milli>(a1 - a0).count();
                        v_ms += std::chrono::duration<double, std::milli>(a2 - a1).count();
                    }
                }
                double v4_ms = 0, v2_ms = 0;
                for (int r = 0; r < 4; ++r) {
                    std::array<int32_t, 4> blk4{anchor, anchor, anchor, anchor};
                    auto a0 = std::chrono::steady_clock::now();
                    auto ver4 = model.verify_block(blk4, false);
                    auto a1 = std::chrono::steady_clock::now();
                    model.commit_verify(1u);
                    anchor = ver4.argmax[0];
                    if (r >= 1) v4_ms += std::chrono::duration<double, std::milli>(a1 - a0).count();
                }
                for (int r = 0; r < 4; ++r) {
                    std::array<int32_t, 2> blk2{anchor, anchor};
                    auto a0 = std::chrono::steady_clock::now();
                    auto ver2 = model.verify_block(blk2, false);
                    auto a1 = std::chrono::steady_clock::now();
                    model.commit_verify(1u);
                    anchor = ver2.argmax[0];
                    if (r >= 1) v2_ms += std::chrono::duration<double, std::milli>(a1 - a0).count();
                }
                double t1_ms = 0;
                for (int r = 0; r < 4; ++r) {
                    auto a0 = std::chrono::steady_clock::now();
                    anchor = model.forward_argmax(std::span<const int32_t>(&anchor, 1));
                    auto a1 = std::chrono::steady_clock::now();
                    if (r >= 1) t1_ms += std::chrono::duration<double, std::milli>(a1 - a0).count();
                }
                std::printf("[DEC @ %6u] dfly_draft=%.2f ms, verify8=%.2f ms (rnd=%.2f), verify4=%.2f ms, verify2=%.2f ms | T=1=%.2f ms (%.1f tok/s)\n",
                            cur, d_ms / 3.0, v_ms / 3.0, (d_ms + v_ms) / 3.0, v4_ms / 3.0, v2_ms / 3.0, t1_ms / 3.0, 3000.0 / t1_ms);
            }
            std::fflush(stdout);
        }
        return 0;
    }

    if (full_test) {
        if (pack_path == "packs/hy41-flash-parity4.g2w") pack_path = "packs/hy41-flash.g2w";
        std::printf("[test_hy4_flash --full-test] pack=%s model_dir=%s gen=%u ctx=%u\n",
                    pack_path.c_str(), model_dir.c_str(), gen_n, max_ctx);
        Tokenizer tok(model_dir + "/tokenizer.json");
        WeightPack wp(pack_path);
        Hy4Flash model(wp, max_ctx, std::min<uint32_t>(max_ctx, 8192u));
        std::printf("[engine] %s\n", model.engine_summary().c_str());

        auto run_case = [&](const char* name, const std::vector<int32_t>& prompt, uint32_t n_gen) -> bool {
            std::printf("\n=== FULL TEST: %s (prompt=%zu tok, gen=%u tok) ===\n", name, prompt.size(), n_gen);
            // 1. Baseline T=1 greedy
            model.reset();
            auto t0 = std::chrono::steady_clock::now();
            int32_t cur = model.forward_argmax(prompt);
            double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            std::vector<int32_t> ref_gen;
            ref_gen.reserve(n_gen);
            ref_gen.push_back(cur);
            auto td0 = std::chrono::steady_clock::now();
            for (uint32_t step = 1; step < n_gen; ++step) {
                cur = model.forward_argmax(std::span<const int32_t>(&cur, 1));
                ref_gen.push_back(cur);
                if (cur == model.config().eos_token_id) break;
            }
            double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            std::printf("[T=1] pf=%.1f ms (%.0f tok/s) | dec %zu tok in %.1f ms (%.1f tok/s, %.2f ms/tok)\n",
                        pf_ms, double(prompt.size()) * 1000.0 / pf_ms,
                        ref_gen.size(), dec_ms,
                        (ref_gen.size() > 1 ? double(ref_gen.size() - 1) : 1.0) * 1000.0 / std::max(dec_ms, 1e-3),
                        dec_ms / std::max<size_t>(1, ref_gen.size() - 1));
            std::printf("[T=1 text]: %s\n", tok.decode(ref_gen, false).c_str());

            if (!model.dfly_enabled()) {
                std::printf("[DFly2.1] not loaded/enabled, skipping DFly parity\n");
                return true;
            }

            // 2. DFly2.1 speculative greedy (MUST BE 100% BIT-IDENTICAL TOKEN SEQUENCE!)
            model.reset();
            auto df_t0 = std::chrono::steady_clock::now();
            int32_t anchor = model.forward_argmax(prompt);
            double df_pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - df_t0).count();
            std::vector<int32_t> df_gen;
            df_gen.reserve(n_gen + 8u);
            df_gen.push_back(anchor);
            uint32_t rounds = 0, offered = 0, accepted = 0;
            double draft_ms_sum = 0.0, verify_ms_sum = 0.0, commit_ms_sum = 0.0;
            std::array<uint32_t, 7> step_hit{}, step_tot{};
            std::array<double, 7> step_conf_hit{}, step_conf_miss{};
            auto df_d0 = std::chrono::steady_clock::now();
            while (df_gen.size() < ref_gen.size() && anchor != model.config().eos_token_id) {
                std::array<float, 7> conf{};
                auto a0 = std::chrono::steady_clock::now();
                auto dr = model.dfly_draft(anchor, 0xFFFFFFFFu, &conf);
                auto a1 = std::chrono::steady_clock::now();
                std::array<int32_t, 8> blk{};
                blk[0] = anchor;
                for (int i = 0; i < 7; ++i) blk[i + 1] = dr[i];
                auto ver = model.verify_block(blk, false);
                auto a2 = std::chrono::steady_clock::now();
                uint32_t n_acc = 0;
                while (n_acc < 7u && ver.argmax[n_acc] == dr[n_acc]) ++n_acc;
                for (uint32_t i = 0; i <= std::min<uint32_t>(n_acc, 6u); ++i) {
                    step_tot[i]++;
                    if (i < n_acc) { step_hit[i]++; step_conf_hit[i] += conf[i]; }
                    else           { step_conf_miss[i] += conf[i]; }
                }
                model.commit_verify(n_acc + 1u);
                auto a3 = std::chrono::steady_clock::now();

                draft_ms_sum  += std::chrono::duration<double, std::milli>(a1 - a0).count();
                verify_ms_sum += std::chrono::duration<double, std::milli>(a2 - a1).count();
                commit_ms_sum += std::chrono::duration<double, std::milli>(a3 - a2).count();
                ++rounds;
                offered += 7u;
                accepted += n_acc;

                for (uint32_t i = 0; i < n_acc && df_gen.size() < ref_gen.size(); ++i) {
                    df_gen.push_back(dr[i]);
                    if (dr[i] == model.config().eos_token_id) { anchor = dr[i]; break; }
                }
                if (anchor != model.config().eos_token_id && df_gen.size() < ref_gen.size()) {
                    int32_t bonus = ver.argmax[n_acc];
                    df_gen.push_back(bonus);
                    anchor = bonus;
                }
            }
            double df_dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - df_d0).count();

            size_t mismatches = 0;
            for (size_t i = 0; i < std::min(ref_gen.size(), df_gen.size()); ++i) {
                if (ref_gen[i] != df_gen[i]) {
                    if (mismatches < 5) {
                        std::printf("  MISMATCH at tok %zu: ref=%d (%s) vs dfly=%d (%s)\n",
                                    i, ref_gen[i], tok.token_bytes(ref_gen[i]).c_str(),
                                    df_gen[i], tok.token_bytes(df_gen[i]).c_str());
                    }
                    ++mismatches;
                }
            }
            if (ref_gen.size() != df_gen.size()) ++mismatches;
            const double tok_per_rnd = rounds ? double(accepted + rounds) / double(rounds) : 0.0;
            std::printf("[DFly2.1] pf=%.1f ms | dec %zu tok in %.1f ms (%.1f tok/s) | rounds=%u accept=%u/%u (%.1f%%, %.2f tok/rnd)\n",
                        df_pf_ms, df_gen.size(), df_dec_ms,
                        (df_gen.size() > 1 ? double(df_gen.size() - 1) : 1.0) * 1000.0 / std::max(df_dec_ms, 1e-3),
                        rounds, accepted, offered, offered ? 100.0 * double(accepted) / double(offered) : 0.0, tok_per_rnd);
            std::printf("  [breakdown/round] draft=%.2f ms, verify=%.2f ms, commit=%.2f ms\n",
                        rounds ? draft_ms_sum / rounds : 0.0,
                        rounds ? verify_ms_sum / rounds : 0.0,
                        rounds ? commit_ms_sum / rounds : 0.0);
            std::printf("  [conf calib]");
            for (int i = 0; i < 7; ++i) {
                if (step_tot[i] == 0) continue;
                const uint32_t miss = step_tot[i] - step_hit[i];
                std::printf(" s%d:%.0f%%(h=%.2f/m=%.2f)", i,
                            100.0 * double(step_hit[i]) / double(step_tot[i]),
                            step_hit[i] ? step_conf_hit[i] / step_hit[i] : 0.0,
                            miss ? step_conf_miss[i] / miss : 0.0);
            }
            std::printf("\n");
            std::printf("[DFly2.1 parity]: %s (%zu mismatches)\n", mismatches == 0 ? "EXACT 100%" : "FAIL", mismatches);
            return mismatches == 0;
        };

        // Case 1: Short coherent prompt (< 2048 -> dense DFly attention)
        const std::string p_short_str =
            "<\xef\xbd\x9chy_start:opensource\xef\xbd\x9c>system<\xef\xbd\x9chy_middle:opensource\xef\xbd\x9c>"
            "<\xef\xbd\x9creasoning_mode:opensource\xef\xbd\x9c>reasoning_effort:no_think<\xef\xbd\x9chy_end:opensource\xef\xbd\x9c>"
            "<\xef\xbd\x9chy_start:opensource\xef\xbd\x9c>user<\xef\xbd\x9chy_middle:opensource\xef\xbd\x9c>"
            "Write a clean C++ function implementing binary search on a sorted vector<int> and explain its time complexity briefly."
            "<\xef\xbd\x9chy_end:opensource\xef\xbd\x9c>"
            "<\xef\xbd\x9chy_start:opensource\xef\xbd\x9c>assistant<\xef\xbd\x9chy_middle:opensource\xef\xbd\x9c><think:opensource></think:opensource>";
        bool ok = run_case("short_code", tok.encode(p_short_str, true), gen_n);

        // Case 2: Long prompt (> 2048 -> Sparse 4x Compressed Indexer + dfly_sel reuse + idx_tail rollback!)
        std::string filler =
            "The Intel Gaudi2 accelerator features 24 Tensor Processor Cores (TPCs) and 2 Matrix Multiplication Engines (MMEs) "
            "backed by 48 MiB of on-die SRAM and 96 GiB of HBM2E memory delivering 2.45 TB/s bandwidth. ";
        std::string long_body;
        while (long_body.size() < 12000) long_body += filler;
        const std::string p_long_str =
            "<\xef\xbd\x9chy_start:opensource\xef\xbd\x9c>system<\xef\xbd\x9chy_middle:opensource\xef\xbd\x9c>"
            "<\xef\xbd\x9creasoning_mode:opensource\xef\xbd\x9c>reasoning_effort:no_think<\xef\xbd\x9chy_end:opensource\xef\xbd\x9c>"
            "<\xef\xbd\x9chy_start:opensource\xef\xbd\x9c>user<\xef\xbd\x9chy_middle:opensource\xef\xbd\x9c>"
            + long_body + "\nSummarize the key hardware specifications mentioned above in two bullet points."
            "<\xef\xbd\x9chy_end:opensource\xef\xbd\x9c>"
            "<\xef\xbd\x9chy_start:opensource\xef\xbd\x9c>assistant<\xef\xbd\x9chy_middle:opensource\xef\xbd\x9c><think:opensource></think:opensource>";
        auto long_toks = tok.encode(p_long_str, true);
        if (long_toks.size() + gen_n + 16u <= max_ctx) {
            ok = run_case("sparse_gt2048", long_toks, gen_n) && ok;
        }

        // Case 3: Snapshot save/load + immediate DFly2.1 resume parity!
        if (model.dfly_enabled()) {
            std::printf("\n=== FULL TEST: Snapshot Save/Load + DFly2.1 Resume ===\n");
            auto sp_toks = tok.encode(p_short_str, true);
            model.reset();
            int32_t a0 = model.forward_argmax(sp_toks);
            std::vector<uint8_t> snap(model.state_bytes(model.position()));
            model.save_state_host(snap.data());
            const uint32_t saved_pos = model.position();
            auto dr_orig = model.dfly_draft(a0);

            model.reset();
            model.load_state_host(snap.data(), saved_pos);
            auto dr_rest = model.dfly_draft(a0);
            bool snap_ok = (dr_orig == dr_rest);
            std::printf("[snapshot DFly resume] bytes=%.2f MiB, match=%s\n",
                        double(snap.size()) / double(1ull << 20), snap_ok ? "EXACT" : "DIFF");
            ok = ok && snap_ok;
        }

        std::printf("\n[test_hy4_flash --full-test] OVERALL: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }

    if (mb_test) {
        std::printf("[test_hy4_flash --mb-test] pack=%s (multi-slot + C=4 batched verify + mixed P+D + 2-MB async PP-2 + HBM clone)\n",
                    pack_path.c_str());
        WeightPack wp(pack_path);
        Hy4Flash model(wp, /*max_context=*/4096, /*init_cap=*/4096, /*num_slots=*/4);
        const uint32_t V = model.config().vocab;
        bool ok = true;

        auto make_seq = [](uint32_t seed, size_t n) {
            std::vector<int32_t> v(n);
            uint32_t x = seed;
            for (size_t i = 0; i < n; ++i) {
                x = x * 1664525u + 1013904223u;
                v[i] = int32_t(100u + (x % 50000u));
            }
            return v;
        };

        // 4 distinct contexts spanning EVERY attention regime:
        //   Slot 0: 24 tokens (SWA dense + Sparse dense)
        //   Slot 1: 540 tokens (SWA ring >512 + Sparse dense)
        //   Slot 2: 2060 tokens (SWA ring >512 + Sparse >2048!)
        //   Slot 3: 600 tokens (for Mixed P+D prefill chunk & HBM prefix clone!)
        const auto p0 = make_seq(11, 24);
        const auto p1 = make_seq(22, 540);
        const auto p2 = make_seq(33, 2060);
        const auto d0 = make_seq(101, 8);
        const auto d1 = make_seq(202, 4);
        const auto d2 = make_seq(303, 8);
        const auto p3_a = make_seq(44, 520);
        const auto p3_b = make_seq(55, 112);

        // Compute solo C=1 ground truth for each sequence on slot 0!
        auto run_solo_ref = [&](const std::vector<int32_t>& pre, const std::vector<int32_t>& ver) {
            model.set_active_slot(0);
            model.reset_slot(0);
            (void)model.forward_argmax(pre);
            return model.verify_block(ver, /*want_logits=*/true);
        };
        const auto ref0 = run_solo_ref(p0, d0);
        const auto ref1 = run_solo_ref(p1, d1);
        const auto ref2 = run_solo_ref(p2, d2);
        std::vector<float> ref3_lg;
        int32_t ref3_am = -1;
        {
            model.set_active_slot(0);
            model.reset_slot(0);
            (void)model.forward_argmax(p3_a);
            ref3_lg = model.forward(p3_b, true);
            ref3_am = cpu_argmax(ref3_lg.data(), V);
        }

        // Now populate slots 0, 1, 2, 3 simultaneously in HBM!
        model.reset_slot(0); model.set_active_slot(0); (void)model.forward_argmax(p0);
        model.reset_slot(1); model.set_active_slot(1); (void)model.forward_argmax(p1);
        model.reset_slot(2); model.set_active_slot(2); (void)model.forward_argmax(p2);
        model.reset_slot(3); model.set_active_slot(3); (void)model.forward_argmax(p3_a);

        // TEST A: Mixed Prefill+Decode + Multi-Slot Packed MicroBatch (T_pad = 128):
        //   Slice 0: Slot 0 verify8 (SWA dense + Sparse dense)
        //   Slice 1: Slot 1 verify4 (SWA ring  + Sparse dense)
        //   Slice 2: Slot 2 verify8 (SWA ring  + Sparse >2048!)
        //   Slice 3: Slot 3 prefill 112 tok (SWA ring + Sparse dense, want_last_logit=true!)
        std::printf("\n=== MB TEST A: Unified Mixed P+D (3x Verify [dense/ring/sparse>2K] + 1x PF 112 tok) ===\n");
        std::vector<Hy4MbSlice> mix_slices;
        mix_slices.push_back({0u, d0, 0, 0, /*is_verify=*/true,  false});
        mix_slices.push_back({1u, d1, 0, 0, /*is_verify=*/true,  false});
        mix_slices.push_back({2u, d2, 0, 0, /*is_verify=*/true,  false});
        mix_slices.push_back({3u, p3_b, 0, 0, /*is_verify=*/false, /*want_last_logit=*/true});
        auto mb = model.prepare_microbatch(0, std::move(mix_slices), Hy4MbHeadMode::FullLogits);
        model.run_microbatch_card0(mb);
        auto out = model.run_microbatch_card1(mb);

        auto check_ver = [&](const char* lbl, size_t idx, const Hy4VerifyOut& ref) {
            bool pass = true;
            double min_cos = 1.0;
            for (uint32_t r = 0; r < ref.n_rows; ++r) {
                const float* gl = out.logits[idx].data() + size_t(r) * V;
                const float* rl = ref.logits.data() + size_t(r) * V;
                auto m = compare_f32(gl, rl, V);
                min_cos = std::min(min_cos, m.cos);
                const bool tie_ok = (std::fabs(rl[ref.argmax[r]] - rl[out.argmax[idx][r]]) < 0.05f);
                if ((out.argmax[idx][r] != ref.argmax[r] && !tie_ok) || m.cos < 0.9993) {
                    std::printf("  FAIL %s row=%u: got=%d(%.4f/ref=%.4f) ref=%d(got=%.4f/ref=%.4f) cos=%.6f rel_l2=%.5f\n",
                                lbl, r, out.argmax[idx][r], gl[out.argmax[idx][r]], rl[out.argmax[idx][r]],
                                ref.argmax[r], gl[ref.argmax[r]], rl[ref.argmax[r]], m.cos, m.rel_l2);
                    pass = false;
                }
            }
            std::printf("  [%s] rows=%u min_cos=%.6f %s\n", lbl, ref.n_rows, min_cos, pass ? "PASS" : "FAIL");
            return pass;
        };
        ok = check_ver("slot0_dense_v8",  0, ref0) && ok;
        ok = check_ver("slot1_swaring_v4", 1, ref1) && ok;
        ok = check_ver("slot2_sparse2k_v8", 2, ref2) && ok;
        {
            auto m3 = compare_f32(out.logits[3].data(), ref3_lg.data(), V);
            const bool tie3 = (std::fabs(ref3_lg[ref3_am] - ref3_lg[out.argmax[3][0]]) < 0.05f);
            bool p3_ok = ((out.argmax[3][0] == ref3_am) || tie3) && (m3.cos >= 0.9995);
            std::printf("  [slot3_mixed_pf112] cos=%.6f got=%d(r=%.4f) ref=%d(r=%.4f) %s\n",
                        m3.cos, out.argmax[3][0], ref3_lg[out.argmax[3][0]],
                        ref3_am, ref3_lg[ref3_am], p3_ok ? "PASS" : "FAIL");
            ok = p3_ok && ok;
        }

        // TEST B: True 2-MB Async PP-2 Overlap (Card 0 running MB1 || Card 1 running MB0 + commit_verify_slot_c1!)
        std::printf("\n=== MB TEST B: 2-MB Async PP-2 (Card 0 || Card 1 concurrent + deferred C0 rollback) ===\n");
        model.commit_verify_slot_c1(0, 3u);  // partial commit -> schedules deferred C0 rollback on Slot 0!
        model.commit_verify_slot_c1(1, 2u);  // partial commit -> schedules deferred C0 rollback on Slot 1!
        model.commit_verify_slot_c1(2, 5u);  // partial commit -> schedules deferred C0 rollback on Slot 2!
        const auto d0_next = make_seq(501, 4);
        const auto d1_next = make_seq(502, 4);
        const auto d2_next = make_seq(503, 4);
        const auto d3_next = make_seq(504, 4);

        auto mb0 = model.prepare_microbatch(0, {{0u, d0_next, 0, 0, true, false}, {2u, d2_next, 0, 0, true, false}},
                                            Hy4MbHeadMode::FullLogits);
        auto mb1 = model.prepare_microbatch(1, {{1u, d1_next, 0, 0, true, false}, {3u, d3_next, 0, 0, true, false}},
                                            Hy4MbHeadMode::ArgmaxOnly);
        model.run_microbatch_card0(mb0);
        Hy4MbHeadOut out0, out1;
        {
            std::thread tc0([&] { model.run_microbatch_card0(mb1); });
            std::thread tc1([&] { out0 = model.run_microbatch_card1(mb0); });
            tc0.join(); tc1.join();
        }
        out1 = model.run_microbatch_card1(mb1);

        // Verify Slot 2 after partial commit + deferred C0 rollback against fresh solo reference!
        std::vector<int32_t> p2_full = p2;
        p2_full.insert(p2_full.end(), d2.begin(), d2.begin() + 5);
        const auto ref2_next = run_solo_ref(p2_full, d2_next);
        bool b_ok = true;
        double min_b_cos = 1.0;
        for (uint32_t r = 0; r < 4u; ++r) {
            const float* gl = out0.logits[1].data() + size_t(r) * V;
            const float* rl = ref2_next.logits.data() + size_t(r) * V;
            auto m = compare_f32(gl, rl, V);
            min_b_cos = std::min(min_b_cos, m.cos);
            const bool tie_ok = (std::fabs(rl[ref2_next.argmax[r]] - rl[out0.argmax[1][r]]) < 0.05f);
            if ((out0.argmax[1][r] != ref2_next.argmax[r] && !tie_ok) || m.cos < 0.9997) {
                std::printf("  FAIL async slot2 row=%u: cos=%.6f got=%d ref=%d\n",
                            r, m.cos, out0.argmax[1][r], ref2_next.argmax[r]);
                b_ok = false;
            }
        }
        std::printf("  [2-MB async PP-2 + deferred C0 rollback on Sparse>2K] min_cos=%.6f %s\n",
                    min_b_cos, b_ok ? "PASS" : "FAIL");
        ok = b_ok && ok;

        // TEST C: HBM-to-HBM Prefix Clone (copy_slot_prefix_hbm)
        std::printf("\n=== MB TEST C: HBM-to-HBM Prefix Clone (copy_slot_prefix_hbm) ===\n");
        model.reset_slot(0); model.set_active_slot(0); (void)model.forward_argmax(p2);
        bool cloned = model.copy_slot_prefix_hbm(3u, 0u, uint32_t(p2.size()));
        model.set_active_slot(0); auto lg_orig = model.forward(d2, true);
        model.set_active_slot(3); auto lg_clon = model.forward(d2, true);
        auto mc = compare_f32(lg_clon.data(), lg_orig.data(), V);
        bool c_ok = cloned && (mc.cos >= 0.999999) && (cpu_argmax(lg_clon.data(), V) == cpu_argmax(lg_orig.data(), V));
        std::printf("  [HBM prefix clone 2060 tok] cloned=%d cos=%.6f argmax=%s\n",
                    cloned ? 1 : 0, mc.cos, c_ok ? "EXACT" : "DIFF");
        ok = c_ok && ok;

        std::printf("\n[test_hy4_flash --mb-test] OVERALL: %s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    }

    std::printf("[test_hy4_flash] pack=%s golden=%s\n", pack_path.c_str(), npz_path.c_str());
    auto npz = load_npz(npz_path);
    WeightPack wp(pack_path);
    Hy4Flash model(wp, /*max_context=*/4096, /*init_cap=*/4096);
    const uint32_t L = model.config().num_layers;
    const uint32_t V = model.config().vocab;
    bool all_ok = true;

    // 1. Short prefill (T=8) + 8 decode steps
    if (only.empty() || only == "short") {
        std::printf("\n=== TEST 1: Short Prefill (T=8) + 8 Decode Steps ===\n");
        const auto& pr = npz.at("short_prompt");
        const auto& ref_toks = npz.at("short_dec_toks");
        const auto& ref_logits = npz.at("short_logits");
        const auto& ref_hfin = npz.at("short_hfin");
        const auto& ref_layers = npz.at("short_layers");
        const int32_t* p_ptr = pr.ptr<int32_t>();
        const size_t p_len = pr.count<int32_t>();
        const size_t n_steps = ref_toks.count<int32_t>();  // 1 prefill + 8 decode = 9

        model.reset();
        model.set_dump(do_dump);
        auto lg = model.forward(std::span<const int32_t>(p_ptr, p_len), true);
        int32_t got = cpu_argmax(lg.data(), V);
        int32_t exp = ref_toks.ptr<int32_t>()[0];
        auto m0 = compare_f32(lg.data(), ref_logits.ptr<float>(), V);
        std::printf("[short pf T=%zu] cos=%.6f rel_l2=%.5f max_abs=%.4f argmax=%d (ref=%d) %s (%.2f ms)\n",
                    p_len, m0.cos, m0.rel_l2, m0.max_abs, got, exp, got == exp ? "EXACT" : "DIFF", model.last_ms());
        if (do_dump) print_layer_dumps("short_pf", model, ref_layers.ptr<uint16_t>(), ref_hfin.ptr<uint16_t>(), L);
        if (m0.cos < 0.999 || got != exp) all_ok = false;

        int32_t cur_tok = exp;  // teacher-force golden token if diff, or identical when exact
        for (size_t step = 1; step < n_steps; ++step) {
            const int32_t tok_arr[1] = {cur_tok};
            lg = model.forward(tok_arr, true);
            got = cpu_argmax(lg.data(), V);
            exp = ref_toks.ptr<int32_t>()[step];
            auto ms = compare_f32(lg.data(), ref_logits.ptr<float>() + step * V, V);
            std::printf("[dec step %zu pos=%u] cos=%.6f rel_l2=%.5f argmax=%d (ref=%d) %s (%.2f ms)\n",
                        step - 1, model.position(), ms.cos, ms.rel_l2, got, exp, got == exp ? "EXACT" : "DIFF", model.last_ms());
            if (do_dump && (step == 1 || got != exp)) {
                print_layer_dumps("dec", model,
                                  ref_layers.ptr<uint16_t>() + step * size_t(L) * 12288u,
                                  ref_hfin.ptr<uint16_t>() + step * 3072u, L);
            }
            if (ms.cos < 0.999 || got != exp) all_ok = false;
            cur_tok = exp;
        }

        // Also test fast-path non-dump chained decode!
        model.reset();
        model.set_dump(false);
        int32_t fast_pf = model.forward_argmax(std::span<const int32_t>(p_ptr, p_len));
        int32_t fast_d0 = model.forward_argmax(std::span<const int32_t>(&fast_pf, 1));
        std::printf("[short fast-chain] pf_argmax=%d (ref=%d), dec0_argmax=%d (ref=%d) (%.2f ms)\n",
                    fast_pf, ref_toks.ptr<int32_t>()[0], fast_d0, ref_toks.ptr<int32_t>()[1], model.last_ms());
        if (fast_pf != ref_toks.ptr<int32_t>()[0] || fast_d0 != ref_toks.ptr<int32_t>()[1]) all_ok = false;
    }

    // 2. SWA wrap test (T=560 > 512)
    if ((only.empty() || only == "swa") && npz.count("swa_seq")) {
        std::printf("\n=== TEST 2: SWA Ring Wrap (T=560 > 512) ===\n");
        const auto& seq = npz.at("swa_seq");
        const auto& ref_lg = npz.at("swa_logits");
        const auto& ref_hf = npz.at("swa_hfin");
        const auto& ref_ly = npz.at("swa_layers");
        const int32_t exp = cpu_argmax(ref_lg.ptr<float>(), V);

        model.reset();
        model.set_dump(do_dump);
        auto lg = model.forward(std::span<const int32_t>(seq.ptr<int32_t>(), seq.count<int32_t>()), true);
        int32_t got = cpu_argmax(lg.data(), V);
        auto m = compare_f32(lg.data(), ref_lg.ptr<float>(), V);
        std::printf("[swa T=%zu] cos=%.6f rel_l2=%.5f max_abs=%.4f argmax=%d (ref=%d) %s (%.2f ms)\n",
                    seq.count<int32_t>(), m.cos, m.rel_l2, m.max_abs, got, exp, got == exp ? "EXACT" : "DIFF", model.last_ms());
        if (do_dump) print_layer_dumps("swa", model, ref_ly.ptr<uint16_t>(), ref_hf.ptr<uint16_t>(), L);
        if (m.cos < 0.999 || got != exp) all_ok = false;

        // Also test PP-2 pipelined non-dump prefill!
        model.reset();
        model.set_dump(false);
        auto lg_pipe = model.forward(std::span<const int32_t>(seq.ptr<int32_t>(), seq.count<int32_t>()), true);
        int32_t got_p = cpu_argmax(lg_pipe.data(), V);
        auto mp = compare_f32(lg_pipe.data(), ref_lg.ptr<float>(), V);
        std::printf("[swa PP-2 pipe] cos=%.6f argmax=%d (ref=%d) %s (%.2f ms, %.0f tok/s)\n",
                    mp.cos, got_p, exp, got_p == exp ? "EXACT" : "DIFF", model.last_ms(),
                    double(seq.count<int32_t>()) * 1000.0 / model.last_ms());
        if (mp.cos < 0.999 || got_p != exp) all_ok = false;
    }

    // 3. Sparse Compressed Indexer test (T=2100 > 2048)
    if ((only.empty() || only == "sparse") && npz.count("sparse_seq")) {
        std::printf("\n=== TEST 3: Sparse 4x Compressed Indexer (T=2100 > 2048) ===\n");
        const auto& seq = npz.at("sparse_seq");
        const auto& ref_lg = npz.at("sparse_logits");
        const auto& ref_hf = npz.at("sparse_hfin");
        const auto& ref_ly = npz.at("sparse_layers");
        const int32_t exp = cpu_argmax(ref_lg.ptr<float>(), V);

        model.reset();
        model.set_dump(do_dump);
        auto lg = model.forward(std::span<const int32_t>(seq.ptr<int32_t>(), seq.count<int32_t>()), true);
        int32_t got = cpu_argmax(lg.data(), V);
        auto m = compare_f32(lg.data(), ref_lg.ptr<float>(), V);
        std::printf("[sparse T=%zu] cos=%.6f rel_l2=%.5f max_abs=%.4f argmax=%d (ref=%d) %s (%.2f ms)\n",
                    seq.count<int32_t>(), m.cos, m.rel_l2, m.max_abs, got, exp, got == exp ? "EXACT" : "DIFF", model.last_ms());
        if (do_dump) print_layer_dumps("sparse", model, ref_ly.ptr<uint16_t>(), ref_hf.ptr<uint16_t>(), L);
        if (m.cos < 0.999 || got != exp) all_ok = false;

        // Also test PP-2 pipelined non-dump prefill!
        model.reset();
        model.set_dump(false);
        auto lg_pipe = model.forward(std::span<const int32_t>(seq.ptr<int32_t>(), seq.count<int32_t>()), true);
        int32_t got_p = cpu_argmax(lg_pipe.data(), V);
        auto mp = compare_f32(lg_pipe.data(), ref_lg.ptr<float>(), V);
        std::printf("[sparse PP-2 pipe] cos=%.6f argmax=%d (ref=%d) %s (%.2f ms, %.0f tok/s)\n",
                    mp.cos, got_p, exp, got_p == exp ? "EXACT" : "DIFF", model.last_ms(),
                    double(seq.count<int32_t>()) * 1000.0 / model.last_ms());
        if (mp.cos < 0.999 || got_p != exp) all_ok = false;
    }

    std::printf("\n[test_hy4_flash] OVERALL: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
