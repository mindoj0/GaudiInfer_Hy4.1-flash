// SPDX-License-Identifier: Apache-2.0
// Tencent Hy4.1-flash 0-Synapse Direct-SCAL Vision Tower (27L ViT-1152/4304/16H/72d + Perceive 2x2 Merger).
#include "g2e/hy4_vision.hpp"
#include "g2e/direct_mme.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace g2e {

namespace {

inline uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1ull) & ~(a - 1ull); }

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu)) return uint16_t((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline uint32_t f32_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

inline DirectTpcTensor t1d(uint64_t a, DType dt, uint32_t d0) { return {a, dt, 1, {d0, 1, 1, 1, 1}}; }
inline DirectTpcTensor t2d(uint64_t a, DType dt, uint32_t d0, uint32_t d1) { return {a, dt, 2, {d0, d1, 1, 1, 1}}; }
inline DirectTpcTensor t3d(uint64_t a, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
    return {a, dt, 3, {d0, d1, d2, 1, 1}};
}
inline DirectTpcTensor t4d(uint64_t a, DType dt, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
    return {a, dt, 4, {d0, d1, d2, d3, 1}};
}

// Python-exact round-half-to-even
int64_t py_round(double x) {
    return int64_t(std::nearbyint(x));
}

// PIL-exact bicubic kernel (Keys a = -0.5)
inline double bicubic_filter(double x) {
    constexpr double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

struct AxisCoeffs {
    int32_t ksize = 0;
    std::vector<int32_t> bounds;  // [2 * out]: {xmin, count}
    std::vector<double> kk;       // [out * ksize]
};

AxisCoeffs build_bicubic_axis(int src_size, int dst_size) {
    AxisCoeffs ax;
    const double scale = double(src_size) / double(dst_size);
    const double filterscale = std::max(1.0, scale);
    const double support = 2.0 * filterscale;
    ax.ksize = int32_t(std::ceil(support)) * 2 + 1;
    ax.bounds.resize(size_t(dst_size) * 2u);
    ax.kk.assign(size_t(dst_size) * size_t(ax.ksize), 0.0);

    for (int xx = 0; xx < dst_size; ++xx) {
        const double center = (double(xx) + 0.5) * scale;
        const double ss = 1.0 / filterscale;
        int xmin = int(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = int(center + support + 0.5);
        if (xmax > src_size) xmax = src_size;
        const int count = xmax - xmin;
        double* k = ax.kk.data() + size_t(xx) * size_t(ax.ksize);
        double ww = 0.0;
        for (int x = 0; x < count; ++x) {
            const double w = bicubic_filter((double(x + xmin) - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        if (ww != 0.0) {
            for (int x = 0; x < count; ++x) k[x] /= ww;
        }
        ax.bounds[size_t(xx) * 2u + 0u] = xmin;
        ax.bounds[size_t(xx) * 2u + 1u] = count;
    }
    return ax;
}

inline uint8_t clamp_u8(double v) {
    if (v <= 0.0) return 0;
    if (v >= 255.0) return 255;
    return uint8_t(std::lround(v));
}

// Self-contained FIPS-180-4 SHA-256
struct Sha256 {
    uint32_t st[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint8_t buf[64]{};
    size_t blen = 0;
    uint64_t bits = 0;

    static inline uint32_t ror(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t blk[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(blk[i * 4]) << 24) | (uint32_t(blk[i * 4 + 1]) << 16) |
                   (uint32_t(blk[i * 4 + 2]) << 8) | uint32_t(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = ror(e, 6) ^ ror(e, 11) ^ ror(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = ror(a, 2) ^ ror(a, 13) ^ ror(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + mj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        st[0] += a; st[1] += b; st[2] += c; st[3] += d;
        st[4] += e; st[5] += f; st[6] += g; st[7] += h;
    }

    void update(const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        bits += uint64_t(n) * 8ull;
        while (n > 0) {
            const size_t take = std::min(n, size_t(64) - blen);
            std::memcpy(buf + blen, p, take);
            blen += take; p += take; n -= take;
            if (blen == 64) { compress(buf); blen = 0; }
        }
    }

    std::array<uint8_t, 32> finish() {
        buf[blen++] = 0x80u;
        if (blen > 56) {
            while (blen < 64) buf[blen++] = 0;
            compress(buf);
            blen = 0;
        }
        while (blen < 56) buf[blen++] = 0;
        for (int i = 7; i >= 0; --i) buf[blen++] = uint8_t((bits >> (i * 8)) & 0xffu);
        compress(buf);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[size_t(i) * 4 + 0] = uint8_t(st[i] >> 24);
            out[size_t(i) * 4 + 1] = uint8_t(st[i] >> 16);
            out[size_t(i) * 4 + 2] = uint8_t(st[i] >> 8);
            out[size_t(i) * 4 + 3] = uint8_t(st[i]);
        }
        return out;
    }
};

struct VitSob {
    int next = 0;
    std::array<uint32_t, 64> sigs{};
    int alloc() {
        const int id = next++;
        sigs[size_t(id)] = 0u;
        return id;
    }
    void add_mme(DirectPlan& P, const MmeTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c,
                 int w, int s, std::array<int, 4> tags = {-1, -1, -1, -1}) {
        const uint32_t wt = (w >= 0) ? sigs[size_t(w)] : 0u;
        P.add_mme(tmpl, a, b, c, 0, w, wt, s, tags);
        if (s >= 0) sigs[size_t(s)] += tmpl.signal_count;
    }
    void add_tpc(DirectPlan& P, uint64_t k, std::span<const DirectTpcTensor> ts,
                 std::span<const uint32_t> srfs, uint32_t grid0, int w, int s,
                 std::span<const int> t_tags = {}, std::span<const int> s_tags = {}) {
        const uint32_t tpcs = std::min(grid0, 24u);
        const uint32_t wt = (w >= 0) ? sigs[size_t(w)] : 0u;
        P.add_tpc_grid(k, ts, srfs, {grid0, 1u, 1u, 1u, 1u}, 0u, tpcs, w, wt, s, 0x2u, t_tags, 0u, s_tags);
        if (s >= 0) sigs[size_t(s)] += tpcs;
    }
};

enum VitTag : int {
    kVT_A = 1,
    kVT_B = 2,
    kVT_C = 3,
    kVT_D = 4,
    kVT_E = 5,
    kVT_F = 6,
    kVS_0 = 20,
    kVS_1 = 21,
    kVS_2 = 22,
    kVS_3 = 23,
    kVS_4 = 24,
};

}  // namespace

Hy4VisionConfig Hy4VisionConfig::from_pack(const WeightPack& pack) {
    const auto j = nlohmann::json::parse(pack.header_json());
    Hy4VisionConfig c;
    c.layers              = j.value("layers", 27u);
    c.hidden_size         = j.value("hidden_size", 1152u);
    c.intermediate_size   = j.value("intermediate_size", 4304u);
    c.num_attention_heads = j.value("num_attention_heads", 16u);
    c.head_dim            = j.value("head_dim", 72u);
    c.layer_norm_eps      = j.value("layer_norm_eps", 1e-6f);
    c.rms_norm_eps        = j.value("rms_norm_eps", 1e-5f);
    c.patch_size          = j.value("patch_size", 16u);
    c.spatial_merge_size  = j.value("spatial_merge_size", 2u);
    c.max_image_size      = j.value("max_image_size", 2048u);
    c.position_edge       = j.value("position_edge", 128u);
    c.out_hidden_size     = j.value("out_hidden_size", 3072u);
    c.min_pixels          = j.value("min_pixels", 4096u);
    c.max_pixels          = j.value("max_pixels", 4194304u);
    if (j.contains("image_mean") && j["image_mean"].is_array() && j["image_mean"].size() == 3)
        for (int i = 0; i < 3; ++i) c.image_mean[i] = j["image_mean"][i].get<float>();
    if (j.contains("image_std") && j["image_std"].is_array() && j["image_std"].size() == 3)
        for (int i = 0; i < 3; ++i) c.image_std[i] = j["image_std"][i].get<float>();
    c.image_token_id       = j.value("image_token_id", 120120);
    c.image_start_token_id = j.value("image_start_token_id", 120118);
    c.image_end_token_id   = j.value("image_end_token_id", 120119);
    c.video_token_id       = j.value("video_token_id", 120124);
    return c;
}

std::pair<uint32_t, uint32_t> hy4_smart_resize(int height, int width, uint32_t factor,
                                               uint32_t min_pixels, uint32_t max_pixels) {
    if (height <= 0 || width <= 0) throw std::invalid_argument("hy4_vision: invalid image dimensions");
    const double ar = double(std::max(height, width)) / double(std::min(height, width));
    if (ar > 200.0) throw std::invalid_argument("hy4_vision: aspect ratio exceeds 200");
    const double f = double(factor);
    int64_t h_bar = std::max<int64_t>(int64_t(factor), py_round(double(height) / f) * int64_t(factor));
    int64_t w_bar = std::max<int64_t>(int64_t(factor), py_round(double(width) / f) * int64_t(factor));
    if (uint64_t(h_bar) * uint64_t(w_bar) > uint64_t(max_pixels)) {
        const double beta = std::sqrt((double(height) * double(width)) / double(max_pixels));
        h_bar = std::max<int64_t>(int64_t(factor), int64_t(std::floor(double(height) / beta / f)) * int64_t(factor));
        w_bar = std::max<int64_t>(int64_t(factor), int64_t(std::floor(double(width) / beta / f)) * int64_t(factor));
    } else if (uint64_t(h_bar) * uint64_t(w_bar) < uint64_t(min_pixels)) {
        const double beta = std::sqrt(double(min_pixels) / (double(height) * double(width)));
        h_bar = std::max<int64_t>(int64_t(factor), int64_t(std::ceil(double(height) * beta / f)) * int64_t(factor));
        w_bar = std::max<int64_t>(int64_t(factor), int64_t(std::ceil(double(width) * beta / f)) * int64_t(factor));
    }
    return {uint32_t(h_bar), uint32_t(w_bar)};
}

std::vector<uint8_t> hy4_resize_rgb_bicubic(const uint8_t* src, int src_w, int src_h, int dst_w, int dst_h) {
    if (src_w == dst_w && src_h == dst_h) {
        return std::vector<uint8_t>(src, src + size_t(src_w) * size_t(src_h) * 3u);
    }
    const auto hx = build_bicubic_axis(src_w, dst_w);
    const auto vx = build_bicubic_axis(src_h, dst_h);

    // Separable Horizontal -> uint8 intermediate (matching PIL's uint8 intermediate!) -> Vertical
    std::vector<uint8_t> mid(size_t(src_h) * size_t(dst_w) * 3u);
    for (int y = 0; y < src_h; ++y) {
        const uint8_t* srow = src + size_t(y) * size_t(src_w) * 3u;
        uint8_t* drow = mid.data() + size_t(y) * size_t(dst_w) * 3u;
        for (int x = 0; x < dst_w; ++x) {
            const int xmin = hx.bounds[size_t(x) * 2u + 0u];
            const int cnt  = hx.bounds[size_t(x) * 2u + 1u];
            const double* k = hx.kk.data() + size_t(x) * size_t(hx.ksize);
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            for (int j = 0; j < cnt; ++j) {
                const uint8_t* p = srow + size_t(xmin + j) * 3u;
                const double w = k[j];
                s0 += w * p[0]; s1 += w * p[1]; s2 += w * p[2];
            }
            drow[size_t(x) * 3u + 0u] = clamp_u8(s0);
            drow[size_t(x) * 3u + 1u] = clamp_u8(s1);
            drow[size_t(x) * 3u + 2u] = clamp_u8(s2);
        }
    }

    std::vector<uint8_t> out(size_t(dst_h) * size_t(dst_w) * 3u);
    for (int y = 0; y < dst_h; ++y) {
        const int ymin = vx.bounds[size_t(y) * 2u + 0u];
        const int cnt  = vx.bounds[size_t(y) * 2u + 1u];
        const double* k = vx.kk.data() + size_t(y) * size_t(vx.ksize);
        uint8_t* drow = out.data() + size_t(y) * size_t(dst_w) * 3u;
        for (int x = 0; x < dst_w; ++x) {
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            for (int j = 0; j < cnt; ++j) {
                const uint8_t* p = mid.data() + (size_t(ymin + j) * size_t(dst_w) + size_t(x)) * 3u;
                const double w = k[j];
                s0 += w * p[0]; s1 += w * p[1]; s2 += w * p[2];
            }
            drow[size_t(x) * 3u + 0u] = clamp_u8(s0);
            drow[size_t(x) * 3u + 1u] = clamp_u8(s1);
            drow[size_t(x) * 3u + 2u] = clamp_u8(s2);
        }
    }
    return out;
}

std::array<uint8_t, 32> sha256_hy4_image(const VisionImage& img) {
    Sha256 h;
    const uint8_t tag = 'H';
    h.update(&tag, 1);
    const uint32_t hdr[6] = {img.grid_h, img.grid_w, img.resized_h, img.resized_w, img.rows_tok, img.cols_tok};
    h.update(hdr, sizeof(hdr));
    std::vector<uint32_t> bits(img.patches.size());
    for (size_t i = 0; i < img.patches.size(); ++i) {
        float v = img.patches[i];
        if (v == 0.0f) v = 0.0f;  // canonicalize -0.0f -> +0.0f
        std::memcpy(&bits[i], &v, 4);
    }
    if (!bits.empty()) h.update(bits.data(), bits.size() * 4u);
    return h.finish();
}

VisionImage preprocess_hy4_image(const uint8_t* rgb, int width, int height, const Hy4VisionConfig& cfg) {
    const uint32_t factor = cfg.patch_size * cfg.spatial_merge_size;  // 32
    const auto [rh, rw] = hy4_smart_resize(height, width, factor, cfg.min_pixels, cfg.max_pixels);
    const auto resized = hy4_resize_rgb_bicubic(rgb, width, height, int(rw), int(rh));

    const uint32_t ps = cfg.patch_size;
    const uint32_t ms = cfg.spatial_merge_size;
    const uint32_t gh = rh / ps;
    const uint32_t gw = rw / ps;
    const uint32_t n_patches = gh * gw;
    const uint32_t pdim = 3u * ps * ps;  // 768

    VisionImage img;
    img.grid_h = gh;
    img.grid_w = gw;
    img.resized_h = rh;
    img.resized_w = rw;
    img.rows_tok = gh / ms;
    img.cols_tok = gw / ms + 1u;  // +1 for per-row perceive.image_newline!
    img.patches.resize(size_t(n_patches) * size_t(pdim));

    const float inv255 = 1.0f / 255.0f;
    const float inv_std[3] = {1.0f / cfg.image_std[0], 1.0f / cfg.image_std[1], 1.0f / cfg.image_std[2]};

    // Exact match to HYV4VLImageProcessor.patchify: row-major (r, c), inside each patch [C, py, px]!
    for (uint32_t r = 0; r < gh; ++r) {
        for (uint32_t c = 0; c < gw; ++c) {
            float* dst = img.patches.data() + size_t(r * gw + c) * size_t(pdim);
            for (uint32_t py = 0; py < ps; ++py) {
                const uint32_t y = r * ps + py;
                const uint8_t* srow = resized.data() + size_t(y) * size_t(rw) * 3u + size_t(c * ps) * 3u;
                for (uint32_t px = 0; px < ps; ++px) {
                    const uint8_t* pxp = srow + size_t(px) * 3u;
                    dst[(0u * ps + py) * ps + px] = (float(pxp[0]) * inv255 - cfg.image_mean[0]) * inv_std[0];
                    dst[(1u * ps + py) * ps + px] = (float(pxp[1]) * inv255 - cfg.image_mean[1]) * inv_std[1];
                    dst[(2u * ps + py) * ps + px] = (float(pxp[2]) * inv255 - cfg.image_mean[2]) * inv_std[2];
                }
            }
        }
    }
    return img;
}

// ========================= Card-0 Direct-SCAL Hy4Vision Impl =========================

struct Hy4Vision::Impl {
    DirectRuntime* rt = nullptr;
    Hy4VisionConfig cfg;
    double last_ms = 0.0;

    // Host copies for exact pos_embed bilinear interpolation & final row image_newline append
    std::vector<float> pos_embed_f32;          // [128 * 128 * 1152]
    std::vector<uint16_t> image_newline_bf16;  // [3072]

    // Card 0 HBM weight arena (~0.87 GiB) + scratch arena (~260 MiB)
    ScalHbmBuffer w_arena;
    ScalHbmBuffer s_arena;
    uint64_t pe_w = 0, pe_b = 0;
    struct LayerW {
        uint64_t ln1_w = 0, ln1_b = 0, ln2_w = 0, ln2_b = 0;
        uint64_t qkv_w = 0, qkv_b = 0, o_w = 0, o_b = 0;
        uint64_t fc1_w = 0, fc1_b = 0, fc2_w = 0, fc2_b = 0;
    };
    std::vector<LayerW> lw;
    uint64_t perc_norm_w = 0, perc_p0_w = 0, perc_p0_b = 0, perc_p2_w = 0, perc_p2_b = 0;

    // Scratch buffers in Card 0 HBM
    uint64_t x_in = 0;       // [16384, 768] BF16
    uint64_t pos_hbm = 0;    // [16384, 1152] BF16
    uint64_t h_cur = 0;      // [16384, 1152] BF16
    uint64_t h_norm = 0;     // [16384, 1152] BF16
    uint64_t h_tmp = 0;      // [16384, 1152] BF16
    uint64_t h_qkv = 0;      // [1024, 3456] BF16
    uint64_t h_fc1 = 0;      // [1024, 4304] BF16
    uint64_t q_blks = 0;     // [64, 16, 256, 72] BF16 = 36 MiB
    uint64_t k_blks = 0;     // [16, 16, 1024, 72] BF16 = 36 MiB
    uint64_t v_blks = 0;     // [16, 16, 1024, 72] BF16 = 36 MiB
    uint64_t p_gather = 0;   // [4096, 4608] BF16
    uint64_t p_mid = 0;      // [1024, 4608] BF16
    uint64_t p_out = 0;      // [4096, 3072] BF16
    uint64_t dummy_r = 0;    // [1024, 4608] BF16 (unused resid placeholder when do_resid=0)

    // Flash-Attention SRAM (or HBM fallback) scratch (~29.6 MiB)
    uint64_t s_sram = 0;     // [16, 256, 1024] F32 (16 MiB)
    uint64_t p_sram = 0;     // [16, 256, 1024] BF16 (8 MiB)
    uint64_t st_sram = 0;    // [16, 256, 3, 64] F32 (3 MiB)
    uint64_t o_tile = 0;     // [16, 256, 72] BF16 (0.56 MiB)
    uint64_t o_acc = 0;      // [16, 256, 128] F32 (2 MiB)

    // TPC kernels
    uint64_t k_ln = 0, k_bar = 0, k_qkv_unp = 0, k_fa = 0, k_perc = 0;

    // MME templates
    std::string mme_dir;
    std::unordered_map<std::string, MmeTemplate> mme_map;
    const MmeTemplate& mme(const std::string& name) {
        auto it = mme_map.find(name);
        if (it != mme_map.end()) return it->second;
        auto [ins, _] = mme_map.emplace(name, MmeTemplate::load_dir(mme_dir + "/" + name));
        return ins->second;
    }

    // Reusable patchable DirectPlans (0 recompilation across images & layers!)
    static constexpr uint32_t kMaxKvBlks = 16u;    // 16 * 1024 = 16384 max patches
    std::unique_ptr<DirectPlan> pl_pe[2];          // 0=256, 1=1024
    std::unique_ptr<DirectPlan> pl_ln[2];          // 0=256, 1=1024
    std::unique_ptr<DirectPlan> pl_qkv[2];         // 0=256, 1=1024 (MME + unpack fused!)
    std::unique_ptr<DirectPlan> pl_fa_step_256;    // 256x256 (small images N<=256, kb=0 only)
    std::unique_ptr<DirectPlan> pl_fa_kb[kMaxKvBlks]; // 256x1024 with baked k_blks/v_blks/kb*1024 -> 1 chain per Q-block!
    std::unique_ptr<DirectPlan> pl_fa_norm;        // mode=2 normalize [Q_blk=256] -> attn_out
    std::unique_ptr<DirectPlan> pl_o_res[2];       // 0=256, 1=1024 (o_proj + bias + resid fused!)
    std::unique_ptr<DirectPlan> pl_mlp[2];         // 0=256, 1=1024 (fc1 + gelu + fc2 + resid fused!)
    std::unique_ptr<DirectPlan> pl_perc_gath;      // perceive 2x2 gather (patched grid_h, grid_w, M_pad -> grid=4096)
    std::unique_ptr<DirectPlan> pl_perc_mlp[3];    // 0=64, 1=256, 2=1024 (p0 + gelu + p2 + bias fused!)

    void build_plans() {
        auto mk = [&]() {
            auto p = std::make_unique<DirectPlan>(*rt, /*mme_merge=*/false);
            p->set_tpc_merge(true);
            p->set_tpc_lean(true);
            return p;
        };
        const uint32_t tb_vals[2] = {256u, 1024u};
        const std::string tb_str[2] = {"256", "1024"};

        for (int ti = 0; ti < 2; ++ti) {
            const uint32_t TB = tb_vals[ti];
            const std::string& ts_s = tb_str[ti];

            // 1. Patch Embed + bias + pos_embed
            {
                pl_pe[ti] = mk();
                auto& P = *pl_pe[ti];
                VitSob sa;
                const int s0 = sa.alloc();
                sa.add_mme(P, mme("vit_pe_" + ts_s), x_in, pe_w, h_tmp, -1, s0, {kVT_A, -1, kVT_C, -1});
                const DirectTpcTensor ts[] = {
                    t2d(h_tmp, DType::BF16, 1152, TB),
                    t1d(pe_b, DType::BF16, 1152),
                    t2d(pos_hbm, DType::BF16, 1152, TB),
                    t2d(h_cur, DType::BF16, 1152, TB),
                };
                const uint32_t srfs[] = {0u, 1u};
                const int tt[] = {kVT_C, -1, kVT_B, kVT_D};
                sa.add_tpc(P, k_bar, ts, srfs, TB / 8u, s0, -1, tt);
                P.prepare();
            }

            // 2. LayerNorm(TB)
            {
                pl_ln[ti] = mk();
                auto& P = *pl_ln[ti];
                VitSob sa;
                const DirectTpcTensor ts[] = {
                    t2d(h_cur, DType::BF16, 1152, TB),
                    t1d(pe_b, DType::BF16, 1152),
                    t1d(pe_b, DType::BF16, 1152),
                    t2d(h_norm, DType::BF16, 1152, TB),
                };
                const uint32_t srfs[] = {f32_bits(cfg.layer_norm_eps)};
                const int tt[] = {kVT_A, kVT_B, kVT_C, kVT_D};
                sa.add_tpc(P, k_ln, ts, srfs, TB, -1, -1, tt);
                P.prepare();
            }

            // 3. QKV GEMM + Block-Major Unpack
            {
                pl_qkv[ti] = mk();
                auto& P = *pl_qkv[ti];
                VitSob sa;
                const int s0 = sa.alloc();
                sa.add_mme(P, mme("vit_qkv_" + ts_s), h_norm, pe_w, h_qkv, -1, s0, {kVT_A, kVT_B, -1, -1});
                const DirectTpcTensor ts[] = {
                    t2d(h_qkv, DType::BF16, 3456, TB),
                    t1d(pe_b, DType::BF16, 3456),
                    t4d(q_blks, DType::BF16, 72, 256, 16, TB / 256u),
                    t3d(k_blks, DType::BF16, 72, TB, 16),
                    t3d(v_blks, DType::BF16, 72, TB, 16),
                };
                const uint32_t srfs[] = {TB};
                const int tt[] = {-1, kVT_C, kVT_D, kVT_E, kVT_F};
                const int st[] = {kVS_0};
                sa.add_tpc(P, k_qkv_unp, ts, srfs, 16u, s0, -1, tt, st);
                P.prepare();
            }

            // 4. Online Flash-Attention Tile Step (QK -> softmax -> PV -> acc)
            auto build_fa = [&](uint32_t kb_idx) {
                auto pl = mk();
                auto& P = *pl;
                VitSob sa;
                const uint64_t kv_off = uint64_t(kb_idx) * 16ull * uint64_t(TB) * 72ull * 2ull;
                const int s_qk = sa.alloc();
                sa.add_mme(P, mme("vit_qk_256x" + ts_s), q_blks, k_blks + kv_off, s_sram, -1, s_qk, {kVT_A, -1, -1, -1});
                const int s_sm = sa.alloc();
                {
                    const DirectTpcTensor ts[] = {
                        t3d(s_sram, DType::F32, TB, 256, 16),
                        t3d(p_sram, DType::BF16, TB, 256, 16),
                        t4d(st_sram, DType::F32, 64, 3, 256, 16),
                        t3d(o_tile, DType::BF16, 72, 256, 16),
                        t3d(o_acc, DType::F32, 128, 256, 16),
                        t2d(h_tmp, DType::BF16, 1152, 16384),
                    };
                    const uint32_t srfs[] = {0u, kb_idx * TB, TB, 0u, f32_bits(1.0f / std::sqrt(72.0f))};
                    const int st[] = {-1, -1, kVS_1, -1, -1};
                    sa.add_tpc(P, k_fa, ts, srfs, 256u * 16u, s_qk, s_sm, {}, st);
                }
                const int s_pv = sa.alloc();
                sa.add_mme(P, mme("vit_pv_256x" + ts_s), p_sram, v_blks + kv_off, o_tile, s_sm, s_pv);
                {
                    const DirectTpcTensor ts[] = {
                        t3d(s_sram, DType::F32, TB, 256, 16),
                        t3d(p_sram, DType::BF16, TB, 256, 16),
                        t4d(st_sram, DType::F32, 64, 3, 256, 16),
                        t3d(o_tile, DType::BF16, 72, 256, 16),
                        t3d(o_acc, DType::F32, 128, 256, 16),
                        t2d(h_tmp, DType::BF16, 1152, 16384),
                    };
                    const uint32_t srfs[] = {1u, kb_idx * TB, TB, 0u, f32_bits(1.0f / std::sqrt(72.0f))};
                    const int st[] = {-1, -1, kVS_1, -1, -1};
                    sa.add_tpc(P, k_fa, ts, srfs, 256u * 16u, s_pv, -1, {}, st);
                }
                P.prepare();
                return pl;
            };
            if (ti == 0) {
                pl_fa_step_256 = build_fa(0u);
            } else {
                for (uint32_t kb = 0; kb < kMaxKvBlks; ++kb) pl_fa_kb[kb] = build_fa(kb);
            }

            // 5. O-Proj + bias + residual -> h_cur
            {
                pl_o_res[ti] = mk();
                auto& P = *pl_o_res[ti];
                VitSob sa;
                const int s0 = sa.alloc();
                sa.add_mme(P, mme("vit_o_" + ts_s), h_tmp, pe_w, h_norm, -1, s0, {kVT_A, kVT_B, -1, -1});
                const DirectTpcTensor ts[] = {
                    t2d(h_norm, DType::BF16, 1152, TB),
                    t1d(pe_b, DType::BF16, 1152),
                    t2d(h_cur, DType::BF16, 1152, TB),
                    t2d(h_cur, DType::BF16, 1152, TB),
                };
                const uint32_t srfs[] = {0u, 1u};
                const int tt[] = {-1, kVT_C, kVT_D, kVT_D};
                sa.add_tpc(P, k_bar, ts, srfs, TB / 8u, s0, -1, tt);
                P.prepare();
            }

            // 6. MLP: fc1 + bias + GELU -> fc2 + bias + residual -> h_cur
            {
                pl_mlp[ti] = mk();
                auto& P = *pl_mlp[ti];
                VitSob sa;
                const int s0 = sa.alloc();
                sa.add_mme(P, mme("vit_fc1_" + ts_s), h_norm, pe_w, h_fc1, -1, s0, {kVT_A, kVT_B, -1, -1});
                const int s1 = sa.alloc();
                {
                    const DirectTpcTensor ts[] = {
                        t2d(h_fc1, DType::BF16, 4304, TB),
                        t1d(pe_b, DType::BF16, 4304),
                        t2d(dummy_r, DType::BF16, 4304, TB),
                        t2d(h_fc1, DType::BF16, 4304, TB),
                    };
                    const uint32_t srfs[] = {1u, 0u};
                    const int tt[] = {-1, kVT_C, -1, -1};
                    sa.add_tpc(P, k_bar, ts, srfs, TB / 8u, s0, s1, tt);
                }
                const int s2 = sa.alloc();
                sa.add_mme(P, mme("vit_fc2_" + ts_s), h_fc1, pe_w, h_tmp, s1, s2, {-1, kVT_D, -1, -1});
                {
                    const DirectTpcTensor ts[] = {
                        t2d(h_tmp, DType::BF16, 1152, TB),
                        t1d(pe_b, DType::BF16, 1152),
                        t2d(h_cur, DType::BF16, 1152, TB),
                        t2d(h_cur, DType::BF16, 1152, TB),
                    };
                    const uint32_t srfs[] = {0u, 1u};
                    const int tt[] = {-1, kVT_E, kVT_F, kVT_F};
                    sa.add_tpc(P, k_bar, ts, srfs, TB / 8u, s2, -1, tt);
                }
                P.prepare();
            }
        }

        // 7. Flash-Attention Normalize & Pack (mode=2, Q_blk=256)
        {
            pl_fa_norm = mk();
            auto& P = *pl_fa_norm;
            VitSob sa;
            const DirectTpcTensor ts[] = {
                t3d(s_sram, DType::F32, 256, 256, 16),
                t3d(p_sram, DType::BF16, 256, 256, 16),
                t4d(st_sram, DType::F32, 64, 3, 256, 16),
                t3d(o_tile, DType::BF16, 72, 256, 16),
                t3d(o_acc, DType::F32, 128, 256, 16),
                t2d(h_tmp, DType::BF16, 1152, 16384),
            };
            const uint32_t srfs[] = {2u, 0u, 256u, 0u, f32_bits(1.0f / std::sqrt(72.0f))};
            const int st[] = {-1, -1, kVS_0, kVS_1, -1};
            sa.add_tpc(P, k_fa, ts, srfs, 256u, -1, -1, {}, st);
            P.prepare();
        }

        // 8. Perceive 2x2 RMSNorm Gather (grid=4096, kernel early-exits for m >= mh*mw)
        {
            pl_perc_gath = mk();
            auto& P = *pl_perc_gath;
            VitSob sa;
            const DirectTpcTensor ts[] = {
                t2d(h_cur, DType::BF16, 1152, 16384),
                t1d(perc_norm_w, DType::BF16, 1152),
                t2d(p_gather, DType::BF16, 4608, 4096),
            };
            const uint32_t srfs[] = {128u, 128u, f32_bits(cfg.rms_norm_eps)};
            const int st[] = {kVS_0, kVS_1, -1};
            sa.add_tpc(P, k_perc, ts, srfs, 4096u, -1, -1, {}, st);
            P.prepare();
        }

        // 9. Perceive MLP: proj0 (4608->4608) + bias + GELU -> proj2 (4608->3072) + bias
        const uint32_t pt_vals[3] = {64u, 256u, 1024u};
        const std::string pt_str[3] = {"64", "256", "1024"};
        for (int pi = 0; pi < 3; ++pi) {
            const uint32_t TB = pt_vals[pi];
            pl_perc_mlp[pi] = mk();
            auto& P = *pl_perc_mlp[pi];
            VitSob sa;
            const int s0 = sa.alloc();
            sa.add_mme(P, mme("vit_p0_" + pt_str[pi]), p_gather, perc_p0_w, p_mid, -1, s0, {kVT_A, -1, -1, -1});
            const int s1 = sa.alloc();
            {
                const DirectTpcTensor ts[] = {
                    t2d(p_mid, DType::BF16, 4608, TB),
                    t1d(perc_p0_b, DType::BF16, 4608),
                    t2d(dummy_r, DType::BF16, 4608, TB),
                    t2d(p_mid, DType::BF16, 4608, TB),
                };
                const uint32_t srfs[] = {1u, 0u};
                sa.add_tpc(P, k_bar, ts, srfs, TB / 8u, s0, s1);
            }
            const int s2 = sa.alloc();
            sa.add_mme(P, mme("vit_p2_" + pt_str[pi]), p_mid, perc_p2_w, p_out, s1, s2, {-1, -1, kVT_B, -1});
            {
                const DirectTpcTensor ts[] = {
                    t2d(p_out, DType::BF16, 3072, TB),
                    t1d(perc_p2_b, DType::BF16, 3072),
                    t2d(dummy_r, DType::BF16, 3072, TB),
                    t2d(p_out, DType::BF16, 3072, TB),
                };
                const uint32_t srfs[] = {0u, 0u};
                const int tt[] = {kVT_B, -1, -1, kVT_B};
                sa.add_tpc(P, k_bar, ts, srfs, TB / 8u, s2, -1, tt);
            }
            P.prepare();
        }
    }
};

Hy4Vision::Hy4Vision(DirectRuntime& rt0, const WeightPack& pack) : impl_(std::make_unique<Impl>()) {
    auto& s = *impl_;
    const auto t0 = std::chrono::steady_clock::now();
    s.rt = &rt0;
    s.cfg = Hy4VisionConfig::from_pack(pack);
    s.mme_dir = std::string(G2E_SOURCE_DIR) + "/tools/mme_descs_hy4";

    // 1. Load 5 Vision TPC kernels onto Card 0
    const std::string tpc_dir = std::string(G2E_TPC_OBJ_DIR);
    auto ld = [&](const char* name) { return rt0.load_tpc_elf(tpc_dir + "/" + name + "_gaudi2.o"); };
    s.k_ln      = ld("hy4_vit_layernorm");
    s.k_bar     = ld("hy4_vit_bias_act_resid");
    s.k_qkv_unp = ld("hy4_vit_qkv_unpack");
    s.k_fa      = ld("hy4_vit_flash_attn_acc");
    s.k_perc    = ld("hy4_vit_perceive_gather");

    // 2. Host copies of pos_embed [16384, 1152] & image_newline [3072]
    {
        std::vector<uint16_t> pe_bf(size_t(s.cfg.position_edge) * s.cfg.position_edge * s.cfg.hidden_size);
        pack.read_into("pos_embed", pe_bf.data());
        s.pos_embed_f32.resize(pe_bf.size());
        for (size_t i = 0; i < pe_bf.size(); ++i) s.pos_embed_f32[i] = bf16_to_f32(pe_bf[i]);

        s.image_newline_bf16.resize(s.cfg.out_hidden_size);
        pack.read_into("perceive.image_newline", s.image_newline_bf16.data());
    }

    // 3. Upload all BF16 weights into ONE contiguous Card 0 HBM arena (~0.87 GiB)
    struct Item { std::string name; uint64_t* dst; uint64_t off; uint64_t bytes; };
    std::vector<Item> items;
    uint64_t cur = 0;
    auto reg = [&](const std::string& name, uint64_t* dst) {
        const auto& e = pack.at(name);
        cur = align_up(cur, 4096);
        items.push_back({name, dst, cur, e.bytes});
        cur += e.bytes;
    };

    reg("patch_embed.w", &s.pe_w);
    reg("patch_embed.b", &s.pe_b);
    s.lw.resize(s.cfg.layers);
    for (uint32_t l = 0; l < s.cfg.layers; ++l) {
        const std::string p = "L" + std::to_string(l) + ".";
        auto& w = s.lw[l];
        reg(p + "ln1.w", &w.ln1_w); reg(p + "ln1.b", &w.ln1_b);
        reg(p + "ln2.w", &w.ln2_w); reg(p + "ln2.b", &w.ln2_b);
        reg(p + "qkv.w", &w.qkv_w); reg(p + "qkv.b", &w.qkv_b);
        reg(p + "o.w",   &w.o_w);   reg(p + "o.b",   &w.o_b);
        reg(p + "fc1.w", &w.fc1_w); reg(p + "fc1.b", &w.fc1_b);
        reg(p + "fc2.w", &w.fc2_w); reg(p + "fc2.b", &w.fc2_b);
    }
    reg("perceive.norm.w",  &s.perc_norm_w);
    reg("perceive.proj0.w", &s.perc_p0_w);
    reg("perceive.proj0.b", &s.perc_p0_b);
    reg("perceive.proj2.w", &s.perc_p2_w);
    reg("perceive.proj2.b", &s.perc_p2_b);

    s.w_arena = ScalHbmBuffer(rt0, align_up(cur, 4096));
    std::vector<uint8_t> staging(cur);
    for (const auto& it : items) {
        pack.read_into(it.name, staging.data() + it.off);
        *it.dst = s.w_arena.address() + it.off;
    }
    auto chunked_h2d = [&](const void* src_p, uint64_t dst_a, uint64_t total_b) {
        constexpr uint64_t kChunk = 16ull << 20;
        const auto* p = static_cast<const uint8_t*>(src_p);
        for (uint64_t off = 0; off < total_b; off += kChunk) {
            rt0.pdma_h2d_sync(p + off, dst_a + off, std::min(kChunk, total_b - off));
        }
    };
    chunked_h2d(staging.data(), s.w_arena.address(), cur);

    // 4. Allocate Card 0 HBM scratch (~260 MiB) + SRAM Flash-Attention tiles (~29.6 MiB)
    uint64_t sc = 0;
    auto sb = [&](uint64_t& dst, uint64_t bytes) {
        sc = align_up(sc, 4096);
        dst = sc;
        sc += bytes;
    };
    sb(s.x_in,     16384ull * 768ull  * 2ull);
    sb(s.pos_hbm,  16384ull * 1152ull * 2ull);
    sb(s.h_cur,    16384ull * 1152ull * 2ull);
    sb(s.h_norm,   16384ull * 1152ull * 2ull);
    sb(s.h_tmp,    16384ull * 1152ull * 2ull);
    sb(s.h_qkv,    1024ull  * 3456ull * 2ull);
    sb(s.h_fc1,    1024ull  * 4304ull * 2ull);
    sb(s.q_blks,   16384ull * 1152ull * 2ull);
    sb(s.k_blks,   16384ull * 1152ull * 2ull);
    sb(s.v_blks,   16384ull * 1152ull * 2ull);
    sb(s.p_gather, 4096ull  * 4608ull * 2ull);
    sb(s.p_mid,    1024ull  * 4608ull * 2ull);
    sb(s.p_out,    4096ull  * 3072ull * 2ull);
    sb(s.dummy_r,  1024ull  * 4608ull * 2ull);

    const bool use_sram = (rt0.sram_base() != 0 && rt0.sram_usable() >= (32ull << 20));
    if (!use_sram) {
        sb(s.s_sram,  16ull * 256ull * 1024ull * 4ull);
        sb(s.p_sram,  16ull * 256ull * 1024ull * 2ull);
        sb(s.st_sram, 16ull * 256ull * 3ull * 64ull * 4ull);
        sb(s.o_tile,  16ull * 256ull * 72ull * 2ull);
        sb(s.o_acc,   16ull * 256ull * 128ull * 4ull);
    }
    s.s_arena = ScalHbmBuffer(rt0, align_up(sc, 4096));
    rt0.zero_hbm_sync(s.s_arena.address(), s.s_arena.size());
    const uint64_t base = s.s_arena.address();
    for (uint64_t* p : {&s.x_in, &s.pos_hbm, &s.h_cur, &s.h_norm, &s.h_tmp, &s.h_qkv, &s.h_fc1,
                        &s.q_blks, &s.k_blks, &s.v_blks, &s.p_gather, &s.p_mid, &s.p_out, &s.dummy_r}) {
        *p += base;
    }
    if (use_sram) {
        uint64_t so = 0;
        auto sb_s = [&](uint64_t& dst, uint64_t bytes) {
            so = align_up(so, 4096);
            dst = rt0.sram_base() + so;
            so += bytes;
        };
        sb_s(s.s_sram,  16ull * 256ull * 1024ull * 4ull);
        sb_s(s.p_sram,  16ull * 256ull * 1024ull * 2ull);
        sb_s(s.st_sram, 16ull * 256ull * 3ull * 64ull * 4ull);
        sb_s(s.o_tile,  16ull * 256ull * 72ull * 2ull);
        sb_s(s.o_acc,   16ull * 256ull * 128ull * 4ull);
    } else {
        for (uint64_t* p : {&s.s_sram, &s.p_sram, &s.st_sram, &s.o_tile, &s.o_acc}) *p += base;
    }

    s.build_plans();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[Hy4Vision] Ready on Card 0 in %.2fs (27L ViT-1152 + Perceive, w=%.2f GiB, scr=%.0f MiB, sram=%s)\n",
                sec, double(cur) / double(1ull << 30), double(sc) / double(1ull << 20), use_sram ? "ON" : "OFF");
    std::fflush(stdout);
}

Hy4Vision::~Hy4Vision() = default;

const Hy4VisionConfig& Hy4Vision::config() const { return impl_->cfg; }
double Hy4Vision::last_ms() const { return impl_->last_ms; }

std::vector<uint16_t> Hy4Vision::encode_to_host(const VisionImage& img) {
    auto& s = *impl_;
    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t gh = img.grid_h;
    const uint32_t gw = img.grid_w;
    const uint32_t N = gh * gw;
    if (N == 0 || N > 16384u || (gh & 1u) || (gw & 1u)) {
        throw std::invalid_argument("hy4_vision: invalid patch grid " + std::to_string(gh) + "x" + std::to_string(gw));
    }
    const uint32_t use_big = (N > 256u) ? 1u : 0u;
    const uint32_t TB = use_big ? 1024u : 256u;
    const uint32_t N_pad = uint32_t(align_up(N, TB));
    const uint32_t H = s.cfg.hidden_size;  // 1152

    // 1. Convert patches F32 -> BF16 [N_pad, 768] + exact PyTorch bilinear pos_embed [N_pad, 1152]
    std::vector<uint16_t> x_bf(size_t(N_pad) * 768u, 0u);
    for (size_t i = 0; i < size_t(N) * 768u; ++i) x_bf[i] = f32_to_bf16(img.patches[i]);

    std::vector<uint16_t> pos_bf(size_t(N_pad) * size_t(H), 0u);
    const uint32_t E = s.cfg.position_edge;  // 128
    const double inv_sh = double(E) / (double(gh) + 0.1);
    const double inv_sw = double(E) / (double(gw) + 0.1);
    for (uint32_t y = 0; y < gh; ++y) {
        double sy = (double(y) + 0.5) * inv_sh - 0.5;
        if (sy < 0.0) sy = 0.0;
        if (sy > double(E - 1u)) sy = double(E - 1u);
        const uint32_t y0 = uint32_t(std::floor(sy));
        const uint32_t y1 = std::min(y0 + 1u, E - 1u);
        const float wy = float(sy - double(y0));
        const float wy0 = 1.0f - wy;
        for (uint32_t x = 0; x < gw; ++x) {
            double sx = (double(x) + 0.5) * inv_sw - 0.5;
            if (sx < 0.0) sx = 0.0;
            if (sx > double(E - 1u)) sx = double(E - 1u);
            const uint32_t x0 = uint32_t(std::floor(sx));
            const uint32_t x1 = std::min(x0 + 1u, E - 1u);
            const float wx = float(sx - double(x0));
            const float wx0 = 1.0f - wx;
            const float w00 = wy0 * wx0, w01 = wy0 * wx, w10 = wy * wx0, w11 = wy * wx;
            const float* p00 = s.pos_embed_f32.data() + (size_t(y0) * E + x0) * H;
            const float* p01 = s.pos_embed_f32.data() + (size_t(y0) * E + x1) * H;
            const float* p10 = s.pos_embed_f32.data() + (size_t(y1) * E + x0) * H;
            const float* p11 = s.pos_embed_f32.data() + (size_t(y1) * E + x1) * H;
            uint16_t* dst = pos_bf.data() + size_t(y * gw + x) * H;
            for (uint32_t d = 0; d < H; ++d) {
                dst[d] = f32_to_bf16(w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d]);
            }
        }
    }

    auto chunked_h2d = [&](const void* src_p, uint64_t dst_a, uint64_t total_b) {
        constexpr uint64_t kChunk = 16ull << 20;
        const auto* p = static_cast<const uint8_t*>(src_p);
        for (uint64_t off = 0; off < total_b; off += kChunk) {
            s.rt->pdma_h2d_sync(p + off, dst_a + off, std::min(kChunk, total_b - off));
        }
    };
    chunked_h2d(x_bf.data(),   s.x_in,    x_bf.size() * 2u);
    chunked_h2d(pos_bf.data(), s.pos_hbm, pos_bf.size() * 2u);

    auto run_one = [&](DirectPlan* pl) {
        DirectPlan* arr[] = {pl};
        s.rt->run_chain_mapped_io(arr, {}, {});
    };

    const bool dbg = (std::getenv("G2E_VIT_DEBUG") != nullptr && std::getenv("G2E_VIT_DEBUG")[0] == '1');
    auto dump_bf = [&](const char* tag, uint64_t addr, size_t n_elems) {
        if (!dbg) return;
        std::vector<uint16_t> buf(n_elems);
        s.rt->pdma_d2h_sync(addr, buf.data(), n_elems * 2u);
        size_t nans = 0, infs = 0;
        float mn = 1e30f, mx = -1e30f;
        for (size_t i = 0; i < n_elems; ++i) {
            float v = bf16_to_f32(buf[i]);
            if (std::isnan(v)) ++nans;
            else if (std::isinf(v)) ++infs;
            else { mn = std::min(mn, v); mx = std::max(mx, v); }
        }
        std::printf("  [vit-dbg] %-14s n=%zu nan=%zu inf=%zu min=%.4g max=%.4g v0..3=%.4g %.4g %.4g %.4g\n",
                    tag, n_elems, nans, infs, mn, mx,
                    bf16_to_f32(buf[0]), bf16_to_f32(buf[1]), bf16_to_f32(buf[2]), bf16_to_f32(buf[3]));
        std::fflush(stdout);
    };
    auto dump_f32 = [&](const char* tag, uint64_t addr, size_t n_elems) {
        if (!dbg) return;
        std::vector<float> buf(n_elems);
        s.rt->pdma_d2h_sync(addr, buf.data(), n_elems * 4u);
        size_t nans = 0, infs = 0;
        float mn = 1e30f, mx = -1e30f;
        for (size_t i = 0; i < n_elems; ++i) {
            float v = buf[i];
            if (std::isnan(v)) ++nans;
            else if (std::isinf(v)) ++infs;
            else { mn = std::min(mn, v); mx = std::max(mx, v); }
        }
        std::printf("  [vit-dbg] %-14s n=%zu nan=%zu inf=%zu min=%.4g max=%.4g v0..3=%.4g %.4g %.4g %.4g\n",
                    tag, n_elems, nans, infs, mn, mx, buf[0], buf[1], buf[2], buf[3]);
        std::fflush(stdout);
    };

    // 2. Patch Embed + bias + pos_embed -> h_cur
    for (uint32_t off = 0; off < N_pad; off += TB) {
        auto* p = s.pl_pe[use_big].get();
        p->patch_addr(kVT_A, s.x_in    + uint64_t(off) * 768ull  * 2ull);
        p->patch_addr(kVT_B, s.pos_hbm + uint64_t(off) * 1152ull * 2ull);
        p->patch_addr(kVT_C, s.h_tmp   + uint64_t(off) * 1152ull * 2ull);
        p->patch_addr(kVT_D, s.h_cur   + uint64_t(off) * 1152ull * 2ull);
        run_one(p);
    }
    dump_bf("after_pe", s.h_cur, size_t(N) * 1152u);

    // 3. 27 Bidirectional ViT Blocks
    const uint32_t n_qblks = uint32_t(align_up(N, 256u)) / 256u;
    const uint32_t n_kvblks = N_pad / TB;
    const uint64_t qblk_bytes = 16ull * 256ull * 72ull * 2ull;
    const uint64_t kvblk_bytes = 16ull * uint64_t(TB) * 72ull * 2ull;

    for (uint32_t l = 0; l < s.cfg.layers; ++l) {
        const auto& w = s.lw[l];

        // 3a. LN1 + QKV + Block-Major Unpack (tiled over TB)
        for (uint32_t kb = 0; kb < n_kvblks; ++kb) {
            const uint32_t off = kb * TB;
            const uint32_t nv = (off < N) ? std::min<uint32_t>(TB, N - off) : 0u;

            auto* p_ln = s.pl_ln[use_big].get();
            p_ln->patch_addr(kVT_A, s.h_cur  + uint64_t(off) * 1152ull * 2ull);
            p_ln->patch_addr(kVT_B, w.ln1_w);
            p_ln->patch_addr(kVT_C, w.ln1_b);
            p_ln->patch_addr(kVT_D, s.h_norm + uint64_t(off) * 1152ull * 2ull);

            auto* p_qkv = s.pl_qkv[use_big].get();
            p_qkv->patch_addr(kVT_A, s.h_norm + uint64_t(off) * 1152ull * 2ull);
            p_qkv->patch_addr(kVT_B, w.qkv_w);
            p_qkv->patch_addr(kVT_C, w.qkv_b);
            p_qkv->patch_addr(kVT_D, s.q_blks + uint64_t(off / 256u) * qblk_bytes);
            p_qkv->patch_addr(kVT_E, s.k_blks + uint64_t(kb) * kvblk_bytes);
            p_qkv->patch_addr(kVT_F, s.v_blks + uint64_t(kb) * kvblk_bytes);
            p_qkv->patch_srf(kVS_0, nv);

            DirectPlan* two[] = {p_ln, p_qkv};
            s.rt->run_chain_mapped_io(two, {}, {});
        }
        if (l == 0) {
            dump_bf("L0_ln1",  s.h_norm, size_t(N) * 1152u);
            dump_bf("L0_qkv",  s.h_qkv,  size_t(N) * 3456u);
            dump_bf("L0_q0",   s.q_blks, 16u * 256u * 72u);
            dump_bf("L0_k0",   s.k_blks, 16u * TB * 72u);
            dump_bf("L0_v0",   s.v_blks, 16u * TB * 72u);
        }

        // 3b. Online Flash-Attention across all Q blocks [0..n_qblks-1] x KV blocks [0..n_kvblks-1]
        // Chained into ONE single SCAL submit per Q-block (all n_kvblks + normalize fused with 0 host sync)!
        std::vector<DirectPlan*> fa_chain;
        fa_chain.reserve(n_kvblks + 1u);
        for (uint32_t qb = 0; qb < n_qblks; ++qb) {
            const uint64_t q_addr = s.q_blks + uint64_t(qb) * qblk_bytes;
            fa_chain.clear();
            if (!use_big) {
                auto* p_fa = s.pl_fa_step_256.get();
                p_fa->patch_addr(kVT_A, q_addr);
                p_fa->patch_srf(kVS_1, N);
                fa_chain.push_back(p_fa);
            } else {
                for (uint32_t kb = 0; kb < n_kvblks; ++kb) {
                    auto* p_fa = s.pl_fa_kb[kb].get();
                    p_fa->patch_addr(kVT_A, q_addr);
                    p_fa->patch_srf(kVS_1, N);
                    fa_chain.push_back(p_fa);
                }
            }
            auto* p_norm = s.pl_fa_norm.get();
            p_norm->patch_srf(kVS_0, N);
            p_norm->patch_srf(kVS_1, qb * 256u);
            fa_chain.push_back(p_norm);
            s.rt->run_chain_mapped_io(fa_chain, {}, {});
            if (l == 0 && qb == 0) {
                dump_f32("L0_fa_S",  s.s_sram, 16u * 256u * TB);
                dump_bf ("L0_fa_P",  s.p_sram, 16u * 256u * TB);
                dump_f32("L0_fa_st", s.st_sram, 16u * 256u * 3u * 64u);
                dump_bf ("L0_fa_Ot", s.o_tile, 16u * 256u * 72u);
                dump_f32("L0_fa_Oa", s.o_acc,  16u * 256u * 128u);
            }
        }
        if (l == 0) dump_bf("L0_attn_out", s.h_tmp, size_t(N) * 1152u);

        // 3c. O-Proj + Resid + LN2 + MLP + Resid (fused per TB chunk!)
        for (uint32_t off = 0; off < N_pad; off += TB) {
            const uint64_t row_off = uint64_t(off) * 1152ull * 2ull;
            auto* p_o = s.pl_o_res[use_big].get();
            p_o->patch_addr(kVT_A, s.h_tmp + row_off);
            p_o->patch_addr(kVT_B, w.o_w);
            p_o->patch_addr(kVT_C, w.o_b);
            p_o->patch_addr(kVT_D, s.h_cur + row_off);

            auto* p_ln2 = s.pl_ln[use_big].get();
            p_ln2->patch_addr(kVT_A, s.h_cur  + row_off);
            p_ln2->patch_addr(kVT_B, w.ln2_w);
            p_ln2->patch_addr(kVT_C, w.ln2_b);
            p_ln2->patch_addr(kVT_D, s.h_norm + row_off);

            auto* p_mlp = s.pl_mlp[use_big].get();
            p_mlp->patch_addr(kVT_A, s.h_norm + row_off);
            p_mlp->patch_addr(kVT_B, w.fc1_w);
            p_mlp->patch_addr(kVT_C, w.fc1_b);
            p_mlp->patch_addr(kVT_D, w.fc2_w);
            p_mlp->patch_addr(kVT_E, w.fc2_b);
            p_mlp->patch_addr(kVT_F, s.h_cur + row_off);

            DirectPlan* three[] = {p_o, p_ln2, p_mlp};
            s.rt->run_chain_mapped_io(three, {}, {});
        }
        if (l == 0 || l == s.cfg.layers - 1) dump_bf(l == 0 ? "L0_end" : "L26_end", s.h_cur, size_t(N) * 1152u);
    }

    // 4. Perceive 2x2 Merger: RMSNorm Gather -> proj0 (4608->4608) + GELU -> proj2 (4608->3072)
    const uint32_t mh = gh / 2u;
    const uint32_t mw = gw / 2u;
    const uint32_t M = mh * mw;
    {
        auto* pg = s.pl_perc_gath.get();
        pg->patch_srf(kVS_0, gh);
        pg->patch_srf(kVS_1, gw);
        run_one(pg);
    }
    dump_bf("perc_gath", s.p_gather, size_t(M) * 4608u);
    const int pi = (M <= 64u) ? 0 : ((M <= 256u) ? 1 : 2);
    const uint32_t PTB = (pi == 0) ? 64u : ((pi == 1) ? 256u : 1024u);
    const uint32_t M_pad = uint32_t(align_up(M, PTB));
    for (uint32_t off = 0; off < M_pad; off += PTB) {
        auto* pm = s.pl_perc_mlp[pi].get();
        pm->patch_addr(kVT_A, s.p_gather + uint64_t(off) * 4608ull * 2ull);
        pm->patch_addr(kVT_B, s.p_out    + uint64_t(off) * 3072ull * 2ull);
        run_one(pm);
    }
    dump_bf("perc_out", s.p_out, size_t(M) * 3072u);

    // 5. Download merged [M, 3072] BF16 -> append per-row perceive.image_newline -> [mh*(mw+1), 3072] BF16!
    const uint32_t out_h = s.cfg.out_hidden_size;  // 3072
    std::vector<uint16_t> merged(size_t(M) * out_h);
    {
        constexpr uint64_t kChunk = 16ull << 20;
        auto* dp = reinterpret_cast<uint8_t*>(merged.data());
        const uint64_t tot = merged.size() * 2u;
        for (uint64_t off = 0; off < tot; off += kChunk) {
            s.rt->pdma_d2h_sync(s.p_out + off, dp + off, std::min(kChunk, tot - off));
        }
    }

    std::vector<uint16_t> final_out(size_t(mh) * size_t(mw + 1u) * out_h);
    for (uint32_t r = 0; r < mh; ++r) {
        uint16_t* dst = final_out.data() + size_t(r) * size_t(mw + 1u) * out_h;
        std::memcpy(dst, merged.data() + size_t(r) * size_t(mw) * out_h, size_t(mw) * out_h * 2u);
        std::memcpy(dst + size_t(mw) * out_h, s.image_newline_bf16.data(), size_t(out_h) * 2u);
    }

    s.last_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return final_out;
}

}  // namespace g2e
