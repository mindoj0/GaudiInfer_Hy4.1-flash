// Shared OpenAI-compatible HTTP frontend, AVX2 vectorized sampler, and CLI option parser.
#include "common.hpp"

#include "g2e/hy4_parser.hpp"
#include "g2e/inkling_parser.hpp"
#include "g2e/mistral_parser.hpp"
#include "g2e/muse_parser.hpp"
#include "g2e/qwen3_parser.hpp"
#include "httplib/httplib.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <functional>
#include <limits>
#include <list>
#include <sstream>
#include <string_view>
#include <unordered_map>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>

namespace g2e::server {

std::string error_json(const std::string& msg, const std::string& type, int code) {
    ojson e;
    e["error"] = {{"message", msg}, {"type", type}, {"param", nullptr}, {"code", code}};
    return e.dump();
}

std::string read_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

// ---- Fast exact vectorized softmax helpers (AVX2+FMA on x86_64, scalar fallback elsewhere) --------------------
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
namespace {
static inline bool has_avx2_fma() {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}

__attribute__((target("avx2,fma")))
static inline __m256 avx2_expf_neg(__m256 x) {
    const __m256 log2e  = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
    const __m256 ln2_lo = _mm256_set1_ps(1.42860676533018705e-6f);
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(kf, ln2_hi, x);
    r = _mm256_fnmadd_ps(kf, ln2_lo, r);
    __m256 p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    const __m256i ki = _mm256_cvtps_epi32(kf);
    const __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
    return _mm256_mul_ps(p, pow2k);
}

__attribute__((target("avx2,fma")))
static inline double avx2_hsum8(__m256 v) {
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, v);
    return (double(tmp[0]) + double(tmp[1])) + (double(tmp[2]) + double(tmp[3])) +
           (double(tmp[4]) + double(tmp[5])) + (double(tmp[6]) + double(tmp[7]));
}

__attribute__((target("avx2,fma")))
static std::pair<float, int32_t> fast_max_avx2(const float* lp, size_t V) {
    __m256 vmax = _mm256_set1_ps(lp[0]);
    size_t i = 0;
    for (; i + 32 <= V; i += 32) {
        __m256 m0 = _mm256_max_ps(_mm256_loadu_ps(lp + i),      _mm256_loadu_ps(lp + i + 8));
        __m256 m1 = _mm256_max_ps(_mm256_loadu_ps(lp + i + 16), _mm256_loadu_ps(lp + i + 24));
        vmax = _mm256_max_ps(vmax, _mm256_max_ps(m0, m1));
    }
    alignas(32) float mb[8];
    _mm256_store_ps(mb, vmax);
    float mx = mb[0];
    for (int k = 1; k < 8; ++k) if (mb[k] > mx) mx = mb[k];
    for (; i < V; ++i) if (lp[i] > mx) mx = lp[i];
    const __m256 vmx = _mm256_set1_ps(mx);
    for (size_t j = 0; j + 8 <= V; j += 8) {
        const int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(lp + j), vmx, _CMP_EQ_OQ));
        if (__builtin_expect(mask != 0, 0)) return {mx, int32_t(j + size_t(__builtin_ctz(uint32_t(mask))))};
    }
    for (size_t j = V & ~size_t(7); j < V; ++j) if (lp[j] == mx) return {mx, int32_t(j)};
    return {mx, 0};
}

__attribute__((target("avx2,fma")))
static double softmax_sum_collect_avx2(const float* lp, size_t V, float mx, float inv_t,
                                       float cut_lg, float hi_lg,
                                       std::vector<std::pair<float, int32_t>>* hi_out) {
    const __m256 v_mx    = _mm256_set1_ps(mx);
    const __m256 v_inv_t = _mm256_set1_ps(inv_t);
    const __m256 v_cut   = _mm256_set1_ps(cut_lg);
    const __m256 v_hi    = _mm256_set1_ps(hi_lg);
    const __m256 v_m30   = _mm256_set1_ps(-30.0f);
    double Z = 0.0;
    size_t i = 0;
    while (i + 8 <= V) {
        const size_t blk_end = std::min(V & ~size_t(7), i + 2048);
        __m256 vsum = _mm256_setzero_ps();
        for (; i < blk_end; i += 8) {
            const __m256 v = _mm256_loadu_ps(lp + i);
            const __m256 m_cut = _mm256_cmp_ps(v, v_cut, _CMP_GT_OQ);
            if (__builtin_expect(_mm256_movemask_ps(m_cut) == 0, 0)) continue;
            const __m256 z = _mm256_mul_ps(_mm256_sub_ps(v, v_mx), v_inv_t);
            const __m256 e = _mm256_and_ps(avx2_expf_neg(_mm256_max_ps(z, v_m30)), m_cut);
            vsum = _mm256_add_ps(vsum, e);
            if (hi_out) {
                uint32_t hm = uint32_t(_mm256_movemask_ps(_mm256_cmp_ps(v, v_hi, _CMP_GT_OQ)));
                if (__builtin_expect(hm != 0u, 0)) {
                    while (hm) {
                        const uint32_t b = uint32_t(__builtin_ctz(hm));
                        hm &= hm - 1u;
                        hi_out->push_back({(lp[i + b] - mx) * inv_t, int32_t(i + b)});
                    }
                }
            }
        }
        Z += avx2_hsum8(vsum);
    }
    for (; i < V; ++i) {
        const float v = lp[i];
        if (v > cut_lg) {
            const float z = (v - mx) * inv_t;
            Z += std::exp(double(z));
            if (hi_out && v > hi_lg) hi_out->push_back({z, int32_t(i)});
        }
    }
    return Z;
}

__attribute__((target("avx2,fma")))
static int32_t softmax_draw_bg_avx2(const float* lp, size_t V, float mx, float inv_t, float cut_lg,
                                    double rem, int32_t fallback, const int32_t* skip_sorted, int n_skip) {
    const __m256 v_mx    = _mm256_set1_ps(mx);
    const __m256 v_inv_t = _mm256_set1_ps(inv_t);
    const __m256 v_cut   = _mm256_set1_ps(cut_lg);
    const __m256 v_m30   = _mm256_set1_ps(-30.0f);
    int sp = 0;
    int32_t last_ok = fallback;
    size_t i = 0;
    for (; i + 8 <= V; i += 8) {
        const __m256 v = _mm256_loadu_ps(lp + i);
        const __m256 m_cut = _mm256_cmp_ps(v, v_cut, _CMP_GT_OQ);
        const int cm = _mm256_movemask_ps(m_cut);
        if (__builtin_expect(cm == 0, 0)) {
            while (sp < n_skip && skip_sorted[sp] < int32_t(i + 8)) ++sp;
            continue;
        }
        const __m256 z = _mm256_mul_ps(_mm256_sub_ps(v, v_mx), v_inv_t);
        const __m256 e = _mm256_and_ps(avx2_expf_neg(_mm256_max_ps(z, v_m30)), m_cut);
        const bool has_skip = (sp < n_skip && skip_sorted[sp] < int32_t(i + 8));
        if (!has_skip) {
            const double cs = avx2_hsum8(e);
            if (rem > cs) {
                rem -= cs;
                last_ok = int32_t(i + 7);
                continue;
            }
        }
        alignas(32) float ev[8];
        _mm256_store_ps(ev, e);
        for (int b = 0; b < 8; ++b) {
            const int32_t idx = int32_t(i + size_t(b));
            if (sp < n_skip && skip_sorted[sp] == idx) { ++sp; continue; }
            if (cm & (1 << b)) {
                last_ok = idx;
                rem -= double(ev[b]);
                if (rem <= 0.0) return idx;
            }
        }
    }
    for (; i < V; ++i) {
        const int32_t idx = int32_t(i);
        if (sp < n_skip && skip_sorted[sp] == idx) { ++sp; continue; }
        if (lp[i] > cut_lg) {
            last_ok = idx;
            rem -= std::exp(double((lp[i] - mx) * inv_t));
            if (rem <= 0.0) return idx;
        }
    }
    return last_ok;
}
}  // namespace
#endif

std::pair<float, int32_t> fast_max_and_argmax(const float* lp, size_t V) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (has_avx2_fma()) return fast_max_avx2(lp, V);
#endif
    float mx = lp[0];
    int32_t best = 0;
    for (size_t i = 1; i < V; ++i) {
        if (lp[i] > mx) { mx = lp[i]; best = int32_t(i); }
    }
    return {mx, best};
}

double fast_softmax_sum_collect(const float* lp, size_t V, float mx, float inv_t,
                                float cut_lg, float hi_lg,
                                std::vector<std::pair<float, int32_t>>* hi_out) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (has_avx2_fma()) return softmax_sum_collect_avx2(lp, V, mx, inv_t, cut_lg, hi_lg, hi_out);
#endif
    double Z = 0.0;
    for (size_t i = 0; i < V; ++i) {
        const float v = lp[i];
        if (v > cut_lg) {
            const float z = (v - mx) * inv_t;
            Z += std::exp(double(z));
            if (hi_out && v > hi_lg) hi_out->push_back({z, int32_t(i)});
        }
    }
    return Z;
}

int32_t fast_softmax_draw_bg(const float* lp, size_t V, float mx, float inv_t, float cut_lg,
                             double rem, int32_t fallback, const int32_t* skip_sorted, int n_skip) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (has_avx2_fma()) return softmax_draw_bg_avx2(lp, V, mx, inv_t, cut_lg, rem, fallback, skip_sorted, n_skip);
#endif
    int sp = 0;
    int32_t last_ok = fallback;
    for (size_t i = 0; i < V; ++i) {
        const int32_t idx = int32_t(i);
        if (sp < n_skip && skip_sorted[sp] == idx) { ++sp; continue; }
        if (lp[i] > cut_lg) {
            last_ok = idx;
            rem -= std::exp(double((lp[i] - mx) * inv_t));
            if (rem <= 0.0) return idx;
        }
    }
    return last_ok;
}

std::vector<std::pair<int32_t, double>> build_target_dist(const float* lg, size_t V, const SamplingParams& p) {
    if (p.greedy()) {
        return {{fast_max_and_argmax(lg, V).second, 1.0}};
    }
    const float inv_t = 1.0f / p.temperature;
    std::vector<std::pair<float, int32_t>> c;
    auto cmp = [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    if (p.top_k > 0 && size_t(p.top_k) <= 512 && size_t(p.top_k) < V) {
        const size_t K = size_t(p.top_k);
        std::vector<std::pair<float, int32_t>> h(K);
        for (size_t i = 0; i < K; ++i) h[i] = {lg[i], int32_t(i)};
        auto worse = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
            return a.first < b.first || (a.first == b.first && a.second > b.second);
        };
        auto sift_down = [&](size_t pos) {
            const auto val = h[pos];
            while (true) {
                const size_t l = 2 * pos + 1;
                if (l >= K) break;
                const size_t r = l + 1;
                const size_t sm = (r < K && worse(h[r], h[l])) ? r : l;
                if (!worse(h[sm], val)) break;
                h[pos] = h[sm];
                pos = sm;
            }
            h[pos] = val;
        };
        for (size_t i = K / 2; i-- > 0;) sift_down(i);
        float thresh = h[0].first;
        for (size_t i = K; i < V; ++i) {
            const float v = lg[i];
            if (__builtin_expect(v > thresh, 0)) {
                h[0] = {v, int32_t(i)};
                sift_down(0);
                thresh = h[0].first;
            }
        }
        std::sort(h.begin(), h.end(), cmp);
        const float mx = h[0].first;
        c.reserve(K);
        for (const auto& [v, id] : h) {
            const float z = (v - mx) * inv_t;
            if (z > -30.f) c.push_back({z, id});
            else break;
        }
    } else {
        const auto [mx, best_id] = fast_max_and_argmax(lg, V);
        float cut_z = -30.f;
        if (p.top_k <= 0 && p.top_p >= 1.0f && p.min_p > 0.0f)
            cut_z = std::max(cut_z, std::log(p.min_p) - 1e-4f);
        const float cut_lg = mx + cut_z * p.temperature;
        if (p.top_k <= 0 && p.top_p < 1.0f) {
            auto finish_exact_topp = [&](double Z_total) -> std::vector<std::pair<int32_t, double>> {
                std::sort(c.begin(), c.end(), cmp);
                std::vector<double> pr(c.size());
                const double thr_p = double(p.top_p) * Z_total;
                double acc = 0.0;
                size_t n = c.size();
                for (size_t i = 0; i < c.size(); ++i) {
                    pr[i] = std::exp(double(c[i].first));
                    acc += pr[i];
                    if (acc >= thr_p) { n = i + 1; break; }
                }
                if (p.min_p > 0.0f) {
                    const double thr_m = double(p.min_p) * pr[0];
                    size_t m = 0;
                    while (m < n && pr[m] >= thr_m) ++m;
                    n = std::max<size_t>(m, 1);
                }
                double tot = 0.0;
                for (size_t i = 0; i < n; ++i) tot += pr[i];
                std::vector<std::pair<int32_t, double>> dist;
                dist.reserve(n);
                const double inv_tot = 1.0 / tot;
                for (size_t i = 0; i < n; ++i) dist.push_back({c[i].second, pr[i] * inv_tot});
                return dist;
            };
            c.reserve(512);
            const float hi_z1 = -8.0f;
            const double Z_total = fast_softmax_sum_collect(lg, V, mx, inv_t, cut_lg, mx + hi_z1 * p.temperature, &c);
            if (!(Z_total > 0.0)) return {{best_id, 1.0}};
            const double thr_p = double(p.top_p) * Z_total;
            const bool minp_ok1 = (p.min_p <= 0.0f || double(p.min_p) > std::exp(double(hi_z1)));
            if (minp_ok1 && !c.empty()) {
                double sum_hi = 0.0;
                for (const auto& [z, _] : c) sum_hi += std::exp(double(z));
                if (sum_hi >= thr_p) return finish_exact_topp(Z_total);
            }
            const float hi_z2 = -12.0f;
            const bool minp_ok2 = (p.min_p <= 0.0f || double(p.min_p) > std::exp(double(hi_z2)));
            if (minp_ok2) {
                c.clear();
                const float hi_lg2 = mx + hi_z2 * p.temperature;
                double sum_hi = 0.0;
                for (size_t i = 0; i < V; ++i) {
                    if (__builtin_expect(lg[i] > hi_lg2, 0)) {
                        const float z = (lg[i] - mx) * inv_t;
                        c.push_back({z, int32_t(i)});
                        sum_hi += std::exp(double(z));
                    }
                }
                if (!c.empty() && sum_hi >= thr_p) return finish_exact_topp(Z_total);
            }
            c.clear();
        }
        c.reserve(4096);
        for (size_t i = 0; i < V; ++i) {
            if (lg[i] > cut_lg) c.push_back({(lg[i] - mx) * inv_t, int32_t(i)});
        }
        if (c.empty()) return {{best_id, 1.0}};
        if (p.top_k > 0 && size_t(p.top_k) < c.size()) {
            std::nth_element(c.begin(), c.begin() + long(p.top_k), c.end(), cmp);
            c.resize(size_t(p.top_k));
        }
        std::sort(c.begin(), c.end(), cmp);
    }
    if (c.empty()) return {{0, 1.0}};
    double sum = 0;
    std::vector<double> pr(c.size());
    for (size_t i = 0; i < c.size(); ++i) sum += pr[i] = std::exp(double(c[i].first));
    size_t n = c.size();
    if (p.top_p < 1.0f) {
        double acc = 0;
        for (size_t i = 0; i < c.size(); ++i) {
            acc += pr[i] / sum;
            if (acc >= p.top_p) { n = i + 1; break; }
        }
    }
    if (p.min_p > 0.0f) {
        const double thr = p.min_p * pr[0];
        size_t m = 0;
        while (m < n && pr[m] >= thr) ++m;
        n = std::max<size_t>(m, 1);
    }
    double tot = 0;
    for (size_t i = 0; i < n; ++i) tot += pr[i];
    std::vector<std::pair<int32_t, double>> dist;
    dist.reserve(n);
    const double inv_tot = 1.0 / tot;
    for (size_t i = 0; i < n; ++i) dist.push_back({c[i].second, pr[i] * inv_tot});
    return dist;
}

int32_t draw_dist(const std::vector<std::pair<int32_t, double>>& dist, std::mt19937_64& rng) {
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    for (const auto& [id, pr] : dist) {
        u -= pr;
        if (u <= 0.0) return id;
    }
    return dist.back().first;
}

int32_t sample_logits(const std::vector<float>& lg, const SamplingParams& p, std::mt19937_64& rng) {
    if (p.greedy()) return fast_max_and_argmax(lg.data(), lg.size()).second;
    if (p.top_k <= 0 && p.top_p >= 1.0f && p.min_p <= 0.0f) {
        const size_t V = lg.size();
        const float* lp = lg.data();
        const auto [mx, best] = fast_max_and_argmax(lp, V);
        const float inv_t = 1.0f / p.temperature;
        const float cut_lg = mx - 30.0f * p.temperature;
        const double Z = fast_softmax_sum_collect(lp, V, mx, inv_t, cut_lg, 1e30f, nullptr);
        if (!(Z > 0.0)) return best;
        const double rem = std::uniform_real_distribution<double>(0.0, 1.0)(rng) * Z;
        return fast_softmax_draw_bg(lp, V, mx, inv_t, cut_lg, rem, best, nullptr, 0);
    }
    return draw_dist(build_target_dist(lg.data(), lg.size(), p), rng);
}

uint64_t job_image_salt(const Job& job) {
    uint64_t salt = 0;
    for (const auto& im : job.images) {
        uint64_t hh = 0x9e3779b97f4a7c15ull ^ (uint64_t(im.grid_h) << 32 | im.grid_w);
        const auto* wds = reinterpret_cast<const uint32_t*>(im.patches.data());
        for (size_t i = 0; i < im.patches.size(); ++i) hh = (hh ^ wds[i]) * 0x100000001b3ull;
        if (im.has_content_hash)
            for (uint8_t b : im.content_hash) hh = (hh ^ uint64_t(b)) * 0x100000001b3ull;
        salt = (salt ^ hh) * 0xff51afd7ed558ccdull;
    }
    return salt;
}

// ---- Fast single-pass 256-byte LUT Base64 decoder (standard + URL-safe) ------------------------------------
namespace {

// 0..63: valid base64 ('A'-'Z','a'-'z','0'-'9','+','/', and URL-safe '-','_')
// -2: ASCII whitespace ('\t', '\n', '\r', ' ')
// -3: padding ('=')
// -1: invalid
static constexpr int8_t kB64Lut[256] = {
    // 0x00..0x0F (9='\t', 10='\n', 13='\r')
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -2, -2, -1, -1, -2, -1, -1,
    // 0x10..0x1F
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    // 0x20..0x2F (32=' ', 43='+', 45='-', 47='/')
    -2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 62, -1, 62, -1, 63,
    // 0x30..0x3F (48..57='0'..'9' -> 52..61, 61='=' -> -3)
    52, 53, 54, 55, 56, 57, 58, 59, 60, 61, -1, -1, -1, -3, -1, -1,
    // 0x40..0x4F (65..79='A'..'O' -> 0..14)
    -1,  0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14,
    // 0x50..0x5F (80..90='P'..'Z' -> 15..25, 95='_' -> 63)
    15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, -1, -1, -1, -1, 63,
    // 0x60..0x6F (97..111='a'..'o' -> 26..40)
    -1, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
    // 0x70..0x7F (112..122='p'..'z' -> 41..51)
    41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, -1, -1, -1, -1, -1,
    // 0x80..0xFF
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
    -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
};

static_assert(kB64Lut[uint8_t('A')] == 0 && kB64Lut[uint8_t('Z')] == 25 &&
              kB64Lut[uint8_t('a')] == 26 && kB64Lut[uint8_t('z')] == 51 &&
              kB64Lut[uint8_t('0')] == 52 && kB64Lut[uint8_t('9')] == 61 &&
              kB64Lut[uint8_t('+')] == 62 && kB64Lut[uint8_t('-')] == 62 &&
              kB64Lut[uint8_t('/')] == 63 && kB64Lut[uint8_t('_')] == 63 &&
              kB64Lut[uint8_t('=')] == -3 && kB64Lut[uint8_t(' ')] == -2 &&
              kB64Lut[uint8_t('\t')] == -2 && kB64Lut[uint8_t('\n')] == -2 &&
              kB64Lut[uint8_t('\r')] == -2);

// ---- Self-contained FIPS-180-4 SHA-256 (SHA-NI accelerated on x86_64 when available, scalar fallback) ------
constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

inline uint32_t sha256_rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

void sha256_compress_scalar(uint32_t h[8], const uint8_t* data, size_t n_blocks) {
    for (size_t blk = 0; blk < n_blocks; ++blk, data += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(data[4 * i]) << 24) | (uint32_t(data[4 * i + 1]) << 16) |
                   (uint32_t(data[4 * i + 2]) << 8) | uint32_t(data[4 * i + 3]);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = sha256_rotr32(w[i - 15], 7) ^ sha256_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = sha256_rotr32(w[i - 2], 17) ^ sha256_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = sha256_rotr32(e, 6) ^ sha256_rotr32(e, 11) ^ sha256_rotr32(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + S1 + ch + kSha256K[i] + w[i];
            const uint32_t S0 = sha256_rotr32(a, 2) ^ sha256_rotr32(a, 13) ^ sha256_rotr32(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
static inline bool has_sha_ni() {
    static const bool ok = __builtin_cpu_supports("sha") && __builtin_cpu_supports("sse4.1");
    return ok;
}

__attribute__((target("sha,sse4.1")))
static void sha256_compress_shani(uint32_t state[8], const uint8_t* data, size_t n_blocks) {
    // _mm_sha256rnds2_epu32 lanes [0..3]: state0=[F,E,B,A], state1=[H,G,D,C]
    __m128i state0 = _mm_set_epi32(int(state[0]), int(state[1]), int(state[4]), int(state[5]));
    __m128i state1 = _mm_set_epi32(int(state[2]), int(state[3]), int(state[6]), int(state[7]));
    const __m128i shuf_mask = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);

#define G2E_SHA256_ROUNDS4(MSG, R)                                                                        \
    do {                                                                                                  \
        __m128i wk_ = _mm_add_epi32((MSG), _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSha256K + (R)))); \
        state1 = _mm_sha256rnds2_epu32(state1, state0, wk_);                                              \
        wk_ = _mm_shuffle_epi32(wk_, 0x0E);                                                               \
        state0 = _mm_sha256rnds2_epu32(state0, state1, wk_);                                              \
    } while (0)

#define G2E_SHA256_NEXT_MSG(M0, M1, M2, M3)                                                               \
    do {                                                                                                  \
        (M0) = _mm_sha256msg1_epu32((M0), (M1));                                                          \
        (M0) = _mm_add_epi32((M0), _mm_alignr_epi8((M3), (M2), 4));                                       \
        (M0) = _mm_sha256msg2_epu32((M0), (M3));                                                          \
    } while (0)

    for (size_t blk = 0; blk < n_blocks; ++blk, data += 64) {
        const __m128i abef_save = state0;
        const __m128i cdgh_save = state1;

        __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 0)), shuf_mask);
        __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 16)), shuf_mask);
        __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 32)), shuf_mask);
        __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(data + 48)), shuf_mask);

        G2E_SHA256_ROUNDS4(msg0, 0);
        G2E_SHA256_ROUNDS4(msg1, 4);
        G2E_SHA256_ROUNDS4(msg2, 8);
        G2E_SHA256_ROUNDS4(msg3, 12);

        for (int r = 16; r < 64; r += 16) {
            G2E_SHA256_NEXT_MSG(msg0, msg1, msg2, msg3); G2E_SHA256_ROUNDS4(msg0, r);
            G2E_SHA256_NEXT_MSG(msg1, msg2, msg3, msg0); G2E_SHA256_ROUNDS4(msg1, r + 4);
            G2E_SHA256_NEXT_MSG(msg2, msg3, msg0, msg1); G2E_SHA256_ROUNDS4(msg2, r + 8);
            G2E_SHA256_NEXT_MSG(msg3, msg0, msg1, msg2); G2E_SHA256_ROUNDS4(msg3, r + 12);
        }

        state0 = _mm_add_epi32(state0, abef_save);
        state1 = _mm_add_epi32(state1, cdgh_save);
    }

#undef G2E_SHA256_NEXT_MSG
#undef G2E_SHA256_ROUNDS4

    alignas(16) uint32_t s0[4], s1[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(s0), state0);
    _mm_store_si128(reinterpret_cast<__m128i*>(s1), state1);
    state[0] = s0[3]; state[1] = s0[2]; state[4] = s0[1]; state[5] = s0[0];
    state[2] = s1[3]; state[3] = s1[2]; state[6] = s1[1]; state[7] = s1[0];
}
#endif

// ---- Zero-copy Raw Encoded Video SHA-256 -> Preprocessed MuseVideo Bounded LRU Cache ------------------------
constexpr uint64_t kDefaultVideoDecodeCacheMib = 2048ull;
constexpr size_t kVideoDecodeCacheMaxEntries = 4u;

uint64_t effective_video_decode_cache_bytes() {
    const char* env = std::getenv("G2E_MUSE_VIDEO_DECODE_CACHE_MIB");
    if (!env || !*env) return kDefaultVideoDecodeCacheMib << 20;
    const char* b = env;
    const char* e = env + std::strlen(env);
    while (b < e && (*b == ' ' || *b == '\t' || *b == '\r' || *b == '\n')) ++b;
    while (e > b && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) --e;
    if (b == e) return kDefaultVideoDecodeCacheMib << 20;
    if (*b == '-') return 0ull;
    uint64_t mib = 0;
    const auto parsed = std::from_chars(b, e, mib);
    if (parsed.ec != std::errc() || parsed.ptr != e)
        return kDefaultVideoDecodeCacheMib << 20;
    if (mib == 0) return 0ull;
    const uint64_t max_mib = std::numeric_limits<uint64_t>::max() >> 20;
    return std::min(mib, max_mib) << 20;
}

uint64_t muse_video_entry_bytes(const MuseVideo& v) {
    return uint64_t(v.patches.size()) * sizeof(float) +
           uint64_t(v.pair_timestamps.size()) * sizeof(double) +
           uint64_t(v.group_hashes.size()) * 32ull;
}

std::string sha256_hex_prefix(const std::array<uint8_t, 32>& d, size_t n_bytes = 6) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(n_bytes * 2);
    for (size_t i = 0; i < n_bytes && i < d.size(); ++i) {
        out.push_back(kHex[d[i] >> 4]);
        out.push_back(kHex[d[i] & 0xFu]);
    }
    return out;
}

struct VideoDecodeCacheKey {
    uintptr_t backend_ptr = 0;
    uint64_t backend_uid = 0;
    std::array<uint8_t, 32> sha256{};
    bool operator==(const VideoDecodeCacheKey&) const = default;
};

struct VideoDecodeCacheKeyHash {
    size_t operator()(const VideoDecodeCacheKey& k) const noexcept {
        uint64_t h = 0xcbf29ce484222325ull;
        auto mix64 = [&](uint64_t x) {
            h ^= x;
            h *= 0x100000001b3ull;
        };
        mix64(uint64_t(k.backend_ptr));
        mix64(k.backend_uid);
        for (size_t i = 0; i < 32; i += 8) {
            uint64_t w = 0;
            std::memcpy(&w, k.sha256.data() + i, sizeof(w));
            mix64(w);
        }
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        h *= 0xc4ceb9fe1a85ec53ull;
        h ^= h >> 33;
        return size_t(h);
    }
};

class VideoDecodeCache {
public:
    std::shared_ptr<const MuseVideo> lookup(const VideoDecodeCacheKey& key, uint64_t budget_bytes,
                                            uint64_t& out_entry_bytes, VideoDecodeCacheStats& out_stats) {
        std::vector<std::shared_ptr<const MuseVideo>> to_free;
        std::shared_ptr<const MuseVideo> result;
        {
            std::lock_guard lk(mu_);
            sync_budget_locked(budget_bytes, to_free);
            if (budget_bytes_ == 0) {
                out_stats = snapshot_locked();
                return nullptr;
            }
            auto it = index_.find(key);
            if (it == index_.end()) {
                ++misses_;
                out_stats = snapshot_locked();
                return nullptr;
            }
            lru_.splice(lru_.begin(), lru_, it->second);
            ++hits_;
            out_entry_bytes = it->second->bytes;
            result = it->second->video;
            out_stats = snapshot_locked();
        }
        return result;
    }

    std::shared_ptr<const MuseVideo> store(const VideoDecodeCacheKey& key,
                                           std::shared_ptr<const MuseVideo> vid,
                                           uint64_t entry_bytes, uint64_t budget_bytes,
                                           bool& stored, bool& skipped_oversize,
                                           VideoDecodeCacheStats& out_stats) {
        stored = false;
        skipped_oversize = false;
        std::vector<std::shared_ptr<const MuseVideo>> to_free;
        std::shared_ptr<const MuseVideo> result = vid;
        {
            std::lock_guard lk(mu_);
            sync_budget_locked(budget_bytes, to_free);
            if (budget_bytes_ == 0) {
                out_stats = snapshot_locked();
                return result;
            }
            if (entry_bytes > budget_bytes_) {
                skipped_oversize = true;
                out_stats = snapshot_locked();
                return result;
            }
            auto it = index_.find(key);
            if (it != index_.end()) {
                lru_.splice(lru_.begin(), lru_, it->second);
                result = it->second->video;
                out_stats = snapshot_locked();
                return result;
            }
            while (!lru_.empty() &&
                   (lru_.size() >= kVideoDecodeCacheMaxEntries ||
                    used_bytes_ > budget_bytes_ - entry_bytes)) {
                evict_lru_locked(to_free);
            }
            lru_.emplace_front(Entry{key, vid, entry_bytes});
            index_.emplace(key, lru_.begin());
            used_bytes_ += entry_bytes;
            stored = true;
            out_stats = snapshot_locked();
        }
        return result;
    }

    void disable_and_clear() {
        std::vector<std::shared_ptr<const MuseVideo>> to_free;
        {
            std::lock_guard lk(mu_);
            sync_budget_locked(0, to_free);
        }
    }

    void clear_all() {
        std::vector<std::shared_ptr<const MuseVideo>> to_free;
        {
            std::lock_guard lk(mu_);
            for (auto& e : lru_) to_free.push_back(std::move(e.video));
            lru_.clear();
            index_.clear();
            used_bytes_ = 0;
            hits_ = 0;
            misses_ = 0;
            evictions_ = 0;
        }
    }

    VideoDecodeCacheStats stats() const {
        std::lock_guard lk(mu_);
        return snapshot_locked();
    }

private:
    struct Entry {
        VideoDecodeCacheKey key;
        std::shared_ptr<const MuseVideo> video;
        uint64_t bytes = 0;
    };

    void evict_lru_locked(std::vector<std::shared_ptr<const MuseVideo>>& to_free) {
        auto back = std::prev(lru_.end());
        used_bytes_ -= back->bytes;
        to_free.push_back(std::move(back->video));
        index_.erase(back->key);
        lru_.erase(back);
        ++evictions_;
    }

    void sync_budget_locked(uint64_t budget_bytes,
                            std::vector<std::shared_ptr<const MuseVideo>>& to_free) {
        budget_bytes_ = budget_bytes;
        if (budget_bytes_ == 0) {
            for (auto& e : lru_) to_free.push_back(std::move(e.video));
            lru_.clear();
            index_.clear();
            used_bytes_ = 0;
            return;
        }
        while (!lru_.empty() &&
               (lru_.size() > kVideoDecodeCacheMaxEntries || used_bytes_ > budget_bytes_)) {
            evict_lru_locked(to_free);
        }
    }

    VideoDecodeCacheStats snapshot_locked() const {
        return VideoDecodeCacheStats{lru_.size(), used_bytes_, budget_bytes_,
                                     hits_, misses_, evictions_};
    }

    mutable std::mutex mu_;
    std::list<Entry> lru_;
    std::unordered_map<VideoDecodeCacheKey, std::list<Entry>::iterator, VideoDecodeCacheKeyHash> index_;
    uint64_t budget_bytes_ = kDefaultVideoDecodeCacheMib << 20;
    uint64_t used_bytes_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evictions_ = 0;
};

VideoDecodeCache& global_video_decode_cache() {
    static VideoDecodeCache cache;
    return cache;
}

}  // namespace

std::vector<uint8_t> decode_raw_base64_bytes(std::string_view b64_str, const std::string& kind,
                                             size_t max_bytes) {
    const size_t len = b64_str.size();
    const uint8_t* p = reinterpret_cast<const uint8_t*>(b64_str.data());
    std::vector<uint8_t> bytes;
    const size_t est = (len / 4) * 3 + 3;
    bytes.reserve(std::min<size_t>(est, max_bytes > 0 ? max_bytes : std::numeric_limits<size_t>::max()));

    uint32_t acc = 0;
    int bits = 0;
    size_t n_values = 0;
    bool seen_pad = false;
    size_t pad_count = 0;
    size_t i = 0;

    alignas(32) uint8_t chunk[3072];
    while (i < len) {
        if (bits == 0 && !seen_pad && i + 4 <= len &&
            (max_bytes == 0 || bytes.size() + 3 <= max_bytes)) {
            size_t chunk_len = 0;
            const size_t max_chunk_bytes =
                (max_bytes > 0) ? std::min<size_t>(sizeof(chunk), max_bytes - bytes.size())
                                : sizeof(chunk);
            while (i + 4 <= len && chunk_len + 3 <= max_chunk_bytes) {
                const int8_t v0 = kB64Lut[p[i]];
                const int8_t v1 = kB64Lut[p[i + 1]];
                const int8_t v2 = kB64Lut[p[i + 2]];
                const int8_t v3 = kB64Lut[p[i + 3]];
                if (__builtin_expect((v0 | v1 | v2 | v3) < 0, 0)) break;
                const uint32_t triple = (uint32_t(v0) << 18) | (uint32_t(v1) << 12) |
                                        (uint32_t(v2) << 6) | uint32_t(v3);
                chunk[chunk_len]     = uint8_t(triple >> 16);
                chunk[chunk_len + 1] = uint8_t((triple >> 8) & 0xFFu);
                chunk[chunk_len + 2] = uint8_t(triple & 0xFFu);
                chunk_len += 3;
                n_values += 4;
                i += 4;
            }
            if (chunk_len > 0) {
                bytes.insert(bytes.end(), chunk, chunk + chunk_len);
                if (i >= len) break;
                if (chunk_len + 3 > sizeof(chunk)) continue;
            }
        }

        const int8_t v = kB64Lut[p[i++]];
        if (v >= 0) {
            if (__builtin_expect(seen_pad, 0))
                throw HttpError(400, "invalid base64 padding in the " + kind + " data");
            ++n_values;
            acc = (acc << 6) | uint32_t(v);
            bits += 6;
            if (bits >= 8) {
                bits -= 8;
                if (max_bytes > 0 && bytes.size() >= max_bytes)
                    throw HttpError(400, kind + " payload too large (limit " +
                                             std::to_string(max_bytes) + " bytes)");
                bytes.push_back(uint8_t((acc >> bits) & 0xFFu));
            }
        } else if (v == -2) {
            continue;
        } else if (v == -3) {
            seen_pad = true;
            if (++pad_count > 2)
                throw HttpError(400, "invalid base64 padding in the " + kind + " data");
        } else {
            if (seen_pad)
                throw HttpError(400, "invalid base64 padding in the " + kind + " data");
            throw HttpError(400, "invalid base64 in the " + kind + " data");
        }
    }
    if (n_values == 0 || bytes.empty())
        throw HttpError(400, "empty " + kind + " data");
    return bytes;
}

std::vector<uint8_t> decode_data_url_bytes(std::string_view url, const std::string& kind, size_t max_bytes) {
    if (url.rfind("data:", 0) != 0)
        throw HttpError(400, "only data: " + kind + " URLs (base64) are supported by this server");
    const size_t comma = url.find(',');
    if (comma == std::string_view::npos)
        throw HttpError(400, "malformed " + kind + " data URL (missing comma)");
    std::string meta(url.substr(0, comma));
    std::transform(meta.begin(), meta.end(), meta.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    if (meta.find(";base64") == std::string::npos)
        throw HttpError(400, kind + " data URL must be base64-encoded");
    return decode_raw_base64_bytes(url.substr(comma + 1), kind, max_bytes);
}

std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len) {
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    auto compress = [&](const uint8_t* ptr, size_t n_blocks) {
        if (n_blocks == 0) return;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        if (has_sha_ni()) {
            sha256_compress_shani(h, ptr, n_blocks);
            return;
        }
#endif
        sha256_compress_scalar(h, ptr, n_blocks);
    };

    const size_t full_blocks = len / 64;
    if (full_blocks > 0) compress(data, full_blocks);

    uint8_t tail[128] = {};
    const size_t rem = len & 63u;
    if (rem > 0) std::memcpy(tail, data + full_blocks * 64, rem);
    tail[rem] = 0x80u;
    const size_t tail_blocks = (rem >= 56) ? 2 : 1;
    const uint64_t bit_len = uint64_t(len) * 8ull;
    const size_t len_off = tail_blocks * 64 - 8;
    for (int i = 0; i < 8; ++i) tail[len_off + size_t(i)] = uint8_t(bit_len >> (56 - 8 * i));
    compress(tail, tail_blocks);

    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[size_t(i) * 4 + 0] = uint8_t(h[i] >> 24);
        out[size_t(i) * 4 + 1] = uint8_t(h[i] >> 16);
        out[size_t(i) * 4 + 2] = uint8_t(h[i] >> 8);
        out[size_t(i) * 4 + 3] = uint8_t(h[i]);
    }
    return out;
}

std::shared_ptr<const MuseVideo> load_video_bytes_cached(const ServerBackend& S,
                                                         const uint8_t* data, size_t size,
                                                         const std::atomic<bool>* cancel) {
    if (cancel && cancel->load(std::memory_order_relaxed))
        throw HttpError(499, "video decode cancelled");
    const uint64_t budget = effective_video_decode_cache_bytes();
    auto& cache = global_video_decode_cache();
    if (budget == 0) {
        cache.disable_and_clear();
        return std::make_shared<const MuseVideo>(S.preprocess_video_bytes_cancellable(data, size, cancel));
    }

    const auto t0 = std::chrono::steady_clock::now();
    const std::array<uint8_t, 32> digest = sha256_bytes(data, size);
    const VideoDecodeCacheKey key{reinterpret_cast<uintptr_t>(&S), S.backend_uid, digest};

    uint64_t hit_bytes = 0;
    VideoDecodeCacheStats st{};
    if (auto hit = cache.lookup(key, budget, hit_bytes, st)) {
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        std::fprintf(stderr,
                     "[g2e] video decode cache hit (sha256=%s, %.1f MiB, grid_t=%u, %zu/%zu entries, %.1f/%.1f MiB used, %.1f ms)\n",
                     sha256_hex_prefix(digest).c_str(), double(hit_bytes) / double(1ull << 20),
                     hit->grid_t, st.entries, kVideoDecodeCacheMaxEntries,
                     double(st.bytes) / double(1ull << 20),
                     double(st.budget_bytes) / double(1ull << 20), ms);
        return hit;
    }

    // Never hold the cache mutex while executing S.preprocess_video_bytes_cancellable(...).
    auto vid = std::make_shared<const MuseVideo>(S.preprocess_video_bytes_cancellable(data, size, cancel));
    if (cancel && cancel->load(std::memory_order_relaxed))
        throw HttpError(499, "video decode cancelled");
    const uint64_t entry_bytes = muse_video_entry_bytes(*vid);
    const uint64_t cur_budget = effective_video_decode_cache_bytes();
    bool stored = false;
    bool skipped_oversize = false;
    auto out = cache.store(key, std::move(vid), entry_bytes, cur_budget, stored, skipped_oversize, st);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    if (stored) {
        std::fprintf(stderr,
                     "[g2e] video decode cache store (sha256=%s, %.1f MiB, grid_t=%u, %zu/%zu entries, %.1f/%.1f MiB used, %.0f ms)\n",
                     sha256_hex_prefix(digest).c_str(), double(entry_bytes) / double(1ull << 20),
                     out->grid_t, st.entries, kVideoDecodeCacheMaxEntries,
                     double(st.bytes) / double(1ull << 20),
                     double(st.budget_bytes) / double(1ull << 20), ms);
    } else if (skipped_oversize) {
        std::fprintf(stderr,
                     "[g2e] video decode cache skip (sha256=%s, %.1f MiB > budget %.1f MiB, %.0f ms)\n",
                     sha256_hex_prefix(digest).c_str(), double(entry_bytes) / double(1ull << 20),
                     double(st.budget_bytes) / double(1ull << 20), ms);
    }
    return out;
}

VideoDecodeCacheStats video_decode_cache_stats() { return global_video_decode_cache().stats(); }

void clear_video_decode_cache() { global_video_decode_cache().clear_all(); }

namespace {

SamplingParams decode_sampling(const ServerBackend& S, const ojson& req, uint32_t prompt_len) {
    SamplingParams p;
    auto num = [&](const char* k, double dflt) {
        if (req.contains(k) && !req[k].is_null()) return req[k].get<double>();
        if (S.gen_defaults.contains(k)) return S.gen_defaults[k].get<double>();
        return dflt;
    };
    p.temperature = float(num("temperature", 1.0));
    p.top_p = float(num("top_p", 1.0));
    p.top_k = int(num("top_k", 0));
    if (p.top_k < 0) p.top_k = 0;
    p.min_p = float(num("min_p", 0.0));
    if (req.contains("seed") && !req["seed"].is_null()) p.seed = req["seed"].get<int64_t>();
    if (req.contains("stop_token_ids") && req["stop_token_ids"].is_array())
        for (auto& t : req["stop_token_ids"]) p.stop_token_ids.push_back(t.get<int32_t>());
    p.ignore_eos = req.value("ignore_eos", false);
    const uint32_t room = S.opt.max_model_len > prompt_len ? S.opt.max_model_len - prompt_len : 0;
    int64_t mt = -1;
    for (const char* k : {"max_completion_tokens", "max_tokens"})
        if (req.contains(k) && !req[k].is_null()) { mt = req[k].get<int64_t>(); break; }
    if (prompt_len >= S.opt.max_model_len)
        throw HttpError(400, "This model's maximum context length is " + std::to_string(S.opt.max_model_len) +
                                 " tokens. However, your request has " + std::to_string(prompt_len) +
                                 " input tokens. Please reduce the length of the input messages.");
    if (mt == -1) {
        p.max_tokens = room;
    } else {
        if (mt < 1) throw HttpError(400, "max_tokens must be at least 1, got " + std::to_string(mt) + ".");
        if (uint64_t(mt) > room)
            throw HttpError(400, "This model's maximum context length is " + std::to_string(S.opt.max_model_len) +
                                     " tokens. However, you requested " + std::to_string(prompt_len + mt) + " tokens (" +
                                     std::to_string(prompt_len) + " in the messages, " + std::to_string(mt) +
                                     " in the completion). Please reduce the length of the messages or completion.");
        p.max_tokens = uint32_t(mt);
    }
    return p;
}

constexpr size_t kMaxImageDataBytes = 64ull << 20;
constexpr size_t kMaxVideoDataBytes = 100ull << 20;
constexpr size_t kMaxVideoFrames = 600;

// Honor the same G2E_MUSE_MAX_VIDEO_MIB override as decode_muse_video_bytes(); default stays 100 MiB.
size_t effective_max_video_data_bytes() {
    const char* env = std::getenv("G2E_MUSE_MAX_VIDEO_MIB");
    if (!env || !*env) return kMaxVideoDataBytes;
    const char* b = env;
    const char* e = env + std::strlen(env);
    while (b < e && (*b == ' ' || *b == '\t' || *b == '\r' || *b == '\n')) ++b;
    while (e > b && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) --e;
    if (b == e) return kMaxVideoDataBytes;
    uint64_t mib = 0;
    const auto parsed = std::from_chars(b, e, mib);
    if (parsed.ec != std::errc() || parsed.ptr != e || mib > (std::numeric_limits<size_t>::max() >> 20))
        throw std::runtime_error(std::string("invalid G2E_MUSE_MAX_VIDEO_MIB: ") + env);
    return size_t(mib) << 20;
}

VisionImage load_image_url(const ServerBackend& S, const std::string& url) {
    const std::vector<uint8_t> bytes = decode_data_url_bytes(url, "image", kMaxImageDataBytes);
    int w = 0, h = 0;
    std::vector<uint8_t> rgb;
    try {
        rgb = decode_image(bytes.data(), bytes.size(), w, h);
    } catch (const std::exception& e) {
        throw HttpError(400, e.what());
    }
    return S.preprocess_rgb(rgb.data(), w, h);
}

struct VideoSpec {
    std::string url;
    bool raw_b64 = false;
    std::vector<std::string> frame_urls;
};

bool extract_video_source(ojson& node, VideoSpec& spec) {
    if (node.is_string()) {
        std::string& s = node.get_ref<std::string&>();
        if (s.empty()) return false;
        spec.url = std::move(s);
        spec.raw_b64 = false;
        return true;
    }
    if (!node.is_object()) return false;
    if (node.contains("url") && !node["url"].is_null()) {
        if (!node["url"].is_string()) return false;
        std::string& s = node["url"].get_ref<std::string&>();
        if (s.empty()) return false;
        spec.url = std::move(s);
        spec.raw_b64 = false;
        return true;
    }
    for (const char* k : {"data", "base64"}) {
        if (!node.contains(k) || node[k].is_null()) continue;
        if (!node[k].is_string()) return false;
        std::string& s = node[k].get_ref<std::string&>();
        if (s.empty()) return false;
        spec.raw_b64 = s.rfind("data:", 0) != 0;
        spec.url = std::move(s);
        return true;
    }
    return false;
}

bool extract_video_frame_list(ojson& arr, VideoSpec& spec) {
    if (!arr.is_array()) return false;
    if (arr.empty()) throw HttpError(400, "video frame list must be non-empty");
    if (arr.size() > kMaxVideoFrames)
        throw HttpError(400, "video frame list exceeds 600 frames");
    spec.frame_urls.clear();
    spec.frame_urls.reserve(arr.size());
    for (size_t i = 0; i < arr.size(); ++i) {
        std::string s;
        auto& item = arr[i];
        if (item.is_string()) {
            s = std::move(item.get_ref<std::string&>());
        } else if (item.is_object()) {
            if (item.contains("url") && item["url"].is_string()) s = std::move(item["url"].get_ref<std::string&>());
            else if (item.contains("data") && item["data"].is_string()) s = std::move(item["data"].get_ref<std::string&>());
            else if (item.contains("image_url")) {
                auto& iu = item["image_url"];
                if (iu.is_string()) s = std::move(iu.get_ref<std::string&>());
                else if (iu.is_object() && iu.contains("url") && iu["url"].is_string())
                    s = std::move(iu["url"].get_ref<std::string&>());
                else if (iu.is_object() && iu.contains("data") && iu["data"].is_string())
                    s = std::move(iu["data"].get_ref<std::string&>());
            } else if (item.contains("image")) {
                auto& im = item["image"];
                if (im.is_string()) s = std::move(im.get_ref<std::string&>());
                else if (im.is_object() && im.contains("url") && im["url"].is_string())
                    s = std::move(im["url"].get_ref<std::string&>());
            }
        }
        if (s.empty())
            throw HttpError(400, "video frame[" + std::to_string(i) + "] missing image data URL");
        spec.frame_urls.push_back(std::move(s));
    }
    return true;
}

bool parse_video_field(ojson& node, VideoSpec& spec) {
    if (node.is_null()) return false;
    if (node.is_array()) return extract_video_frame_list(node, spec);
    return extract_video_source(node, spec);
}

std::vector<std::shared_ptr<const MuseVideo>> load_videos(const ServerBackend& S,
                                                          const std::vector<VideoSpec>& specs,
                                                          const std::atomic<bool>* cancel = nullptr) {
    std::vector<std::shared_ptr<const MuseVideo>> out;
    out.reserve(specs.size());
    for (const auto& spec : specs) {
        if (cancel && cancel->load(std::memory_order_relaxed))
            throw HttpError(499, "video decode cancelled");
        try {
            if (!spec.frame_urls.empty()) {
                if (spec.frame_urls.size() > kMaxVideoFrames)
                    throw HttpError(400, "video frame list exceeds 600 frames");
                std::vector<std::vector<uint8_t>> frames;
                frames.reserve(spec.frame_urls.size());
                int width = 0, height = 0;
                for (size_t i = 0; i < spec.frame_urls.size(); ++i) {
                    if (cancel && cancel->load(std::memory_order_relaxed))
                        throw HttpError(499, "video decode cancelled");
                    const auto bytes = decode_data_url_bytes(spec.frame_urls[i], "image", kMaxImageDataBytes);
                    int w = 0, h = 0;
                    std::vector<uint8_t> rgb;
                    try {
                        rgb = decode_image(bytes.data(), bytes.size(), w, h);
                    } catch (const std::exception& e) {
                        throw HttpError(400, e.what());
                    }
                    if (i == 0) {
                        width = w;
                        height = h;
                    } else if (w != width || h != height) {
                        throw HttpError(400, "video frames must share dimensions (" + std::to_string(width) +
                                                 "x" + std::to_string(height) + " vs " + std::to_string(w) +
                                                 "x" + std::to_string(h) + ")");
                    }
                    frames.push_back(std::move(rgb));
                }
                out.push_back(std::make_shared<const MuseVideo>(
                    S.preprocess_video_frames_cancellable(frames, width, height, cancel)));
            } else {
                if (spec.url.empty()) throw HttpError(400, "video content without a url");
                const size_t max_video_bytes = effective_max_video_data_bytes();
                if (max_video_bytes == 0)
                    throw HttpError(400, "video payload too large (limit 0 bytes)");
                const std::vector<uint8_t> bytes =
                    spec.raw_b64 ? decode_raw_base64_bytes(spec.url, "video", max_video_bytes)
                                 : decode_data_url_bytes(spec.url, "video", max_video_bytes);
                out.push_back(load_video_bytes_cached(S, bytes.data(), bytes.size(), cancel));
            }
        } catch (const HttpError&) {
            throw;
        } catch (const std::exception& e) {
            if (cancel && cancel->load(std::memory_order_relaxed))
                throw HttpError(499, "video decode cancelled");
            throw HttpError(400, e.what());
        }
    }
    return out;
}

std::vector<std::string> stop_strings(const ojson& req) {
    std::vector<std::string> s;
    if (req.contains("stop")) {
        if (req["stop"].is_string()) s.push_back(req["stop"]);
        else if (req["stop"].is_array()) for (auto& x : req["stop"]) s.push_back(x);
    }
    s.erase(std::remove(s.begin(), s.end(), std::string()), s.end());
    return s;
}

ojson chat_vars(const ServerBackend& S, ojson& req, std::vector<std::string>* images = nullptr,
                std::vector<VideoSpec>* videos = nullptr, bool* exclude_reasoning = nullptr) {
    if (exclude_reasoning) *exclude_reasoning = false;
    if (!req.contains("messages") || !req["messages"].is_array() || req["messages"].empty())
        throw HttpError(400, "messages must be a non-empty list");
    ojson msgs = ojson::array();
    for (auto& src_m : req["messages"]) {
        ojson m = ojson::object();
        if (src_m.is_object()) {
            for (auto& [k, val] : src_m.items()) {
                if (k == "content" && val.is_array()) {
                    ojson new_content = ojson::array();
                    for (auto& src_part : val) {
                        const std::string type = src_part.value("type", "text");
                        const bool muse = S.is_muse15();
                        if (muse && (type == "video_url" || type == "video" || type == "input_video")) {
                            if (!S.has_video())
                                throw HttpError(400, "this server was started without video input (--vision-pack)");
                            VideoSpec spec;
                            bool ok = false;
                            if (type == "video_url") {
                                if (src_part.contains("video_url") && !src_part["video_url"].is_null())
                                    ok = extract_video_source(src_part["video_url"], spec);
                            } else if (type == "video") {
                                if (src_part.contains("video") && !src_part["video"].is_null())
                                    ok = parse_video_field(src_part["video"], spec);
                                else if (src_part.contains("video_url") && !src_part["video_url"].is_null())
                                    ok = parse_video_field(src_part["video_url"], spec);
                            } else {
                                if (src_part.contains("input_video") && !src_part["input_video"].is_null())
                                    ok = parse_video_field(src_part["input_video"], spec);
                                else if (src_part.contains("video_url") && !src_part["video_url"].is_null())
                                    ok = parse_video_field(src_part["video_url"], spec);
                                else if (src_part.contains("video") && !src_part["video"].is_null())
                                    ok = parse_video_field(src_part["video"], spec);
                                else if (src_part.contains("url") && !src_part["url"].is_null()) {
                                    if (!src_part["url"].is_string())
                                        throw HttpError(400, "video content url must be a string");
                                    std::string& s = src_part["url"].get_ref<std::string&>();
                                    ok = !s.empty();
                                    if (ok) {
                                        spec.url = std::move(s);
                                        spec.raw_b64 = false;
                                    }
                                } else if (src_part.contains("data") && !src_part["data"].is_null()) {
                                    if (!src_part["data"].is_string())
                                        throw HttpError(400, "video content data must be a string");
                                    std::string& s = src_part["data"].get_ref<std::string&>();
                                    ok = !s.empty();
                                    if (ok) {
                                        spec.raw_b64 = s.rfind("data:", 0) != 0;
                                        spec.url = std::move(s);
                                    }
                                }
                            }
                            if (!ok) throw HttpError(400, "video content without a url");
                            if (videos) videos->push_back(std::move(spec));
                            // Keep only the part type in the Jinja-only message copy so the template
                            // emits the canonical media placeholder without copying large base64 payloads.
                            ojson stripped = ojson::object();
                            stripped["type"] = type;
                            new_content.push_back(std::move(stripped));
                        } else {
                            ojson part = src_part;
                            const bool mm_ext = muse || S.is_hy4();
                            if (type == "image_url" || type == "image" || (mm_ext && type == "input_image")) {
                                if (!S.has_vision()) throw HttpError(400, "this server was started without image input (--vision-pack)");
                                std::string url;
                                if (part.contains("image_url") && !part["image_url"].is_null()) {
                                    const auto& iu = part["image_url"];
                                    url = iu.is_string() ? iu.get<std::string>() : (iu.is_object() ? iu.value("url", "") : "");
                                } else if (part.contains("image") && part["image"].is_string()) {
                                    url = part["image"].get<std::string>();
                                } else if (mm_ext && part.contains("image") && part["image"].is_object()) {
                                    url = part["image"].value("url", "");
                                }
                                if (url.empty()) throw HttpError(400, "image content without a url");
                                if (images) images->push_back(std::move(url));
                            } else if (type == "text" || (mm_ext && type == "input_text")) {
                                if (part.contains("image_url") && part["image_url"].is_null()) part.erase("image_url");
                                if (part.contains("image") && part["image"].is_null()) part.erase("image");
                                if (part.contains("video_url") && part["video_url"].is_null()) part.erase("video_url");
                                if (part.contains("video") && part["video"].is_null()) part.erase("video");
                            } else {
                                throw HttpError(400, "content type '" + type + "' is not supported by this server");
                            }
                            new_content.push_back(std::move(part));
                        }
                    }
                    m["content"] = std::move(new_content);
                } else {
                    m[k] = val;
                }
            }
        } else {
            m = src_m;
        }
        if (m.contains("tool_calls") && m["tool_calls"].is_array())
            for (auto& tc : m["tool_calls"])
                if (tc.contains("function") && tc["function"].contains("arguments") && tc["function"]["arguments"].is_string()) {
                    auto parsed = ojson::parse(tc["function"]["arguments"].get<std::string>(), nullptr, false);
                    if (!parsed.is_discarded()) tc["function"]["arguments"] = parsed;
                }
        if ((!m.contains("reasoning_content") || m["reasoning_content"].is_null()) &&
            m.contains("reasoning") && m["reasoning"].is_string()) {
            m["reasoning_content"] = m["reasoning"];
        }
        msgs.push_back(std::move(m));
    }
    ojson v;
    v["messages"] = msgs;
    if (req.contains("tools") && req["tools"].is_array() && !req["tools"].empty()) v["tools"] = req["tools"];
    const bool cont = req.value("continue_final_message", false);
    v["add_generation_prompt"] = req.value("add_generation_prompt", !cont);
    if (S.is_inkling() && req.contains("reasoning_effort") && !req["reasoning_effort"].is_null()) {
        auto e = req["reasoning_effort"];
        if (e.is_string()) {
            std::string x = e.get<std::string>();
            std::transform(x.begin(), x.end(), x.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            if (x == "off") x = "none";
            e = x;
        }
        v["reasoning_effort"] = e;
    } else if (S.is_qwen4() && req.contains("reasoning_effort") && !req["reasoning_effort"].is_null()) {
        if (req["reasoning_effort"].is_string()) {
            std::string x = req["reasoning_effort"].get<std::string>();
            std::transform(x.begin(), x.end(), x.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            if (x == "off" || x == "none") {
                v["enable_thinking"] = false;
            } else if (x == "minimal" || x == "low") {
                v["enable_thinking"] = true;
                v["reasoning_effort"] = "low";
            } else if (x == "medium") {
                v["enable_thinking"] = true;
                v["reasoning_effort"] = "medium";
            } else if (x == "high" || x == "xhigh" || x == "max") {
                v["enable_thinking"] = true;
                v["reasoning_effort"] = "xhigh";
            }
        }
    } else if (S.is_mistral5() && req.contains("reasoning_effort") && !req["reasoning_effort"].is_null()) {
        if (req["reasoning_effort"].is_string()) {
            std::string x = req["reasoning_effort"].get<std::string>();
            std::transform(x.begin(), x.end(), x.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            if (x == "off" || x == "none" || x == "minimal" || x == "low") v["reasoning_effort"] = "low";
            else if (x == "max" || x == "xhigh") v["reasoning_effort"] = "max";
            else v["reasoning_effort"] = "high";
        }
    } else if (S.is_hy4()) {
        std::string hy_effort = "high";
        if (req.contains("reasoning_effort") && !req["reasoning_effort"].is_null() && req["reasoning_effort"].is_string()) {
            std::string x = req["reasoning_effort"].get<std::string>();
            std::transform(x.begin(), x.end(), x.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            if (x == "off" || x == "none" || x == "no_think" || x == "minimal") hy_effort = "no_think";
            else hy_effort = "high";
        }
        if (req.contains("reasoning") && req["reasoning"].is_object()) {
            const auto& ro = req["reasoning"];
            if (ro.contains("enabled") && ro["enabled"].is_boolean() && !ro["enabled"].get<bool>())
                hy_effort = "no_think";
            if (ro.contains("effort") && ro["effort"].is_string()) {
                std::string x = ro["effort"].get<std::string>();
                std::transform(x.begin(), x.end(), x.begin(), [](unsigned char c) { return char(std::tolower(c)); });
                if (x == "off" || x == "none" || x == "no_think" || x == "minimal") hy_effort = "no_think";
                else hy_effort = "high";
            }
            if (ro.contains("exclude") && ro["exclude"].is_boolean() && exclude_reasoning)
                *exclude_reasoning = ro["exclude"].get<bool>();
        }
        v["reasoning_effort"] = hy_effort;
        v["enable_thinking"] = (hy_effort != "no_think");
    } else if (S.is_muse15()) {
        v["bos_token"] = "<|begin_of_text|>";
        v["eos_token"] = "<|end_of_text|>";
        auto normalize_muse_effort = [](const std::string& raw) -> std::string {
            std::string x = raw;
            std::transform(x.begin(), x.end(), x.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            if (x == "none" || x == "off" || x == "minimal") return "low";
            if (x == "max") return "xhigh";
            if (x == "low" || x == "medium" || x == "high" || x == "xhigh") return x;
            throw HttpError(400, "Unsupported reasoning_effort: " + x +
                                     ". Expected one of: low, medium, high, xhigh.");
        };
        bool have_effort = false;
        std::string muse_effort;
        if (req.contains("reasoning_effort") && !req["reasoning_effort"].is_null()) {
            if (!req["reasoning_effort"].is_string())
                throw HttpError(400, "reasoning_effort must be a string");
            muse_effort = normalize_muse_effort(req["reasoning_effort"].get<std::string>());
            have_effort = true;
        }
        if (req.contains("reasoning") && req["reasoning"].is_object()) {
            const auto& ro = req["reasoning"];
            if (ro.contains("enabled") && !ro["enabled"].is_null()) {
                if (!ro["enabled"].is_boolean())
                    throw HttpError(400, "reasoning.enabled must be a boolean");
                if (!ro["enabled"].get<bool>()) {
                    muse_effort = "low";
                    have_effort = true;
                }
            }
            if (ro.contains("effort") && !ro["effort"].is_null()) {
                if (!ro["effort"].is_string())
                    throw HttpError(400, "reasoning.effort must be a string");
                muse_effort = normalize_muse_effort(ro["effort"].get<std::string>());
                have_effort = true;
            }
            if (ro.contains("exclude") && !ro["exclude"].is_null()) {
                if (!ro["exclude"].is_boolean())
                    throw HttpError(400, "reasoning.exclude must be a boolean");
                if (exclude_reasoning) *exclude_reasoning = ro["exclude"].get<bool>();
            }
        }
        if (have_effort) v["reasoning_effort"] = muse_effort;
        if (req.contains("response_format") && req["response_format"].is_object())
            v["response_format"] = req["response_format"];
    }
    if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object())
        for (auto& [k, val] : req["chat_template_kwargs"].items()) v[k] = val;
    if (S.is_hy4()) {
        if (v.contains("enable_thinking") && v["enable_thinking"].is_boolean() &&
            !(req.contains("chat_template_kwargs") && req["chat_template_kwargs"].contains("reasoning_effort"))) {
            v["reasoning_effort"] = v["enable_thinking"].get<bool>() ? "high" : "no_think";
        } else if (v.contains("reasoning_effort") && v["reasoning_effort"].is_string()) {
            v["enable_thinking"] = (v["reasoning_effort"].get<std::string>() != "no_think");
        }
    }
    return v;
}

struct TextResult {
    GenerationResult gen;
    std::string text;
    ojson stop_reason = nullptr;
    std::string finish;
};

TextResult run_request(ServerBackend& S, const std::vector<int32_t>& prompt, const SamplingParams& sp,
                       const std::vector<std::string>& stops, bool skip_special, bool include_stop,
                       const std::function<bool(const std::string&, uint32_t)>& on_text,
                       const std::vector<VisionImage>& images = {},
                       const std::vector<JobImageSpan>& image_spans = {},
                       const std::function<bool()>& on_keepalive = {},
                       const std::vector<std::shared_ptr<const MuseVideo>>& videos = {},
                       const std::vector<JobMediaSpan>& media_spans = {},
                       const std::function<bool()>& on_alive = {}) {
    TextResult out;
    Detokenizer detok(*S.tok, skip_special);
    size_t sent = 0, hold = 0;
    for (const auto& s : stops) hold = std::max(hold, s.size() - 1);
    bool stop_hit = false, client_gone = false;
    auto check_stop = [&]() {
        for (const auto& s : stops) {
            const size_t from = sent > s.size() ? sent - s.size() : 0;
            const size_t at = out.text.find(s, from);
            if (at != std::string::npos) {
                out.text.resize(include_stop ? at + s.size() : at);
                out.stop_reason = s;
                return true;
            }
        }
        return false;
    };
    uint32_t generated = 0;
    auto emit = [&](size_t upto) {
        if (upto > sent) {
            if (!on_text(out.text.substr(sent, upto - sent), generated)) client_gone = true;
            sent = upto;
        }
    };
    auto job = std::make_shared<Job>();
    job->prompt = prompt;
    job->sp = sp;
    job->images = images;
    job->image_spans = image_spans;
    job->videos = videos;
    job->media_spans = media_spans;
    S.submit(job);
    bool cancelled = false;
    auto mark_client_gone = [&]() {
        client_gone = true;
        if (!cancelled) {
            std::lock_guard lk(job->mu);
            job->cancel = true;
            cancelled = true;
        }
    };
    auto last_keepalive = std::chrono::steady_clock::now();
    while (true) {
        std::vector<int32_t> toks;
        bool fin;
        bool woke = true;
        {
            std::unique_lock lk(job->mu);
            if (on_keepalive || on_alive) {
                woke = job->cv.wait_for(lk, std::chrono::milliseconds(250),
                                        [&] { return !job->tokens.empty() || job->done; });
            } else {
                job->cv.wait(lk, [&] { return !job->tokens.empty() || job->done; });
            }
            toks.swap(job->tokens);
            fin = job->done;
        }
        const auto wake_time = std::chrono::steady_clock::now();
        if (woke) last_keepalive = wake_time;
        if (!woke && !fin && !stop_hit && !client_gone) {
            if (on_alive && !on_alive()) {
                mark_client_gone();
            } else if (on_keepalive) {
                const auto interval = generated == 0 ? std::chrono::milliseconds(500)
                                                     : std::chrono::milliseconds(5000);
                if (wake_time - last_keepalive >= interval) {
                    last_keepalive = wake_time;
                    if (!on_keepalive()) mark_client_gone();
                }
            }
        }
        if (!stop_hit && !client_gone) {
            generated += uint32_t(toks.size());
            for (auto t : toks) out.text += detok.push(t);
            if (!stops.empty() && check_stop()) {
                stop_hit = true;
                emit(out.text.size());
            } else {
                emit(out.text.size() > hold ? out.text.size() - hold : 0);
            }
        }
        if ((stop_hit || client_gone) && !cancelled) {
            std::lock_guard lk(job->mu);
            job->cancel = true;
            cancelled = true;
        }
        if (fin) break;
    }
    if (!job->error.empty()) throw std::runtime_error(job->error);
    out.gen = std::move(job->gen);
    if (!stop_hit) {
        out.text += detok.flush();
        if (!stops.empty() && check_stop()) stop_hit = true;
        emit(out.text.size());
    }
    out.finish = stop_hit ? "stop" : out.gen.finish;
    if (!stop_hit && out.gen.stop_token >= 0) out.stop_reason = out.gen.stop_token;
    const double tps = out.gen.decode_ms > 0 ? out.gen.tokens.size() / out.gen.decode_ms * 1e3 : 0;
    std::lock_guard slk(S.stats_mu);
    ++S.totals.requests;
    S.totals.prompt_tokens += out.gen.prompt_tokens;
    S.totals.cached_tokens += out.gen.reused_tokens;
    S.totals.cached_requests += out.gen.reused_tokens > 0;
    std::fprintf(stderr, "[g2e] prompt %u (cached %u, %.0f%%; all requests %.1f%%) %.0f ms | generated %zu in %.0f ms (%.1f tok/s) | rounds %u, %.2f tokens/round | %s\n",
                 out.gen.prompt_tokens, out.gen.reused_tokens,
                 out.gen.prompt_tokens ? 100.0 * out.gen.reused_tokens / out.gen.prompt_tokens : 0.0,
                 S.totals.prompt_tokens ? 100.0 * double(S.totals.cached_tokens) / double(S.totals.prompt_tokens) : 0.0,
                 out.gen.prompt_ms, out.gen.tokens.size(), out.gen.decode_ms,
                 tps, out.gen.rounds, out.gen.rounds ? double(out.gen.drafts_accepted + out.gen.rounds) / out.gen.rounds : 0.0,
                 out.finish.c_str());
    return out;
}

ojson usage_json(const TextResult& r) {
    const uint32_t c = uint32_t(r.gen.tokens.size());
    return {{"prompt_tokens", r.gen.prompt_tokens}, {"total_tokens", r.gen.prompt_tokens + c}, {"completion_tokens", c},
            {"prompt_tokens_details", {{"cached_tokens", r.gen.reused_tokens}}}};
}

ojson timings_json(const TextResult& r) {
    const uint32_t p_fresh = r.gen.prompt_tokens > r.gen.reused_tokens ? r.gen.prompt_tokens - r.gen.reused_tokens : 0u;
    const uint32_t c = uint32_t(r.gen.tokens.size());
    return {{"prompt_n", p_fresh}, {"cache_n", r.gen.reused_tokens}, {"prompt_ms", r.gen.prompt_ms},
            {"prompt_per_second", r.gen.prompt_ms > 0.0 ? double(p_fresh) / (r.gen.prompt_ms * 1e-3) : 0.0},
            {"predicted_n", c}, {"predicted_ms", r.gen.decode_ms},
            {"predicted_per_second", r.gen.decode_ms > 0.0 ? double(c) / (r.gen.decode_ms * 1e-3) : 0.0}};
}

std::string sse(const ojson& j) {
    return "data: " + j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + "\n\n";
}

struct OutputParser {
    std::unique_ptr<Qwen3Parser> qwen;
    std::unique_ptr<InklingParser> ink;
    std::unique_ptr<MistralParser> mistral;
    std::unique_ptr<MuseParser> muse;
    std::unique_ptr<Hy4Parser> hy4;
    OutputParser(bool inkling, bool is_mistral, bool is_muse, bool is_hy4, bool reasoning, bool thinking, const ojson& tools) {
        if (inkling) ink = std::make_unique<InklingParser>();
        else if (is_mistral) mistral = std::make_unique<MistralParser>(reasoning);
        else if (is_muse) muse = std::make_unique<MuseParser>(reasoning, tools);
        else if (is_hy4) hy4 = std::make_unique<Hy4Parser>(reasoning, thinking, tools);
        else qwen = std::make_unique<Qwen3Parser>(reasoning, thinking, tools);
    }
    ParserDelta feed(const std::string& text, bool final) {
        if (ink) return ink->feed(text, final);
        if (mistral) return mistral->feed(text, final);
        if (muse) return muse->feed(text, final);
        if (hy4) return hy4->feed(text, final);
        return qwen->feed(text, final);
    }
    int tool_calls_seen() const {
        if (ink) return ink->tool_calls_seen();
        if (mistral) return mistral->tool_calls_seen();
        if (muse) return muse->tool_calls_seen();
        if (hy4) return hy4->tool_calls_seen();
        return qwen->tool_calls_seen();
    }
};

}  // namespace

int parse_server_options(int argc, char** argv, Options& opt) {
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
                return argv[++i];
            };
            if (a == "--model-dir") opt.model_dir = next();
            else if (a == "--target-pack") opt.target_pack = next();
            else if (a == "--draft-pack") opt.draft_pack = next();
            else if (a == "--served-model-name") opt.served_name = next();
            else if (a == "--host") opt.host = next();
            else if (a == "--port") opt.port = std::stoi(next());
            else if (a == "--max-model-len") opt.max_model_len = uint32_t(std::stoul(next()));
            else if (a == "--slots") opt.slots = std::max<uint32_t>(1, uint32_t(std::stoul(next())));
            else if (a == "--kv-cache-gib") opt.kv_gib = std::stod(next());
            else if (a == "--api-key") opt.api_key = next();
            else if (a == "--reasoning-parser") opt.reasoning_parser = next();
            else if (a == "--vision-pack") opt.vision_pack = next();
            else if (a == "--max-image-pixels") opt.max_image_pixels = std::stoull(next());
            else if (a == "--spec-mode") opt.spec_mode = next();
            else if (a == "--mtp-k") opt.mtp_k = uint32_t(std::stoul(next()));
            else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "option error: %s\n", e.what());
        return 2;
    }
    if (opt.model_dir.empty() || opt.target_pack.empty()) {
        std::fprintf(stderr, "usage: %s --model-dir DIR --target-pack T.g2w [--draft-pack D.g2w] ...\n", argv[0]);
        return 2;
    }
    opt.max_model_len = (opt.max_model_len + 127) / 128 * 128;
    if (opt.served_name.empty()) opt.served_name = opt.model_dir;
    return 0;
}

namespace {

volatile std::sig_atomic_t g_signal_pipe_write = -1;
volatile std::sig_atomic_t g_signal_received = 0;

void g2e_shutdown_signal_handler(int sig) {
    g_signal_received = sig;
    const int fd = static_cast<int>(g_signal_pipe_write);
    if (fd >= 0) {
        const int saved_errno = errno;
        const char b = 1;
        const ssize_t ignored = ::write(fd, &b, 1);
        (void)ignored;
        errno = saved_errno;
    }
}

bool make_signal_pipe(int fds[2]) {
    fds[0] = -1;
    fds[1] = -1;
    if (::pipe(fds) != 0) return false;
    for (int i = 0; i < 2; ++i) {
        const int flags = ::fcntl(fds[i], F_GETFL, 0);
        if (flags < 0 || ::fcntl(fds[i], F_SETFL, flags | O_NONBLOCK) < 0) {
            ::close(fds[0]);
            ::close(fds[1]);
            fds[0] = -1;
            fds[1] = -1;
            return false;
        }
        const int fdflags = ::fcntl(fds[i], F_GETFD, 0);
        if (fdflags >= 0) (void)::fcntl(fds[i], F_SETFD, fdflags | FD_CLOEXEC);
    }
    return true;
}

}  // namespace

int run_http_server(std::unique_ptr<ServerBackend> backend) {
    setvbuf(stderr, nullptr, _IOLBF, 0);
    if (!std::getenv("G2E_NO_DIRECT_MME")) DirectRuntime::ensure_scal_config();
    ServerBackend& S = *backend;
    try {
        S.load();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[g2e] startup failed: %s\n", e.what());
        return 1;
    }
    const Options& opt = S.opt;
    httplib::Server http;
    http.set_read_timeout(600, 0);
    http.set_write_timeout(600, 0);
    {
        // Base64 expands raw video bytes by 4/3x (~133.4 MiB for 100 MiB video); cpp-httplib defaults
        // to 100 MB, so raise payload cap dynamically to at least 256 MiB (or larger if overridden).
        const size_t max_video_b = effective_max_video_data_bytes();
        constexpr size_t kMinHttpCap = 256ull << 20;
        constexpr size_t kHeadroom = 64ull << 20;
        const size_t b64_cap =
            (max_video_b <= (std::numeric_limits<size_t>::max() - kHeadroom) / 4ull * 3ull)
                ? ((max_video_b / 3ull) * 4ull + kHeadroom)
                : std::numeric_limits<size_t>::max();
        http.set_payload_max_length(std::max<size_t>(kMinHttpCap, b64_cap));
    }
    http.set_pre_routing_handler([&](const httplib::Request& req, httplib::Response& res) {
        if (!opt.api_key.empty() && req.path.rfind("/v1/", 0) == 0 && req.get_header_value("Authorization") != "Bearer " + opt.api_key) {
            res.status = 401;
            res.set_content(R"({"error":"Unauthorized"})", "application/json");
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });
    http.Get("/health", [](const httplib::Request&, httplib::Response& res) { res.status = 200; });
    http.Get("/version", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(R"({"version":"g2e-0.1"})", "application/json");
    });
    http.Get("/stats", [&](const httplib::Request&, httplib::Response& res) {
        ojson j;
        {
            std::lock_guard lock(S.stats_mu);
            const auto& t = S.totals;
            j["requests"] = t.requests;
            j["prompt_tokens"] = t.prompt_tokens;
            j["cached_tokens"] = t.cached_tokens;
            j["token_hit_rate"] = t.prompt_tokens ? double(t.cached_tokens) / double(t.prompt_tokens) : 0.0;
            j["request_hit_rate"] = t.requests ? double(t.cached_requests) / double(t.requests) : 0.0;
            j["live"] = {{"decode_tokens", S.live_decode_tokens.load(std::memory_order_relaxed)},
                         {"decode_rounds", S.live_decode_rounds.load(std::memory_order_relaxed)},
                         {"prefill_tokens", S.live_prefill_tokens.load(std::memory_order_relaxed)},
                         {"decoding_slots", S.slots_decoding.load(std::memory_order_relaxed)},
                         {"prefilling_slots", S.slots_prefilling.load(std::memory_order_relaxed)}};
            S.fill_stats(j);
        }
        res.set_content(j.dump(), "application/json");
    });
    auto handle_prefix_budget = [&](const httplib::Request& hreq, httplib::Response& res) {
        try {
            auto req = ojson::parse(hreq.body, nullptr, false);
            if (req.is_discarded() || !req.contains("host_gib") || !req["host_gib"].is_number()) {
                res.status = 400;
                res.set_content(R"({"ok":false,"error":"expected numeric host_gib"})", "application/json");
                return;
            }
            const double gb = std::clamp(req["host_gib"].get<double>(), 0.0, 512.0);
            S.set_host_prefix_budget(uint64_t(gb * double(1ull << 30)));
            res.set_content(S.prefix_budget_response(gb).dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(ojson({{"ok", false}, {"error", e.what()}}).dump(), "application/json");
        }
    };
    http.Post("/v1/prefix_cache", handle_prefix_budget);
    http.Post("/admin/prefix_cache", handle_prefix_budget);
    http.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
        ojson perm = {{"id", random_id("modelperm-")}, {"object", "model_permission"}, {"created", S.started},
                      {"allow_create_engine", false}, {"allow_sampling", true}, {"allow_logprobs", true},
                      {"allow_search_indices", false}, {"allow_view", true}, {"allow_fine_tuning", false},
                      {"organization", "*"}, {"group", nullptr}, {"is_blocking", false}};
        ojson m = {{"id", opt.served_name}, {"object", "model"}, {"created", S.started}, {"owned_by", "g2e"},
                   {"root", opt.model_dir}, {"parent", nullptr}, {"max_model_len", opt.max_model_len},
                   {"context_length", opt.max_model_len},
                   {"capabilities", {{"vision", S.has_vision()}, {"video", S.has_video()}}},
                   {"permission", ojson::array({perm})}};
        res.set_content(ojson({{"object", "list"}, {"data", ojson::array({m})}}).dump(), "application/json");
    });

    auto handle = [&](const httplib::Request& hreq, httplib::Response& res, bool chat) {
        try {
            auto req = ojson::parse(hreq.body, nullptr, false);
            if (req.is_discarded() || !req.is_object()) throw HttpError(400, "the request body is not a JSON object");
            if (req.contains("n") && !req["n"].is_null() && req["n"].get<int>() != 1) throw HttpError(400, "only n=1 is supported");
            const bool inkling = S.is_inkling();
            const bool is_mistral = S.is_mistral5();
            const bool is_muse = S.is_muse15() || S.opt.reasoning_parser == "muse";
            const bool is_hy4 = S.is_hy4() || S.opt.reasoning_parser == "hy4";
            const bool reasoning = chat && (S.opt.reasoning_parser == "qwen3" || S.opt.reasoning_parser == "mistral" ||
                                            S.opt.reasoning_parser == "muse" || S.opt.reasoning_parser == "hy4" ||
                                            inkling || is_mistral || S.is_muse15() || S.is_hy4());
            const bool stream = req.value("stream", false);
            const auto stops = stop_strings(req);
            const bool skip_special = (chat && (inkling || is_mistral)) ? false : req.value("skip_special_tokens", true);
            const bool include_stop = req.value("include_stop_str_in_output", false);
            const bool include_usage = stream && req.contains("stream_options") && req["stream_options"].is_object() &&
                                       req["stream_options"].value("include_usage", false);
            const bool continuous_usage = include_usage && req["stream_options"].value("continuous_usage_stats", false);
            const std::string id = random_id(chat ? "chatcmpl-" : "cmpl-");
            const int64_t created = std::time(nullptr);
            const std::string object = chat ? "chat.completion" : "text_completion";
            const std::string model_name = req.value("model", S.opt.served_name);

            std::vector<int32_t> prompt;
            std::vector<VisionImage> images;
            std::vector<JobImageSpan> image_spans;
            std::vector<std::shared_ptr<const MuseVideo>> videos;
            std::vector<JobMediaSpan> media_spans;
            ojson tools = nullptr;
            bool thinking = true;
            bool exclude_reasoning = false;
            SamplingParams sp;

            struct AsyncMediaPayload {
                ojson vars;
                ojson sampling_req;
                std::vector<std::string> urls;
                std::vector<VideoSpec> video_specs;
            };
            std::shared_ptr<AsyncMediaPayload> async_media;

            if (chat) {
                std::vector<std::string> urls;
                std::vector<VideoSpec> video_specs;
                ojson vars = chat_vars(S, req, &urls, &video_specs, &exclude_reasoning);
                if (vars.contains("enable_thinking") && vars["enable_thinking"].is_boolean()) thinking = vars["enable_thinking"];
                const std::string tool_choice = req.contains("tool_choice") && req["tool_choice"].is_string() ? req["tool_choice"].get<std::string>() : "auto";
                if (vars.contains("tools") && tool_choice != "none") tools = vars["tools"];
                if (stream && (!urls.empty() || !video_specs.empty())) {
                    // SSE Async Media Loading: open the text/event-stream immediately and decode/preprocess
                    // images & videos in a cancellable worker while streaming ~500 ms keepalives!
                    ojson sreq = ojson::object();
                    for (const char* k : {"temperature", "top_p", "top_k", "min_p", "seed",
                                          "stop_token_ids", "ignore_eos", "max_completion_tokens", "max_tokens"}) {
                        if (req.contains(k)) sreq[k] = std::move(req[k]);
                    }
                    async_media = std::make_shared<AsyncMediaPayload>(
                        AsyncMediaPayload{std::move(vars), std::move(sreq), std::move(urls), std::move(video_specs)});
                } else {
                    images.reserve(urls.size());
                    for (const auto& u : urls) images.push_back(load_image_url(S, u));
                    videos = load_videos(S, video_specs);
                    prompt = S.render_chat_tokens_mm(vars, images, videos, image_spans, media_spans);
                    if (prompt.empty()) throw HttpError(400, "the prompt is empty");
                    sp = decode_sampling(S, req, uint32_t(prompt.size()));
                }
            } else {
                if (!req.contains("prompt")) throw HttpError(400, "prompt is required");
                const auto& p = req["prompt"];
                const bool string_prompt =
                    p.is_string() || (p.is_array() && p.size() == 1 && p[0].is_string());
                if (p.is_string()) prompt = S.tok->encode(p.get<std::string>());
                else if (p.is_array() && !p.empty() && p[0].is_number_integer()) for (auto& t : p) prompt.push_back(t.get<int32_t>());
                else if (p.is_array() && p.size() == 1 && p[0].is_string()) prompt = S.tok->encode(p[0].get<std::string>());
                else throw HttpError(400, "prompt must be a string, a list with one string, or a list of token ids");
                if (S.is_muse15() && string_prompt && req.value("add_special_tokens", true) &&
                    (prompt.empty() || prompt[0] != 200000))
                    prompt.insert(prompt.begin(), 200000);
                if (prompt.empty()) throw HttpError(400, "the prompt is empty");
                sp = decode_sampling(S, req, uint32_t(prompt.size()));
            }

            if (!stream) {
                auto r = run_request(S, prompt, sp, stops, skip_special, include_stop,
                                     [](const std::string&, uint32_t) { return true; }, images, image_spans, {},
                                     videos, media_spans);
                ojson choice = {{"index", 0}};
                std::string finish = r.finish == "abort" ? "stop" : r.finish;
                if (chat) {
                    OutputParser parser(inkling, is_mistral, is_muse, is_hy4, reasoning, thinking, tools);
                    const auto d = parser.feed(r.text, true);
                    ojson msg = {{"role", "assistant"}};
                    const bool called = !d.tool_calls.empty();
                    const std::string content = called && d.content.find_first_not_of(" \t\r\n") == std::string::npos ? "" : d.content;
                    msg["content"] = content.empty() && called ? ojson(nullptr) : ojson(content);
                    msg["refusal"] = nullptr;
                    msg["annotations"] = nullptr;
                    msg["audio"] = nullptr;
                    msg["function_call"] = nullptr;
                    if (called) {
                        ojson calls = ojson::array();
                        for (const auto& c : d.tool_calls)
                            calls.push_back({{"id", c.id}, {"type", "function"}, {"function", {{"name", c.name}, {"arguments", c.arguments}}}});
                        msg["tool_calls"] = calls;
                        finish = "tool_calls";
                    }
                    const ojson rval =
                        (reasoning && !exclude_reasoning && !d.reasoning.empty()) ? ojson(d.reasoning) : ojson(nullptr);
                    msg["reasoning"] = rval;
                    msg["reasoning_content"] = rval;
                    choice["message"] = msg;
                } else {
                    choice["text"] = r.text;
                }
                choice["logprobs"] = nullptr;
                choice["finish_reason"] = finish;
                choice["stop_reason"] = r.stop_reason;
                if (!chat) choice["prompt_logprobs"] = nullptr;
                ojson resp = {{"id", id}, {"object", object}, {"created", created}, {"model", model_name},
                              {"choices", ojson::array({choice})}};
                if (chat) {
                    resp["service_tier"] = nullptr;
                    resp["system_fingerprint"] = nullptr;
                }
                resp["usage"] = usage_json(r);
                resp["timings"] = timings_json(r);
                resp["prompt_logprobs"] = nullptr;
                resp["prompt_token_ids"] = nullptr;
                resp["kv_transfer_params"] = nullptr;
                res.set_content(resp.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace), "application/json");
                return;
            }
            struct StreamState {
                std::vector<int32_t> prompt;
                SamplingParams sp;
                std::vector<std::string> stops;
                ojson tools;
                std::vector<VisionImage> images;
                std::vector<JobImageSpan> image_spans;
                std::vector<std::shared_ptr<const MuseVideo>> videos;
                std::vector<JobMediaSpan> media_spans;
                std::shared_ptr<AsyncMediaPayload> async_media;
            };
            auto ss = std::make_shared<StreamState>(StreamState{
                std::move(prompt), std::move(sp), std::move(stops), std::move(tools),
                std::move(images), std::move(image_spans), std::move(videos), std::move(media_spans),
                std::move(async_media)});
            res.set_header("Cache-Control", "no-cache");
            res.set_chunked_content_provider("text/event-stream", [&S, ss, skip_special, include_stop, include_usage, continuous_usage, id,
                                                                    created, model_name, chat, inkling, is_mistral, is_muse, is_hy4, reasoning, exclude_reasoning, thinking](size_t, httplib::DataSink& sink) {
                const std::string obj = chat ? "chat.completion.chunk" : "text_completion";
                auto write = [&](const std::string& s) { return sink.write(s.data(), s.size()); };
                bool alive = true;

                if (ss->async_media) {
                    // Emit an immediate SSE keepalive comment so clients/proxies see live stream activity right away.
                    alive = write(": keep-alive\n\n");
                    if (!alive) {
                        sink.done();
                        return true;
                    }
                    struct AsyncResult {
                        std::mutex mu;
                        std::condition_variable cv;
                        std::atomic<bool> cancel{false};
                        bool done = false;
                        int err_status = 0;
                        std::string err_type;
                        std::string err_msg;
                    } ares;

                    auto payload = std::move(ss->async_media);
                    std::thread worker([&]() {
                        try {
                            std::vector<VisionImage> l_imgs;
                            l_imgs.reserve(payload->urls.size());
                            for (const auto& u : payload->urls) {
                                if (ares.cancel.load(std::memory_order_relaxed))
                                    throw HttpError(499, "image decode cancelled");
                                l_imgs.push_back(load_image_url(S, u));
                            }
                            payload->urls.clear();
                            payload->urls.shrink_to_fit();
                            auto l_vids = load_videos(S, payload->video_specs, &ares.cancel);
                            payload->video_specs.clear();
                            payload->video_specs.shrink_to_fit();
                            if (ares.cancel.load(std::memory_order_relaxed))
                                throw HttpError(499, "request cancelled");
                            std::vector<JobImageSpan> l_ispans;
                            std::vector<JobMediaSpan> l_mspans;
                            auto l_prompt = S.render_chat_tokens_mm(payload->vars, l_imgs, l_vids, l_ispans, l_mspans);
                            if (l_prompt.empty()) throw HttpError(400, "the prompt is empty");
                            auto l_sp = decode_sampling(S, payload->sampling_req, uint32_t(l_prompt.size()));
                            ss->prompt = std::move(l_prompt);
                            ss->sp = std::move(l_sp);
                            ss->images = std::move(l_imgs);
                            ss->image_spans = std::move(l_ispans);
                            ss->videos = std::move(l_vids);
                            ss->media_spans = std::move(l_mspans);
                        } catch (const HttpError& e) {
                            ares.err_status = e.status;
                            ares.err_type = e.type;
                            ares.err_msg = e.what();
                        } catch (const std::exception& e) {
                            ares.err_status = 500;
                            ares.err_type = "InternalServerError";
                            ares.err_msg = e.what();
                        }
                        {
                            std::lock_guard lk(ares.mu);
                            ares.done = true;
                        }
                        ares.cv.notify_one();
                    });
                    struct WorkerJoinGuard {
                        std::thread& t;
                        std::atomic<bool>& c;
                        ~WorkerJoinGuard() {
                            c.store(true, std::memory_order_relaxed);
                            if (t.joinable()) t.join();
                        }
                    } join_guard{worker, ares.cancel};

                    using clk = std::chrono::steady_clock;
                    auto last_ka = clk::now();
                    {
                        std::unique_lock lk(ares.mu);
                        while (!ares.done) {
                            if (ares.cv.wait_for(lk, std::chrono::milliseconds(100), [&] { return ares.done; }))
                                break;
                            lk.unlock();
                            if (S.shutting_down.load(std::memory_order_relaxed) || !sink.is_writable()) {
                                ares.cancel.store(true, std::memory_order_relaxed);
                                alive = false;
                                lk.lock();
                                break;
                            }
                            const auto now = clk::now();
                            if (now - last_ka >= std::chrono::milliseconds(500)) {
                                alive = write(": keep-alive\n\n");
                                last_ka = now;
                                if (!alive) {
                                    ares.cancel.store(true, std::memory_order_relaxed);
                                    lk.lock();
                                    break;
                                }
                            }
                            lk.lock();
                        }
                    }
                    if (worker.joinable()) worker.join();
                    if (!alive) {
                        sink.done();
                        return true;
                    }
                    if (!ares.err_msg.empty()) {
                        const ojson err_obj = ojson::parse(
                            error_json(ares.err_msg, ares.err_type.empty() ? "BadRequest" : ares.err_type,
                                       ares.err_status ? ares.err_status : 400));
                        write(sse(err_obj));
                        write("data: [DONE]\n\n");
                        sink.done();
                        return true;
                    }
                }

                const uint32_t prompt_tokens = uint32_t(ss->prompt.size());
                uint32_t done_tokens = 0;
                auto chunk = [&](ojson choice) {
                    ojson c = {{"id", id}, {"object", obj}, {"created", created}, {"model", model_name}, {"choices", ojson::array({choice})}};
                    if (continuous_usage)
                        c["usage"] = {{"prompt_tokens", prompt_tokens}, {"total_tokens", prompt_tokens + done_tokens},
                                      {"completion_tokens", done_tokens}};
                    return c;
                };
                if (chat) alive = write(sse(chunk({{"index", 0}, {"delta", {{"role", "assistant"}, {"content", ""}}}, {"logprobs", nullptr}, {"finish_reason", nullptr}})));
                OutputParser parser(inkling, is_mistral, is_muse, is_hy4, reasoning, thinking, ss->tools);
                int tool_index = 0;
                auto delta_json = [&](const ParserDelta& d) {
                    ojson delta = ojson::object();
                    if (!exclude_reasoning && !d.reasoning.empty()) {
                        delta["reasoning"] = d.reasoning;
                        delta["reasoning_content"] = d.reasoning;
                    }
                    if (!d.content.empty()) delta["content"] = d.content;
                    if (!d.tool_calls.empty()) {
                        ojson calls = ojson::array();
                        for (const auto& c : d.tool_calls)
                            calls.push_back({{"index", tool_index++}, {"id", c.id}, {"type", "function"},
                                             {"function", {{"name", c.name}, {"arguments", c.arguments}}}});
                        delta["tool_calls"] = calls;
                    }
                    return delta;
                };
                TextResult r;
                try {
                    r = run_request(S, ss->prompt, ss->sp, ss->stops, skip_special, include_stop, [&](const std::string& text, uint32_t generated) {
                        if (!alive) return false;
                        done_tokens = generated;
                        if (chat) {
                            const auto d = parser.feed(text, false);
                            if (!d.empty()) {
                                const ojson delta = delta_json(d);
                                if (!delta.empty())
                                    alive = write(sse(chunk({{"index", 0}, {"delta", delta}, {"logprobs", nullptr}, {"finish_reason", nullptr}})));
                            }
                        } else {
                            alive = write(sse(chunk({{"index", 0}, {"text", text}, {"logprobs", nullptr}, {"finish_reason", nullptr}, {"stop_reason", nullptr}})));
                        }
                        return alive;
                    }, ss->images, ss->image_spans, [&]() {
                        if (!alive) return false;
                        alive = write(": keep-alive\n\n");
                        return alive;
                    }, ss->videos, ss->media_spans, [&]() {
                        if (alive && !sink.is_writable()) alive = false;
                        return alive;
                    });
                } catch (const std::exception& e) {
                    if (alive) {
                        const ojson err_obj = ojson::parse(error_json(e.what(), "InternalServerError", 500));
                        write(sse(err_obj));
                        write("data: [DONE]\n\n");
                    }
                    sink.done();
                    return true;
                }
                if (alive) {
                    done_tokens = uint32_t(r.gen.tokens.size());
                    std::string finish = r.finish == "abort" ? "stop" : r.finish;
                    if (chat) {
                        const auto d = parser.feed("", true);
                        if (parser.tool_calls_seen() > 0) finish = "tool_calls";
                        write(sse(chunk({{"index", 0}, {"delta", delta_json(d)}, {"logprobs", nullptr}, {"finish_reason", finish},
                                         {"stop_reason", r.stop_reason}})));
                    } else {
                        write(sse(chunk({{"index", 0}, {"text", ""}, {"logprobs", nullptr}, {"finish_reason", finish}, {"stop_reason", r.stop_reason}})));
                    }
                    if (include_usage)
                        write(sse({{"id", id}, {"object", obj}, {"created", created}, {"model", model_name}, {"choices", ojson::array()},
                                   {"usage", usage_json(r)}, {"timings", timings_json(r)}}));
                    write("data: [DONE]\n\n");
                }
                sink.done();
                return true;
            });
        } catch (const HttpError& e) {
            res.status = e.status;
            res.set_content(error_json(e.what(), e.type, e.status), "application/json");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(error_json(e.what(), "InternalServerError", 500), "application/json");
        }
    };
    http.Post("/v1/chat/completions", [&](const httplib::Request& q, httplib::Response& r) { handle(q, r, true); });
    http.Post("/v1/completions", [&](const httplib::Request& q, httplib::Response& r) { handle(q, r, false); });
    http.Post("/v1/tokenize", [&](const httplib::Request& hreq, httplib::Response& res) {
        try {
            auto req = ojson::parse(hreq.body, nullptr, false);
            if (req.is_discarded() || !req.is_object()) throw HttpError(400, "the request body is not a JSON object");
            std::vector<int32_t> toks;
            if (req.contains("messages")) {
                std::vector<std::string> urls;
                std::vector<VideoSpec> video_specs;
                const auto vars = chat_vars(S, req, &urls, &video_specs);
                std::vector<VisionImage> imgs;
                imgs.reserve(urls.size());
                for (const auto& u : urls) imgs.push_back(load_image_url(S, u));
                std::vector<std::shared_ptr<const MuseVideo>> videos = load_videos(S, video_specs);
                std::vector<JobImageSpan> spans;
                std::vector<JobMediaSpan> media_spans;
                toks = S.render_chat_tokens_mm(vars, imgs, videos, spans, media_spans);
            } else if (req.contains("prompt") && req["prompt"].is_string()) {
                toks = S.tok->encode(req["prompt"].get<std::string>());
            } else {
                throw HttpError(400, "messages or prompt is required");
            }
            ojson out = {{"count", toks.size()}, {"max_model_len", opt.max_model_len}, {"token_ids", toks}};
            res.set_content(out.dump(), "application/json");
        } catch (const HttpError& e) {
            res.status = e.status;
            res.set_content(error_json(e.what(), e.type, e.status), "application/json");
        } catch (const std::exception& e) {
            res.status = 500;
            res.set_content(error_json(e.what(), "InternalServerError", 500), "application/json");
        }
    });
    const std::string suffix = S.banner_suffix();
    std::fprintf(stderr, "[g2e] serving %s on %s:%d (max_model_len %u%s)\n",
                 opt.served_name.c_str(), opt.host.c_str(), opt.port, opt.max_model_len, suffix.c_str());

    // Async-signal-safe graceful shutdown: SIGTERM/SIGINT set a flag and write one byte to a
    // self-pipe; a watcher thread stops the HTTP accept loop, then the backend shutdown hook
    // runs after listen() returns so streams synchronize and Device destructs cleanly.
    int signal_pipe[2] = {-1, -1};
    if (!make_signal_pipe(signal_pipe))
        std::fprintf(stderr, "[g2e] warning: could not create signal self-pipe; using flag polling\n");
    g_signal_received = 0;
    g_signal_pipe_write = static_cast<std::sig_atomic_t>(signal_pipe[1]);
    struct sigaction sa {};
    sa.sa_handler = g2e_shutdown_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    struct sigaction old_term {};
    struct sigaction old_int {};
    const bool term_installed = ::sigaction(SIGTERM, &sa, &old_term) == 0;
    const bool int_installed = ::sigaction(SIGINT, &sa, &old_int) == 0;
    if (!term_installed || !int_installed)
        std::fprintf(stderr, "[g2e] warning: could not install SIGTERM/SIGINT handlers\n");

    std::atomic<bool> watcher_stop{false};
    std::thread signal_watcher([&]() {
        const int rfd = signal_pipe[0];
        while (true) {
            if (watcher_stop.load(std::memory_order_relaxed)) return;
            if (g_signal_received != 0) {
                S.shutting_down.store(true, std::memory_order_relaxed);
                http.stop();
                return;
            }
            if (rfd >= 0) {
                struct pollfd pfd {};
                pfd.fd = rfd;
                pfd.events = POLLIN;
                const int pr = ::poll(&pfd, 1, 250);
                if (pr > 0) {
                    if (pfd.revents & POLLIN) {
                        char buf[64];
                        ssize_t n;
                        do {
                            n = ::read(rfd, buf, sizeof(buf));
                        } while (n < 0 && errno == EINTR);
                        (void)n;
                        S.shutting_down.store(true, std::memory_order_relaxed);
                        http.stop();
                        return;
                    }
                    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return;
                }
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        }
    });

    bool listen_ok = true;
    if (!S.shutting_down.load(std::memory_order_relaxed)) {
        listen_ok = http.listen(opt.host, opt.port);
    } else {
        listen_ok = true;  // signal arrived before the accept loop started
    }

    S.shutting_down.store(true, std::memory_order_relaxed);
    watcher_stop.store(true, std::memory_order_relaxed);
    if (signal_pipe[1] >= 0) {
        const char wake = 1;
        const ssize_t ignored = ::write(signal_pipe[1], &wake, 1);
        (void)ignored;
    }
    if (signal_watcher.joinable()) signal_watcher.join();
    g_signal_pipe_write = -1;
    if (int_installed) ::sigaction(SIGINT, &old_int, nullptr);
    if (term_installed) ::sigaction(SIGTERM, &old_term, nullptr);
    if (signal_pipe[0] >= 0) ::close(signal_pipe[0]);
    if (signal_pipe[1] >= 0) ::close(signal_pipe[1]);

    S.shutdown();
    clear_video_decode_cache();
    if (!listen_ok) {
        std::fprintf(stderr, "[g2e] cannot listen on %s:%d\n", opt.host.c_str(), opt.port);
        return 1;
    }
    return 0;
}

}  // namespace g2e::server
