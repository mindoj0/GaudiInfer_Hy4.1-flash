// Shared OpenAI-compatible HTTP server interface and model-independent utilities.
// Model backends live in apps/server/backend_<model>.cpp and have ZERO cross-model includes.
#pragma once

#include "g2e/direct_mme.hpp"
#include "g2e/muse_video.hpp"
#include "g2e/runtime.hpp"
#include "g2e/sampling.hpp"
#include "g2e/tokenizer.hpp"
#include "g2e/vision.hpp"
#include "g2e/weights.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifdef __linux__
#include <sys/mman.h>
#endif

namespace g2e::server {

using ojson = nlohmann::ordered_json;

struct Options {
    std::string model_dir, target_pack, draft_pack, served_name, host = "0.0.0.0", api_key, reasoning_parser;
    int port = 8000;
    uint32_t max_model_len = 32768;
    std::string vision_pack;        // image input (vision encoder pack); none: text only
    uint64_t max_image_pixels = 0;  // 0: the processor's limit
    uint32_t slots = 1;             // requests resident at once (model slots), interleaved step by step
    double kv_gib = 0;              // KV cache budget of all slots; 0: the device memory left after loading, less 4 GiB
    std::string spec_mode = "auto"; // auto | dflash2 | mtp | off (for qwen4_moe)
    uint32_t mtp_k = 3;             // Native 1L MTP lookahead K in [1..5]
};

struct HttpError : std::runtime_error {
    int status;
    std::string type;
    HttpError(int s, const std::string& msg, std::string t = "BadRequestError")
        : std::runtime_error(msg), status(s), type(std::move(t)) {}
};

std::string error_json(const std::string& msg, const std::string& type, int code);
std::string read_file(const std::string& path);

// Fast single-pass 256-byte LUT base64 decoders (standard + URL-safe, zero-copy string_view).
std::vector<uint8_t> decode_raw_base64_bytes(std::string_view b64_str, const std::string& kind,
                                             size_t max_bytes);
std::vector<uint8_t> decode_data_url_bytes(std::string_view url, const std::string& kind,
                                           size_t max_bytes);

// Self-contained FIPS-180-4 SHA-256 (hardware SHA-NI when available, scalar fallback).
std::array<uint8_t, 32> sha256_bytes(const uint8_t* data, size_t len);

struct VideoDecodeCacheStats {
    size_t entries = 0;
    uint64_t bytes = 0;
    uint64_t budget_bytes = 0;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
};
class ServerBackend;
std::shared_ptr<const MuseVideo> load_video_bytes_cached(const ServerBackend& S,
                                                         const uint8_t* data, size_t size,
                                                         const std::atomic<bool>* cancel = nullptr);
VideoDecodeCacheStats video_decode_cache_stats();
void clear_video_decode_cache();

// Fast exact vectorized softmax helpers (AVX2+FMA on x86_64, scalar fallback elsewhere).
std::pair<float, int32_t> fast_max_and_argmax(const float* lp, size_t V);
double fast_softmax_sum_collect(const float* lp, size_t V, float mx, float inv_t,
                                float cut_lg, float hi_lg,
                                std::vector<std::pair<float, int32_t>>* hi_out);
int32_t fast_softmax_draw_bg(const float* lp, size_t V, float mx, float inv_t, float cut_lg,
                             double rem, int32_t fallback, const int32_t* skip_sorted, int n_skip);

// Exact filtered target probability distribution (vLLM order: temperature, top_k, top_p, min_p).
std::vector<std::pair<int32_t, double>> build_target_dist(const float* lg, size_t V, const SamplingParams& p);
int32_t draw_dist(const std::vector<std::pair<int32_t, double>>& dist, std::mt19937_64& rng);
int32_t sample_logits(const std::vector<float>& lg, const SamplingParams& p, std::mt19937_64& rng);

template <typename PartT, typename FallbackFn>
inline std::vector<std::pair<int32_t, double>> build_target_dist_topk64(
    const PartT& part, size_t V, const SamplingParams& p, FallbackFn&& fallback_row) {
    std::array<std::pair<float, int32_t>, 768> items;
    size_t n_pass = 0;
    const float mb = part.max_bound;
    for (size_t i = 0; i < 768; ++i) {
        const float v = part.val[i];
        if (v > mb) items[n_pass++] = {v, part.idx[i]};
    }
    auto cmp = [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    };
    if (p.greedy()) {
        if (n_pass >= 1u) {
            const auto it = std::min_element(items.begin(), items.begin() + long(n_pass), cmp);
            return {{it->second, 1.0}};
        }
        const float* row = fallback_row(part.row_xsc);
        return {{fast_max_and_argmax(row, V).second, 1.0}};
    }
    const size_t K = std::clamp<size_t>(size_t(p.top_k), 1u, 64u);
    if (n_pass < K) {
        const float* row = fallback_row(part.row_xsc);
        return build_target_dist(row, V, p);
    }
    std::partial_sort(items.begin(), items.begin() + long(K), items.begin() + long(n_pass), cmp);
    const float inv_t = 1.0f / p.temperature;
    const float mx = items[0].first;
    std::vector<std::pair<float, int32_t>> c;
    c.reserve(K);
    for (size_t i = 0; i < K; ++i) {
        const float z = (items[i].first - mx) * inv_t;
        if (z > -30.f) c.push_back({z, items[i].second});
        else break;
    }
    if (c.empty()) return {{items[0].second, 1.0}};
    double sum = 0.0;
    std::vector<double> pr(c.size());
    for (size_t i = 0; i < c.size(); ++i) sum += pr[i] = std::exp(double(c[i].first));
    size_t n = c.size();
    if (p.top_p < 1.0f) {
        double acc = 0.0;
        for (size_t i = 0; i < c.size(); ++i) {
            acc += pr[i] / sum;
            if (acc >= p.top_p) { n = i + 1; break; }
        }
    }
    if (p.min_p > 0.0f) {
        const double thr = double(p.min_p) * pr[0];
        size_t m = 0;
        while (m < n && pr[m] >= thr) ++m;
        n = std::max<size_t>(m, 1u);
    }
    double tot = 0.0;
    for (size_t i = 0; i < n; ++i) tot += pr[i];
    std::vector<std::pair<int32_t, double>> dist;
    dist.reserve(n);
    const double inv_tot = 1.0 / tot;
    for (size_t i = 0; i < n; ++i) dist.push_back({c[i].second, pr[i] * inv_tot});
    return dist;
}

struct FreeDeleter {
    void operator()(uint8_t* p) const noexcept { std::free(p); }
};

inline std::unique_ptr<uint8_t[], FreeDeleter> alloc_snap_host(uint64_t bytes) {
    void* p = nullptr;
    const size_t align = (bytes >= (2u << 20)) ? (2u << 20) : 4096u;
    const size_t sz = size_t(((bytes + align - 1) / align) * align);
    if (posix_memalign(&p, align, sz) != 0 || !p) throw std::bad_alloc();
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (bytes >= (2u << 20)) madvise(p, sz, MADV_HUGEPAGE);
#endif
    return std::unique_ptr<uint8_t[], FreeDeleter>(static_cast<uint8_t*>(p));
}

struct JobImageSpan {
    uint32_t tok_start = 0, tok_len = 0;
};

struct JobMediaSpan {
    uint32_t tok_start = 0, tok_len = 0;
    bool is_video = false;
    uint32_t media_idx = 0, group_idx = 0;
};

struct Job {
    std::vector<int32_t> prompt;
    SamplingParams sp;
    std::vector<VisionImage> images;
    std::vector<JobImageSpan> image_spans;  // parallel to images, populated when expanding images
    std::vector<std::shared_ptr<const MuseVideo>> videos;
    std::vector<JobMediaSpan> media_spans;  // ordered image/video-group spans (Muse)
    std::mutex mu;
    std::condition_variable cv;
    std::vector<int32_t> tokens;  // delivered, not taken by the request thread yet
    bool done = false, cancel = false;
    GenerationResult gen;
    std::string error;
};

uint64_t job_image_salt(const Job& job);

class ServerBackend {
public:
    explicit ServerBackend(Options opt_in) : opt(std::move(opt_in)) {}
    virtual ~ServerBackend() = default;

    // Lifecycle & scheduling
    virtual void load() = 0;
    // Graceful shutdown hook: called after the HTTP listen loop returns so Gaudi2 streams can
    // synchronize and Device objects destruct cleanly without leaving runtime logs behind.
    virtual void shutdown() {}

    // Telemetry & live prefix-cache budget
    virtual void fill_stats(ojson& j) = 0;  // called under stats_mu lock
    virtual ojson prefix_budget_response(double requested_gb) = 0;
    virtual std::string banner_suffix() const = 0;

    // Model-family hooks used by the shared OpenAI frontend
    virtual bool is_inkling() const { return false; }
    virtual bool is_qwen4() const { return false; }
    virtual bool is_mistral5() const { return false; }
    virtual bool is_muse15() const { return false; }
    virtual bool is_hy4() const { return false; }
    virtual std::string render_chat(const ojson& vars) const { return tpl->render(vars); }
    virtual bool has_vision() const = 0;
    virtual bool has_video() const { return false; }
    virtual VisionImage preprocess_rgb(const uint8_t* rgb, int w, int h) const = 0;
    virtual MuseVideo preprocess_video_bytes(const uint8_t* /*data*/, size_t /*size*/) const {
        throw HttpError(400, "this server does not support video input");
    }
    virtual MuseVideo preprocess_video_bytes_cancellable(const uint8_t* data, size_t size,
                                                         const std::atomic<bool>* /*cancel*/) const {
        return preprocess_video_bytes(data, size);
    }
    virtual MuseVideo preprocess_video_frames(const std::vector<std::vector<uint8_t>>& /*rgb_frames*/,
                                              int /*width*/, int /*height*/) const {
        throw HttpError(400, "this server does not support video input");
    }
    virtual MuseVideo preprocess_video_frames_cancellable(const std::vector<std::vector<uint8_t>>& rgb_frames,
                                                          int width, int height,
                                                          const std::atomic<bool>* /*cancel*/) const {
        return preprocess_video_frames(rgb_frames, width, height);
    }
    virtual int32_t image_token() const = 0;
    // Expand one placeholder image token into its model-specific token sequence.
    // Default (Qwen3.5/Qwen4/Inkling2): [image_token()] * img.tokens().
    // Mistral 5 (Pixtral) overrides to emit ([IMG]*cols + [IMG_BREAK])*rows with final [IMG_BREAK]->[IMG_END].
    virtual std::vector<int32_t> expand_image_tokens(const VisionImage& img) const {
        return std::vector<int32_t>(img.tokens(), image_token());
    }
    // Render the chat template, tokenize it, and expand each image placeholder token in order.
    // `images` is mutable so Mistral 5 can reorder images to match prompt token order.
    virtual std::vector<int32_t> render_chat_tokens(const ojson& vars,
                                                    std::vector<VisionImage>& images,
                                                    std::vector<JobImageSpan>& out_spans) const {
        out_spans.clear();
        std::vector<int32_t> prompt = tok->encode(render_chat(vars));
        if (images.empty()) return prompt;
        std::vector<int32_t> expanded;
        expanded.reserve(prompt.size());
        size_t k = 0;
        const int32_t img_tok = image_token();
        for (int32_t t : prompt) {
            if (t == img_tok && k < images.size()) {
                const auto seq = expand_image_tokens(images[k]);
                out_spans.push_back({uint32_t(expanded.size()), uint32_t(seq.size())});
                expanded.insert(expanded.end(), seq.begin(), seq.end());
                ++k;
            } else {
                expanded.push_back(t);
            }
        }
        if (k != images.size()) throw HttpError(400, "the chat template did not place every image");
        return expanded;
    }
    // Multimodal (image + video) variant used by the Muse backend. Other backends reject non-empty
    // videos and delegate to the unchanged image-only path above.
    virtual std::vector<int32_t> render_chat_tokens_mm(
        const ojson& vars,
        std::vector<VisionImage>& images,
        std::vector<std::shared_ptr<const MuseVideo>>& videos,
        std::vector<JobImageSpan>& out_image_spans,
        std::vector<JobMediaSpan>& out_media_spans) const {
        if (!videos.empty())
            throw HttpError(400, "this server does not support video input");
        out_media_spans.clear();
        return render_chat_tokens(vars, images, out_image_spans);
    }

    // Shared queue / stats / budget helpers
    size_t queued() {
        std::lock_guard lk(sched_mu);
        return queue.size();
    }
    void submit(std::shared_ptr<Job> job) {
        {
            std::lock_guard lk(sched_mu);
            queue.push_back(std::move(job));
        }
        sched_cv.notify_one();
    }
    bool has_pending_prefix_budget() {
        std::lock_guard lk(cfg_mu);
        return prefix_budget_pending;
    }
    void set_host_prefix_budget(uint64_t bytes) {
        {
            std::lock_guard slk(sched_mu);
            std::lock_guard clk(cfg_mu);
            prefix_budget_req = bytes;
            prefix_budget_pending = true;
        }
        sched_cv.notify_one();
        std::unique_lock lk(cfg_mu);
        cfg_cv.wait_for(lk, std::chrono::seconds(60), [&] { return !prefix_budget_pending; });
    }

    static uint64_t next_backend_uid() {
        static std::atomic<uint64_t> counter{1};
        return counter.fetch_add(1, std::memory_order_relaxed);
    }

    const uint64_t backend_uid = next_backend_uid();
    Options opt;
    std::unique_ptr<WeightPack> target, draft, vpack;
    std::unique_ptr<Device> dev;
    std::unique_ptr<Stream> stream;
    std::unique_ptr<Tokenizer> tok;
    std::unique_ptr<ChatTemplate> tpl;
    ojson gen_defaults = ojson::object();
    std::vector<int32_t> eos;
    int64_t started = std::time(nullptr);

    struct Totals {
        uint64_t requests = 0, cached_requests = 0, prompt_tokens = 0, cached_tokens = 0;
    } totals;
    std::mutex stats_mu;

    std::deque<std::shared_ptr<Job>> queue;
    std::mutex sched_mu;
    std::condition_variable sched_cv;
    std::thread sched_thread;
    uint64_t sched_tick = 0;
    uint64_t kv_budget = 0;

    std::atomic<bool> shutting_down{false};
    std::atomic<uint64_t> kv_used{0}, kv_evictions{0}, device_free_bytes{0}, device_total_bytes{0};
    std::atomic<uint32_t> slots_active{0}, slots_decoding{0}, slots_prefilling{0};
    std::atomic<uint64_t> live_decode_tokens{0}, live_decode_rounds{0}, live_prefill_tokens{0};

    // Host-RAM snapshot prefix-cache telemetry (used by Inkling-2, Qwen4-Exp, Qwen4-MoE)
    std::atomic<uint64_t> ink_snap_used_bytes{0}, ink_snap_budget_live{0};
    std::atomic<size_t> ink_snap_count{0};
    std::atomic<uint64_t> ink_snap_hits{0}, ink_snap_misses{0}, ink_snap_restored_tokens{0};

    std::mutex cfg_mu;
    std::condition_variable cfg_cv;
    bool prefix_budget_pending = false;
    uint64_t prefix_budget_req = 0;

    static constexpr uint32_t kPrefillStep = 2048;
    static constexpr uint32_t kPrefillStepSolo = 4096;
    static constexpr uint64_t kMarginBytes = 4ull << 30;
};

// Parse CLI flags into Options; returns 0 on success or an exit code (2) on error.
int parse_server_options(int argc, char** argv, Options& opt);

// Load the backend and start the OpenAI-compatible HTTP server loop.
int run_http_server(std::unique_ptr<ServerBackend> backend);

// Per-model backend factories (implemented in separate translation units).
std::unique_ptr<ServerBackend> make_qwen35_backend(Options opt);
std::unique_ptr<ServerBackend> make_qwen4_moe_backend(Options opt);
std::unique_ptr<ServerBackend> make_qwen4_exp_backend(Options opt);
std::unique_ptr<ServerBackend> make_inkling2_backend(Options opt);
std::unique_ptr<ServerBackend> make_mistral5_backend(Options opt);
std::unique_ptr<ServerBackend> make_mistral5_flash_backend(Options opt);
std::unique_ptr<ServerBackend> make_hy4_flash_backend(Options opt);
std::unique_ptr<ServerBackend> make_muse15_backend(Options opt);
#ifdef G2E_HAVE_QWEN4_DIRECT
std::unique_ptr<ServerBackend> make_qwen4_direct_backend(Options opt);
#endif

}  // namespace g2e::server
