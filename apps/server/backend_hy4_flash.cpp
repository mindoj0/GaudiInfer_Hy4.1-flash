// SPDX-License-Identifier: Apache-2.0
// Tencent Hy4.1-flash (HYV4FlashForConditionalGeneration, 220B-A12B) OpenAI HTTP server backend.
// Runs in ONE process on 2x Intel Gaudi2 (0-Synapse Direct-SCAL PP-2) + Host RAM Engram + Card-1 DFly2.1.
#include "common.hpp"
#include "g2e/hy4_flash.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace g2e::server {
namespace {

// Match Python json.dumps(..., ensure_ascii=False) default separators (", ", ": ") used by chat_template.jinja.
std::string json_py_dump(const ojson& j) {
    if (j.is_object()) {
        std::string s = "{";
        bool first = true;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (!first) s += ", ";
            first = false;
            s += ojson(it.key()).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + ": " + json_py_dump(it.value());
        }
        s += "}";
        return s;
    }
    if (j.is_array()) {
        std::string s = "[";
        for (size_t i = 0; i < j.size(); ++i) {
            if (i) s += ", ";
            s += json_py_dump(j[i]);
        }
        s += "]";
        return s;
    }
    return j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

std::string tool_to_hy4_json(const ojson& tool) {
    if (!tool.is_object()) return json_py_dump(tool);
    std::string s = "{";
    bool first = true;
    for (auto it = tool.begin(); it != tool.end(); ++it) {
        if (it.key() == "defer_loading" || it.key() == "strict") continue;
        if (!first) s += ", ";
        first = false;
        s += ojson(it.key()).dump(-1, ' ', false, nlohmann::json::error_handler_t::replace) + ": " + json_py_dump(it.value());
    }
    s += "}";
    return s;
}

std::string extract_hy4_content(const ojson& content, const std::string& hytk) {
    if (content.is_null()) return "";
    if (content.is_string()) return content.get<std::string>();
    if (!content.is_array()) return content.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    const std::string img_toks = "<\xef\xbd\x9c" "hy_image\xe2\x96\x81" "start" + hytk + "\xef\xbd\x9c>"
                                 "<\xef\xbd\x9c" "hy_image\xe2\x96\x81" "pad"   + hytk + "\xef\xbd\x9c>"
                                 "<\xef\xbd\x9c" "hy_image\xe2\x96\x81" "end"   + hytk + "\xef\xbd\x9c>";
    std::string out;
    for (const auto& item : content) {
        if (item.is_string()) {
            out += item.get<std::string>();
        } else if (item.is_object()) {
            const std::string t = item.value("type", "text");
            if ((t == "text" || t == "input_text") && item.contains("text") && item["text"].is_string()) {
                out += item["text"].get<std::string>();
            } else if (t == "image" || t == "image_url" || t == "input_image" ||
                       item.contains("image") || item.contains("image_url")) {
                out += img_toks;
            }
        }
    }
    return out;
}

std::string render_hy4_tools_prompt(const ojson& tools, const std::string& hytk) {
    const std::string tcs_b = "<tool_calls" + hytk + ">";
    const std::string tcs_e = "</tool_calls" + hytk + ">";
    const std::string tc_b = "<tool_call" + hytk + ">";
    const std::string tc_e = "</tool_call" + hytk + ">";
    const std::string ak_b = "<arg_key" + hytk + ">";
    const std::string ak_e = "</arg_key" + hytk + ">";
    const std::string av_b = "<arg_value" + hytk + ">";
    const std::string av_e = "</arg_value" + hytk + ">";

    std::string s = "# Tools\n\nYou may call one or more functions to assist with the user query."
                    "\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    bool first = true;
    for (const auto& tool : tools) {
        const auto& t = (tool.is_object() && tool.contains("function")) ? tool["function"] : tool;
        if (t.is_object() && t.contains("defer_loading") && t["defer_loading"].is_boolean() && t["defer_loading"].get<bool>())
            continue;
        if (!first) s += "\n";
        first = false;
        s += tool_to_hy4_json(t);
    }
    s += "\n</tools>\n\n";
    s += "For function call returns, you should first print " + tcs_b;
    s += "\nFor each function call, you should return object like:\n";
    s += tc_b + "{function-name}" + ak_b + "{arg-key-1}" + ak_e + av_b + "{arg-value-1}" + av_e +
         ak_b + "{arg-key-2}" + ak_e + av_b + "{arg-value-2}" + av_e + "..." + tc_e;
    s += "\nAt the end of function call returns, you should print " + tcs_e;
    return s;
}

std::string render_hy4_tool_response(const ojson& msg, const std::string& hytk) {
    const std::string tr_b = "<tool_response" + hytk + ">";
    const std::string tr_e = "</tool_response" + hytk + ">";
    std::string out = tr_b;
    if (!msg.contains("content") || msg["content"].is_null()) {
        out += tr_e;
        return out;
    }
    const auto& content = msg["content"];
    if (content.is_string()) {
        out += content.get<std::string>();
    } else if (content.is_array()) {
        bool tools_open = false;
        for (const auto& item : content) {
            const bool is_search = item.is_object() && item.value("type", "") == "tool_search_output";
            if (is_search && !tools_open) {
                out += "<tools>\n";
                tools_open = true;
            } else if (!is_search && tools_open) {
                out += "</tools>";
                tools_open = false;
            }
            if (is_search) {
                if (item.contains("tools") && item["tools"].is_array()) {
                    for (const auto& tool : item["tools"]) {
                        const auto& t = (tool.is_object() && tool.contains("function")) ? tool["function"] : tool;
                        out += tool_to_hy4_json(t) + "\n";
                    }
                }
            } else if (item.is_object() && item.contains("output")) {
                out += extract_hy4_content(item["output"], hytk);
            } else {
                out += extract_hy4_content(ojson::array({item}), hytk);
            }
        }
        if (tools_open) out += "</tools>";
    } else {
        out += extract_hy4_content(content, hytk);
    }
    out += tr_e;
    return out;
}

// Lightweight content-addressed media descriptor for SHA-256 multimodal prefix cache matching (0 aliasing!)
struct Hy4MediaKey {
    uint32_t tok_start = 0;
    uint32_t tok_len = 0;
    uint32_t rows_tok = 0;
    uint32_t cols_tok = 0;
    std::array<uint8_t, 32> sha{};
    bool operator==(const Hy4MediaKey& o) const {
        return tok_start == o.tok_start && tok_len == o.tok_len &&
               rows_tok == o.rows_tok && cols_tok == o.cols_tok && sha == o.sha;
    }
};

// Compute content-addressed multimodal LCP length <= lcp(a, b) that:
//   1. Stops before any divergent media span (different offset, length, grid, or SHA-256!)
//   2. Never cuts inside any image token span in either `src_m` or `job_m`.
size_t hy4_mm_lcp_len(const std::vector<int32_t>& a, const std::vector<Hy4MediaKey>& a_m,
                      const std::vector<int32_t>& b, const std::vector<Hy4MediaKey>& b_m) {
    const size_t m = std::min(a.size(), b.size());
    size_t L = 0;
    while (L < m && a[L] == b[L]) ++L;
    if (a_m.empty() && b_m.empty()) return L;
    // Compare media spans in ascending tok_start order up to L
    const size_t nm = std::max(a_m.size(), b_m.size());
    for (size_t i = 0; i < nm; ++i) {
        const bool ha = (i < a_m.size() && a_m[i].tok_start < L);
        const bool hb = (i < b_m.size() && b_m[i].tok_start < L);
        if (!ha && !hb) break;
        if (ha && hb) {
            if (a_m[i] == b_m[i]) {
                if (L < size_t(a_m[i].tok_start) + size_t(a_m[i].tok_len)) {
                    L = a_m[i].tok_start;
                    break;
                }
                continue;
            }
            L = std::min<size_t>(L, std::min(a_m[i].tok_start, b_m[i].tok_start));
            break;
        }
        const uint32_t cut = ha ? a_m[i].tok_start : b_m[i].tok_start;
        L = std::min<size_t>(L, cut);
        break;
    }
    return L;
}

size_t hy4_clamp_outside_media(size_t L, const std::vector<Hy4MediaKey>& a_m, const std::vector<Hy4MediaKey>& b_m) {
    for (const auto& sp : a_m) {
        if (sp.tok_start < L && L < size_t(sp.tok_start) + size_t(sp.tok_len)) L = sp.tok_start;
    }
    for (const auto& sp : b_m) {
        if (sp.tok_start < L && L < size_t(sp.tok_start) + size_t(sp.tok_len)) L = sp.tok_start;
    }
    return L;
}

// Host-RAM LRU cache for encoded Vision BF16 features keyed by SHA-256 (0 ms re-encode on repeated CUA screenshots!)
struct Hy4VisionFeatCache {
    struct Entry {
        std::array<uint8_t, 32> sha{};
        uint64_t bytes = 0;
        uint64_t tick = 0;
        std::shared_ptr<const std::vector<uint16_t>> feat;
    };
    uint64_t budget_bytes = 512ull << 20;
    uint64_t used_bytes = 0;
    uint64_t tick = 0;
    std::vector<Entry> entries;

    std::shared_ptr<const std::vector<uint16_t>> get(const std::array<uint8_t, 32>& sha) {
        for (auto& e : entries) {
            if (e.sha == sha) {
                e.tick = ++tick;
                return e.feat;
            }
        }
        return nullptr;
    }

    void put(const std::array<uint8_t, 32>& sha, std::shared_ptr<const std::vector<uint16_t>> feat) {
        if (!feat || budget_bytes == 0) return;
        const uint64_t nb = uint64_t(feat->size()) * 2ull;
        if (nb > budget_bytes) return;
        for (auto& e : entries) {
            if (e.sha == sha) {
                e.tick = ++tick;
                return;
            }
        }
        while (used_bytes + nb > budget_bytes && !entries.empty()) {
            size_t v = 0;
            for (size_t i = 1; i < entries.size(); ++i)
                if (entries[i].tick < entries[v].tick) v = i;
            used_bytes -= entries[v].bytes;
            entries.erase(entries.begin() + long(v));
        }
        entries.push_back({sha, nb, ++tick, std::move(feat)});
        used_bytes += nb;
    }
};

class Hy4FlashBackend final : public ServerBackend {
public:
    explicit Hy4FlashBackend(Options opt_in) : ServerBackend(std::move(opt_in)) {}

    ~Hy4FlashBackend() override { shutdown(); }

    void load() override { load_hy4(); }

    void shutdown() override {
        if (shutting_down.exchange(true)) return;
        sched_cv.notify_all();
        if (sched_thread.joinable()) sched_thread.join();
        hy4.reset();
        vision_pack_wp.reset();
        target.reset();
    }

    bool is_hy4() const override { return true; }
    bool has_vision() const override { return hy4 && hy4->has_vision(); }

    VisionImage preprocess_rgb(const uint8_t* rgb, int w, int h) const override {
        if (!has_vision()) throw HttpError(400, "Hy4.1-flash server is text-only (start with --vision-pack)");
        auto vc = hy4->vision_config();
        if (opt.max_image_pixels > 0) vc.max_pixels = uint32_t(std::min<uint64_t>(opt.max_image_pixels, vc.max_pixels));
        return preprocess_hy4_image(rgb, w, h, vc);
    }

    int32_t image_token() const override {
        return hy4 ? hy4->config().image_token_id : 120120;
    }

    // Exact Hy4.1-flash chat template renderer matching chat_template.jinja bit-for-bit.
    std::string render_chat(const ojson& vars) const override {
        const auto& raw_msgs = vars.at("messages");
        const bool has_tools = vars.contains("tools") && vars["tools"].is_array() && !vars["tools"].empty();
        const bool add_gen = vars.value("add_generation_prompt", true);
        const bool preserved_thinking = vars.contains("preserved_thinking") && vars["preserved_thinking"].is_boolean()
            ? vars["preserved_thinking"].get<bool>()
            : has_tools;
        const bool raw_last_assistant = vars.value("raw_last_assistant", false);
        std::string effort = vars.value("reasoning_effort", std::string("high"));
        if (effort != "no_think" && effort != "high") effort = "high";

        const std::string hy_s = "<\xef\xbd\x9chy_start" + hytk_ + "\xef\xbd\x9c>";
        const std::string hy_m = "<\xef\xbd\x9chy_middle" + hytk_ + "\xef\xbd\x9c>";
        const std::string hy_e = "<\xef\xbd\x9chy_end" + hytk_ + "\xef\xbd\x9c>";
        const std::string rmode = "<\xef\xbd\x9creasoning_mode" + hytk_ + "\xef\xbd\x9c>";
        const std::string th_b = "<think" + hytk_ + ">";
        const std::string th_e = "</think" + hytk_ + ">";
        const std::string tcs_b = "<tool_calls" + hytk_ + ">";
        const std::string tcs_e = "</tool_calls" + hytk_ + ">";
        const std::string tc_b = "<tool_call" + hytk_ + ">";
        const std::string tc_e = "</tool_call" + hytk_ + ">";
        const std::string ak_b = "<arg_key" + hytk_ + ">";
        const std::string ak_e = "</arg_key" + hytk_ + ">";
        const std::string av_b = "<arg_value" + hytk_ + ">";
        const std::string av_e = "</arg_value" + hytk_ + ">";

        // Cluster consecutive tool messages into a single tool turn (matching merge_tool_responses macro)
        struct NormMsg {
            std::string role;
            const ojson* msg = nullptr;
            std::vector<const ojson*> tool_cluster;
        };
        std::vector<NormMsg> normed;
        normed.reserve(raw_msgs.size());
        for (const auto& m : raw_msgs) {
            std::string role = m.value("role", "");
            if (role == "developer") role = "system";
            if (role == "tool") {
                if (!normed.empty() && normed.back().role == "tool") {
                    normed.back().tool_cluster.push_back(&m);
                } else {
                    NormMsg nm;
                    nm.role = "tool";
                    nm.tool_cluster.push_back(&m);
                    normed.push_back(std::move(nm));
                }
            } else {
                NormMsg nm;
                nm.role = std::move(role);
                nm.msg = &m;
                normed.push_back(std::move(nm));
            }
        }

        const bool has_leading_system = !normed.empty() && normed[0].role == "system";
        int last_user_idx = -1;
        for (size_t i = 0; i < normed.size(); ++i) {
            if (normed[i].role == "user") last_user_idx = int(i);
        }

        std::string out;
        if (!has_leading_system) {
            out += hy_s + "system" + hy_m;
            if (has_tools) out += render_hy4_tools_prompt(vars["tools"], hytk_);
            out += rmode + "reasoning_effort:" + effort + hy_e;
        }

        std::vector<std::string> prev_tc_ids;
        bool last_is_assistant = false;

        for (size_t i = 0; i < normed.size(); ++i) {
            const auto& nm = normed[i];
            const bool is_first = (i == 0);
            const bool is_last = (i + 1 == normed.size());

            if (nm.role == "system") {
                out += hy_s + "system" + hy_m;
                const std::string c = nm.msg->contains("content") ? extract_hy4_content((*nm.msg)["content"], hytk_) : "";
                if (is_first) {
                    if (has_tools) {
                        out += render_hy4_tools_prompt(vars["tools"], hytk_);
                        if (!c.empty()) out += "\n\n";
                    }
                    out += c;
                    out += rmode + "reasoning_effort:" + effort;
                } else {
                    out += c;
                }
                out += hy_e;
                prev_tc_ids.clear();
            } else if (nm.role == "user") {
                out += hy_s + "user" + hy_m;
                out += nm.msg->contains("content") ? extract_hy4_content((*nm.msg)["content"], hytk_) : "";
                out += hy_e;
                prev_tc_ids.clear();
            } else if (nm.role == "assistant") {
                const auto& m = *nm.msg;
                const std::string body = m.contains("content") ? extract_hy4_content(m["content"], hytk_) : "";
                std::string rtext;
                if (m.contains("reasoning") && m["reasoning"].is_string() && !m["reasoning"].get<std::string>().empty()) {
                    rtext = m["reasoning"].get<std::string>();
                } else if (m.contains("reasoning_content") && m["reasoning_content"].is_string() &&
                           !m["reasoning_content"].get<std::string>().empty()) {
                    rtext = m["reasoning_content"].get<std::string>();
                }
                const bool emit_think = (effort != "no_think") && (preserved_thinking || int(i) > last_user_idx) && !rtext.empty();
                const std::string content = emit_think ? (th_b + rtext + th_e + body) : (th_b + th_e + body);

                out += hy_s + "assistant" + hy_m;
                const bool has_tc = m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].empty();
                if (has_tc) {
                    prev_tc_ids.clear();
                    bool ids_ok = true;
                    for (const auto& tc : m["tool_calls"]) {
                        std::string tid;
                        if (tc.contains("id") && tc["id"].is_string()) tid = tc["id"].get<std::string>();
                        else if (tc.contains("tool_call_id") && tc["tool_call_id"].is_string()) tid = tc["tool_call_id"].get<std::string>();
                        if (!tid.empty()) prev_tc_ids.push_back(std::move(tid));
                        else ids_ok = false;
                    }
                    if (!ids_ok) prev_tc_ids.clear();

                    out += content + tcs_b;
                    for (const auto& tc : m["tool_calls"]) {
                        const auto& fn = (tc.is_object() && tc.contains("function")) ? tc["function"] : tc;
                        out += tc_b + fn.value("name", "");
                        if (fn.contains("arguments")) {
                            ojson args_obj = fn["arguments"];
                            if (args_obj.is_string()) {
                                auto parsed = ojson::parse(args_obj.get<std::string>(), nullptr, false);
                                if (!parsed.is_discarded()) args_obj = std::move(parsed);
                            }
                            if (args_obj.is_object()) {
                                for (auto it = args_obj.begin(); it != args_obj.end(); ++it) {
                                    out += ak_b + it.key() + ak_e;
                                    const std::string val_str = it.value().is_string()
                                        ? it.value().get<std::string>()
                                        : json_py_dump(it.value());
                                    out += av_b + val_str + av_e;
                                }
                            }
                        }
                        out += tc_e;
                    }
                    out += tcs_e;
                } else {
                    out += (is_last && raw_last_assistant) ? body : content;
                    prev_tc_ids.clear();
                }
                if (!(is_last && raw_last_assistant)) out += hy_e;
                if (is_last) last_is_assistant = true;
            } else if (nm.role == "tool") {
                out += hy_s + "tool" + hy_m;
                std::vector<const ojson*> ordered;
                bool matched = !prev_tc_ids.empty() && prev_tc_ids.size() == nm.tool_cluster.size();
                if (matched) {
                    ordered.reserve(prev_tc_ids.size());
                    for (const auto& want_id : prev_tc_ids) {
                        int hits = 0;
                        const ojson* found = nullptr;
                        for (const auto* tm : nm.tool_cluster) {
                            std::string mid;
                            if (tm->contains("tool_call_id") && (*tm)["tool_call_id"].is_string())
                                mid = (*tm)["tool_call_id"].get<std::string>();
                            else if (tm->contains("id") && (*tm)["id"].is_string())
                                mid = (*tm)["id"].get<std::string>();
                            if (mid == want_id) { ++hits; found = tm; }
                        }
                        if (hits == 1 && found) ordered.push_back(found);
                        else { matched = false; break; }
                    }
                }
                const auto& seq = matched ? ordered : nm.tool_cluster;
                for (const auto* tm : seq) out += render_hy4_tool_response(*tm, hytk_);
                out += hy_e;
                prev_tc_ids.clear();
            } else {
                out += hy_s + nm.role + hy_m;
                out += nm.msg->contains("content") ? extract_hy4_content((*nm.msg)["content"], hytk_) : "";
                out += hy_e;
                prev_tc_ids.clear();
            }
        }

        if (add_gen && !last_is_assistant) {
            if (effort == "no_think") out += hy_s + "assistant" + hy_m + th_b + th_e;
            else                      out += hy_s + "assistant" + hy_m + th_b;
        }
        return out;
    }

    std::vector<int32_t> render_chat_tokens(const ojson& vars,
                                            std::vector<VisionImage>& images,
                                            std::vector<JobImageSpan>& out_spans) const override {
        out_spans.clear();
        auto raw = tok->encode(render_chat(vars), /*parse_special=*/true);
        if (images.empty()) return raw;
        if (!has_vision())
            throw HttpError(400, "Hy4.1-flash server is text-only (start with --vision-pack)");
        const int32_t img_id = image_token();
        std::vector<int32_t> out;
        size_t extra = 0;
        for (const auto& im : images) extra += im.tokens();
        out.reserve(raw.size() + extra);
        size_t idx = 0;
        for (int32_t t : raw) {
            if (t == img_id) {
                if (idx >= images.size())
                    throw HttpError(400, "more image placeholders than images provided");
                const uint32_t ntok = images[idx].tokens();
                out_spans.push_back({uint32_t(out.size()), ntok});
                out.insert(out.end(), ntok, img_id);
                ++idx;
            } else {
                out.push_back(t);
            }
        }
        if (idx != images.size())
            throw HttpError(400, "image count mismatch (" + std::to_string(images.size()) +
                                     " images vs " + std::to_string(idx) + " placeholders)");
        return out;
    }

    void fill_stats(ojson& j) override {
        j["slots"] = {{"total", opt.slots}, {"active", slots_active.load(std::memory_order_relaxed)},
                      {"decoding", slots_decoding.load(std::memory_order_relaxed)},
                      {"prefilling", slots_prefilling.load(std::memory_order_relaxed)},
                      {"queued", queued()},
                      {"kv_used_gib", double(kv_used.load(std::memory_order_relaxed)) / (1ull << 30)},
                      {"kv_budget_gib", double(kv_budget) / (1ull << 30)},
                      {"kv_evictions", kv_evictions.load(std::memory_order_relaxed)},
                      {"device_free_gib", double(device_free_bytes.load(std::memory_order_relaxed)) / double(1ull << 30)},
                      {"device_total_gib", double(device_total_bytes.load(std::memory_order_relaxed)) / double(1ull << 30)}};
        if (hy4) j["engine"] = hy4->engine_summary();
        j["vision"] = has_vision();
        j["vision_encodes"] = vision_encodes_.load(std::memory_order_relaxed);
        j["vision_feature_cache"] = {
            {"entries", vf_entries_.load(std::memory_order_relaxed)},
            {"host_mib", double(vf_used_bytes_.load(std::memory_order_relaxed)) / double(1ull << 20)},
            {"hits", vf_hits_.load(std::memory_order_relaxed)},
            {"misses", vf_misses_.load(std::memory_order_relaxed)}};
        j["drafter"] = use_dfly ? "dfly2.1-b8" : "none";
        const uint64_t off = dfly_offered_.load(std::memory_order_relaxed);
        const uint64_t acc = dfly_accepted_.load(std::memory_order_relaxed);
        if (use_dfly) {
            j["dfly_accept_rate"] = off ? (double(acc) / double(off)) : 0.0;
            j["dfly_drafts_offered"] = off;
            j["dfly_drafts_accepted"] = acc;
        }
        j["prefix_cache"] = {{"host_gib", double(ink_snap_used_bytes.load(std::memory_order_relaxed)) / (1ull << 30)},
                             {"host_budget_gib", double(ink_snap_budget_live.load(std::memory_order_relaxed)) / (1ull << 30)},
                             {"disk_gib", 0.0}, {"spare_pinned_gib", 0.0},
                             {"chunks", 0}, {"snapshots", ink_snap_count.load(std::memory_order_relaxed)},
                             {"hits", ink_snap_hits.load(std::memory_order_relaxed)},
                             {"misses", ink_snap_misses.load(std::memory_order_relaxed)},
                             {"restored_tokens", ink_snap_restored_tokens.load(std::memory_order_relaxed)},
                             {"live_hbm_hits", live_hbm_hits_.load(std::memory_order_relaxed)},
                             {"live_hbm_clones", live_hbm_clones_.load(std::memory_order_relaxed)}};
        j["suffix_draft_hits"] = suffix_draft_hits_.load(std::memory_order_relaxed);
    }

    ojson prefix_budget_response(double requested_gb) override {
        ojson out = {{"ok", true}, {"host_budget_gib", requested_gb}};
        out["host_budget_gib"] = double(ink_snap_budget_live.load(std::memory_order_relaxed)) / (1ull << 30);
        out["host_gib"] = double(ink_snap_used_bytes.load(std::memory_order_relaxed)) / (1ull << 30);
        out["spare_pinned_gib"] = 0.0;
        out["chunks"] = 0;
        out["snapshots"] = ink_snap_count.load(std::memory_order_relaxed);
        return out;
    }

    std::string banner_suffix() const override {
        return std::string(", Hy4.1-flash 220B-A12B PP-2 (2xGaudi2 + Host Engram") +
               (use_dfly ? " + DFly2.1-b8" : "") + (has_vision() ? " + Vision" : "") + ")";
    }

private:
    std::unique_ptr<WeightPack> vision_pack_wp;
    std::unique_ptr<Hy4Flash> hy4;
    std::string hytk_ = ":opensource";
    bool use_dfly = false;
    float dfly_conf_thr = 0.0f;
    uint32_t eff_max_ctx = 32768u;
    uint32_t mix_btok_override = 0u;
    std::atomic<uint64_t> live_hbm_hits_{0};
    std::atomic<uint64_t> live_hbm_clones_{0};
    std::atomic<uint64_t> suffix_draft_hits_{0};
    std::atomic<uint64_t> dfly_offered_{0};
    std::atomic<uint64_t> dfly_accepted_{0};
    std::atomic<uint64_t> vision_encodes_{0};
    std::atomic<uint64_t> vf_hits_{0};
    std::atomic<uint64_t> vf_misses_{0};
    std::atomic<uint64_t> vf_entries_{0};
    std::atomic<uint64_t> vf_used_bytes_{0};
    Hy4VisionFeatCache vf_cache_;

    std::vector<int32_t> live_history;
    std::vector<Hy4MediaKey> live_media;
    std::vector<float> stoch_q_logits_;
    std::vector<double> stoch_q_dense_;
    std::vector<std::pair<int32_t, double>> stoch_res_;

    struct Snap {
        std::vector<int32_t> tokens;
        std::vector<Hy4MediaKey> media;
        uint64_t used = 0, bytes = 0;
        std::vector<float> last_logits;
        std::unique_ptr<uint8_t[], FreeDeleter> buf;
    };
    std::vector<Snap> snaps;
    uint64_t snap_budget = 0, snap_tick = 0;

    // Persistent per-hardware-slot in-HBM metadata (zero PCIe KV swapping!)
    struct HbmSlotMeta {
        bool busy = false;
        uint64_t last_used_tick = 0;
        std::vector<int32_t> history;
        std::vector<Hy4MediaKey> media;
        std::vector<float> last_logits;
        bool snap_pending = false;
    };
    std::vector<HbmSlotMeta> slot_meta;
    uint64_t slot_tick = 0;

    // Concurrent active job bound to a dedicated hardware HBM slot (0..num_slots-1)
    struct ActiveSlot {
        std::shared_ptr<Job> job;
        uint32_t hw_slot = 0;
        GenerationResult r{};
        std::chrono::steady_clock::time_point t0{}, t1{};
        std::mt19937_64 rng;
        std::vector<int32_t> history;
        std::vector<Hy4MediaKey> media;
        size_t at = 0;            // committed tokens on Card 1
        size_t prep_at = 0;       // tokens already queued into Card 0 (pipelined prefill!)
        size_t pf_chunk_target = 0;  // locked optimal PP-2 chunk size from initial remaining prompt length
        int32_t pending_tok = -1;
        bool prefill_done = false;
        bool done_flag = false;
        bool aborted = false;
        std::string err;

        // Per-slot Card-1 DFly2.1 / 16-gram suffix draft state
        bool draft_ready = false;
        bool draft_used_suffix = false;
        uint32_t draft_k = 0;
        std::array<int32_t, 8> draft_cand{};
        Hy4StochDraftOut draft_stoch{};
        std::array<std::vector<std::pair<int32_t, double>>, 7> draft_q_dists;
        double ema_alpha = 0.65;

        // Async 2-MB PP-2 pipeline tracking
        bool verify_in_flight = false;
        bool pf_final_in_flight = false;
        int in_flight_refs = 0;
    };

    struct PendingMb {
        Hy4PreparedMb mb;
        std::vector<std::shared_ptr<ActiveSlot>> slot_ptrs;
    };

    void apply_pending_prefix_budget() {
        uint64_t req = 0;
        {
            std::lock_guard lk(cfg_mu);
            if (!prefix_budget_pending) return;
            req = prefix_budget_req;
        }
        snap_budget = req;
        ink_snap_budget_live.store(req, std::memory_order_relaxed);
        uint64_t held = 0;
        for (const auto& sn : snaps) held += sn.bytes;
        while (held > snap_budget && !snaps.empty()) {
            size_t v = 0;
            for (size_t i = 1; i < snaps.size(); ++i)
                if (snaps[i].used < snaps[v].used) v = i;
            held -= snaps[v].bytes;
            snaps.erase(snaps.begin() + long(v));
        }
        ink_snap_used_bytes.store(held, std::memory_order_relaxed);
        ink_snap_count.store(snaps.size(), std::memory_order_relaxed);
        {
            std::lock_guard lk(cfg_mu);
            prefix_budget_pending = false;
        }
        cfg_cv.notify_all();
    }

    std::vector<Hy4MediaKey> build_job_media_keys(const Job& job) const {
        std::vector<Hy4MediaKey> out;
        const size_t n = std::min(job.images.size(), job.image_spans.size());
        out.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            Hy4MediaKey mk;
            mk.tok_start = job.image_spans[i].tok_start;
            mk.tok_len   = job.image_spans[i].tok_len;
            mk.rows_tok  = job.images[i].rows_tok;
            mk.cols_tok  = job.images[i].cols_tok;
            mk.sha       = sha256_hy4_image(job.images[i]);
            out.push_back(mk);
        }
        return out;
    }

    // Encode any uncached images at or after `prefix_len` on Card 0 (safe between ticks when Card 0 is idle!),
    // then attach all media spans (for exact 3D M-RoPE + vision embedding injection) to `hw_slot`.
    void prepare_slot_vision_media(uint32_t hw_slot, const Job& job,
                                   const std::vector<Hy4MediaKey>& mkeys, size_t prefix_len) {
        if (mkeys.empty()) {
            hy4->clear_slot_media(hw_slot);
            return;
        }
        std::vector<Hy4SlotMediaSpan> spans;
        spans.reserve(mkeys.size());
        for (size_t i = 0; i < mkeys.size(); ++i) {
            Hy4SlotMediaSpan sp;
            sp.tok_start = mkeys[i].tok_start;
            sp.rows_tok  = mkeys[i].rows_tok;
            sp.cols_tok  = mkeys[i].cols_tok;
            if (size_t(sp.tok_start) + size_t(mkeys[i].tok_len) > prefix_len) {
                auto feat = vf_cache_.get(mkeys[i].sha);
                if (feat) {
                    vf_hits_.fetch_add(1, std::memory_order_relaxed);
                } else {
                    vf_misses_.fetch_add(1, std::memory_order_relaxed);
                    auto raw = hy4->encode_image(job.images[i]);
                    vision_encodes_.fetch_add(1, std::memory_order_relaxed);
                    feat = std::make_shared<std::vector<uint16_t>>(std::move(raw));
                    vf_cache_.put(mkeys[i].sha, feat);
                    vf_entries_.store(vf_cache_.entries.size(), std::memory_order_relaxed);
                    vf_used_bytes_.store(vf_cache_.used_bytes, std::memory_order_relaxed);
                }
                sp.emb_bf16 = std::move(feat);
            }
            spans.push_back(std::move(sp));
        }
        hy4->set_slot_media(hw_slot, std::move(spans));
    }

    void save_snap(const std::vector<int32_t>& toks, const std::vector<Hy4MediaKey>& media,
                   size_t n, const std::vector<float>* end_lg, uint32_t hw_slot = 0xFFFFFFFFu) {
        if (snap_budget == 0 || n < 64u) return;
        const uint64_t state_b = hy4->state_bytes(uint32_t(n));
        const uint64_t logits_b = (end_lg && !end_lg->empty()) ? uint64_t(end_lg->size()) * sizeof(float) : 0ull;
        const uint64_t bytes = state_b + logits_b;
        if (bytes > snap_budget) return;

        std::vector<Hy4MediaKey> m_trim;
        for (const auto& mk : media) {
            if (size_t(mk.tok_start) + size_t(mk.tok_len) <= n) m_trim.push_back(mk);
        }

        for (auto& sn : snaps) {
            if (sn.tokens.size() == n && sn.media == m_trim &&
                std::equal(sn.tokens.begin(), sn.tokens.end(), toks.begin())) {
                sn.used = ++snap_tick;
                if (end_lg && !end_lg->empty() && sn.last_logits.empty()) {
                    sn.last_logits = *end_lg;
                    sn.bytes += logits_b;
                    uint64_t held = 0;
                    for (const auto& x : snaps) held += x.bytes;
                    ink_snap_used_bytes.store(held, std::memory_order_relaxed);
                }
                return;
            }
        }

        Snap sn;
        sn.tokens.assign(toks.begin(), toks.begin() + long(n));
        sn.media = std::move(m_trim);
        sn.bytes = bytes;
        sn.used = ++snap_tick;
        sn.buf = alloc_snap_host(state_b);
        if (end_lg && !end_lg->empty()) sn.last_logits = *end_lg;
        if (hw_slot != 0xFFFFFFFFu) hy4->save_slot_state_host(hw_slot, sn.buf.get());
        else                        hy4->save_state_host(sn.buf.get());

        uint64_t held = 0;
        for (const auto& x : snaps) held += x.bytes;
        while (held + bytes > snap_budget && !snaps.empty()) {
            size_t v = 0;
            for (size_t i = 1; i < snaps.size(); ++i)
                if (snaps[i].used < snaps[v].used) v = i;
            held -= snaps[v].bytes;
            snaps.erase(snaps.begin() + long(v));
        }
        snaps.push_back(std::move(sn));
        ink_snap_used_bytes.store(held + bytes, std::memory_order_relaxed);
        ink_snap_count.store(snaps.size(), std::memory_order_relaxed);
    }

    void load_hy4() {
        opt.max_model_len = (opt.max_model_len + 511u) / 512u * 512u;
        const std::string tk_path = opt.model_dir + "/tokenizer.json";
        tok = std::make_unique<Tokenizer>(tk_path);
        hytk_ = (tok->token_id("<think:opensource>") >= 0) ? ":opensource" : "";

        // Load official Hy4.1-flash generation_config.json defaults (temperature=0.9, top_p=1.0, top_k=-1)
        gen_defaults["temperature"] = 0.9;
        gen_defaults["top_p"] = 1.0;
        const std::string gcfg_path = opt.model_dir + "/generation_config.json";
        if (std::filesystem::exists(gcfg_path)) {
            auto gc = ojson::parse(read_file(gcfg_path), nullptr, false);
            if (!gc.is_discarded() && gc.is_object()) {
                for (const char* k : {"temperature", "top_p", "top_k", "min_p"}) {
                    if (gc.contains(k) && gc[k].is_number()) gen_defaults[k] = gc[k];
                }
            }
        }

        target = std::make_unique<WeightPack>(opt.target_pack);
        if (!opt.vision_pack.empty()) {
            vision_pack_wp = std::make_unique<WeightPack>(opt.vision_pack);
        }
        const uint32_t init_cap = std::min<uint32_t>(opt.max_model_len, 266240u);
        hy4 = std::make_unique<Hy4Flash>(*target, opt.max_model_len, init_cap, opt.slots, vision_pack_wp.get());
        eff_max_ctx = (hy4->num_slots() > 1u) ? hy4->capacity() : opt.max_model_len;
        slot_meta.resize(hy4->num_slots());
        eos = {hy4->config().eos_token_id};
        if (const int32_t end_id = tok->token_id("<\xef\xbd\x9chy_end" + hytk_ + "\xef\xbd\x9c>"); end_id >= 0 && end_id != eos[0]) {
            eos.push_back(end_id);
        }

        if (opt.spec_mode == "off") hy4->set_dfly_enabled(false);
        use_dfly = hy4->dfly_enabled() && (opt.spec_mode != "off");
        if (const char* ct = std::getenv("G2E_HY4_DFLY_CONF_THR"); ct && *ct) {
            dfly_conf_thr = std::clamp(float(std::atof(ct)), 0.0f, 0.99f);
        }
        if (const char* mb_env = std::getenv("G2E_HY4_MIX_BTOK"); mb_env && *mb_env) {
            const int v = std::atoi(mb_env);
            if (v >= 64 && v <= 1024) mix_btok_override = uint32_t(v);
        }
        std::fprintf(stderr, "[g2e] hy4_flash engine: %s (spec=%s slots=%u eff_max_ctx=%u)\n",
                     hy4->engine_summary().c_str(), use_dfly ? "dfly2.1-b8" : "off", hy4->num_slots(), eff_max_ctx);

        // Fast 0-Synapse DirectPlan warmup (prefill chunk buckets 64..4096 + T=1/4/8 decode + DFly2.1 + stoch/topk + multi-slot MB)
        const auto w0 = std::chrono::steady_clock::now();
        std::vector<int32_t> warm = tok->encode(render_chat({
            {"messages", ojson::array({{{"role", "user"}, {"content", "Hello"}}})},
            {"add_generation_prompt", true}, {"reasoning_effort", "high"}}), true);
        while (warm.size() < 4096u) warm.push_back(warm[warm.size() % 16]);
        for (size_t wl : {size_t(4096), size_t(2048), size_t(1024), size_t(512), size_t(256), size_t(64)}) {
            if (wl > eff_max_ctx) continue;
            hy4->reset();
            (void)hy4->forward(std::span<const int32_t>(warm.data(), wl), true);
        }
        int32_t one = warm.back();
        (void)hy4->forward_argmax(std::span<const int32_t>(&one, 1));
        if (use_dfly) {
            std::array<float, 7> u0{};
            u0.fill(0.5f);
            auto sdr = hy4->dfly_draft_stoch(one, 1.0f / 0.9f, u0, 0.0f);
            std::array<int32_t, 8> blk{};
            blk[0] = one;
            for (uint32_t i = 0; i < 7u; ++i) blk[i + 1] = sdr.steps[i].tok;
            (void)hy4->verify_block_stoch(blk, 1.0f / 0.9f);
            hy4->commit_verify(1u);
            // Also warm T=4 verify bucket + residual/bonus + certified top-k samplers
            (void)hy4->verify_block_stoch(std::span<const int32_t>(blk.data(), 4u), 1.0f / 0.9f);
            (void)hy4->sample_verify_row_stoch(0u, 1.0f / 0.9f, 0.5f);
            (void)hy4->sample_residual_stoch(0u, 0u, 1.0f / 0.9f, 0.5f, sdr.steps[0].max_lg, 1.0f, 1.0f);
            hy4->commit_verify(1u);
            auto noop_tk = [&](int, const Hy4LogitsTopK&) -> int32_t { return one; };
            (void)hy4->dfly_draft_topk(one, 1.0f / 0.9f, noop_tk, 0.0f);
            (void)hy4->verify_block_topk(blk, 1.0f / 0.9f);
            hy4->commit_verify(1u);
            (void)hy4->verify_block_topk(std::span<const int32_t>(blk.data(), 4u), 1.0f / 0.9f);
            hy4->commit_verify(1u);
        }
        if (hy4->num_slots() > 1u) {
            // Warm packed multi-slot MB buckets (T=8, T=16, T=32, T=256) + head_t16 + sm_verify_stats_t16!
            hy4->reset_slot(0);
            hy4->reset_slot(1);
            hy4->set_active_slot(0); (void)hy4->forward_argmax(std::span<const int32_t>(warm.data(), 16));
            hy4->set_active_slot(1); (void)hy4->forward_argmax(std::span<const int32_t>(warm.data(), 16));
            hy4->set_active_slot(0);
            std::vector<int32_t> v4(warm.begin(), warm.begin() + 4);
            std::vector<int32_t> v8(warm.begin(), warm.begin() + 8);
            std::vector<int32_t> pf240(warm.begin(), warm.begin() + 240);
            const float inv_t2[2] = {1.0f / 0.9f, 1.0f / 0.9f};
            for (const auto& vec : {v4, v8}) {
                auto mb = hy4->prepare_microbatch(0, {{0u, vec, 0, 0, true, false}, {1u, vec, 0, 0, true, false}},
                                                  Hy4MbHeadMode::StochStats, inv_t2);
                hy4->run_microbatch_card0(mb);
                (void)hy4->run_microbatch_card1(mb);
                hy4->commit_verify_slot_c1(0, 1u);
                hy4->commit_verify_slot_c1(1, 1u);
            }
            {
                auto mb = hy4->prepare_microbatch(0, {{0u, v8, 0, 0, true, false}, {1u, pf240, 0, 0, false, true}},
                                                  Hy4MbHeadMode::StochStats, inv_t2);
                hy4->run_microbatch_card0(mb);
                (void)hy4->run_microbatch_card1(mb);
                hy4->commit_verify_slot_c1(0, 1u);
            }
            if (hy4->num_slots() >= 4u) {
                hy4->reset_slot(2); hy4->reset_slot(3);
                hy4->set_active_slot(2); (void)hy4->forward_argmax(std::span<const int32_t>(warm.data(), 16));
                hy4->set_active_slot(3); (void)hy4->forward_argmax(std::span<const int32_t>(warm.data(), 16));
                hy4->set_active_slot(0);
                const float inv_t4[4] = {1.0f / 0.9f, 1.0f / 0.9f, 1.0f / 0.9f, 1.0f / 0.9f};
                auto mb = hy4->prepare_microbatch(0, {
                    {0u, v8, 0, 0, true, false}, {1u, v8, 0, 0, true, false},
                    {2u, v8, 0, 0, true, false}, {3u, v8, 0, 0, true, false}},
                    Hy4MbHeadMode::StochStats, inv_t4);
                hy4->run_microbatch_card0(mb);
                (void)hy4->run_microbatch_card1(mb);
                for (uint32_t s = 0; s < 4u; ++s) { hy4->commit_verify_slot_c1(s, 1u); hy4->reset_slot(s); }
            } else {
                hy4->reset_slot(0); hy4->reset_slot(1);
            }
        }
        {
            hy4->reset();
            (void)hy4->forward(std::span<const int32_t>(warm.data(), 16), false);
            std::vector<uint8_t> sw(hy4->state_bytes(16));
            hy4->save_state_host(sw.data());
            hy4->load_state_host(sw.data(), 16);
        }
        hy4->reset();
        const double warm_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
        std::fprintf(stderr, "[g2e] hy4_flash warmup done in %.1f s\n", warm_s);

        if (const char* pgb = std::getenv("G2E_PREFIX_CACHE_GB"); pgb && *pgb) {
            snap_budget = uint64_t(std::clamp(std::atof(pgb), 0.0, 512.0) * double(1ull << 30));
        } else {
            snap_budget = 32ull << 30;
        }
        ink_snap_budget_live.store(snap_budget, std::memory_order_relaxed);
        kv_budget = hy4->state_bytes(eff_max_ctx) * uint64_t(hy4->num_slots());
        kv_used.store(hy4->state_bytes(hy4->capacity()) * uint64_t(hy4->num_slots()), std::memory_order_relaxed);
        device_total_bytes.store(192ull << 30, std::memory_order_relaxed);

        sched_thread = std::thread([this] { scheduler_loop(); });
    }

    bool emit_tok(Job& job, GenerationResult& r, int32_t tok_id) {
        const auto& sp = job.sp;
        bool is_stop = false;
        if (!sp.ignore_eos) {
            for (int32_t e : eos) if (tok_id == e) { is_stop = true; r.stop_token = tok_id; break; }
            for (int32_t e : sp.stop_token_ids) if (tok_id == e) { is_stop = true; r.stop_token = tok_id; break; }
        }
        if (is_stop) {
            r.finish = "stop";
            return false;
        }
        r.tokens.push_back(tok_id);
        live_decode_tokens.fetch_add(1, std::memory_order_relaxed);
        bool cancelled = false;
        {
            std::lock_guard lk(job.mu);
            job.tokens.push_back(tok_id);
            cancelled = job.cancel;
        }
        job.cv.notify_one();
        if (cancelled) { r.finish = "abort"; return false; }
        if (r.tokens.size() >= sp.max_tokens) { r.finish = "length"; return false; }
        return true;
    }

    // Shared 100% lossless certified Top-K target distribution builder (used by both C=1 solo and C=2..8 multi-slot!)
    std::vector<std::pair<int32_t, double>> build_certified_dist(
        const Hy4LogitsTopK& tk, const SamplingParams& sp, float inv_t,
        const std::function<std::vector<float>()>& fallback_fn) const {
        const size_t V = hy4->config().vocab;
        std::vector<std::pair<float, int32_t>> items;
        items.reserve(tk.vals.size());
        const float mb = tk.max_m5;
        for (size_t j = 0; j < tk.vals.size(); ++j) {
            if (tk.vals[j] > mb) items.push_back({tk.vals[j], tk.idxs[j]});
        }
        auto cmp = [](const auto& a, const auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        };
        std::sort(items.begin(), items.end(), cmp);

        const float mx = tk.max_m1;
        if (sp.top_k > 0) {
            const size_t K = size_t(sp.top_k);
            if (items.size() < K) {
                auto full = fallback_fn();
                return build_target_dist(full.data(), V, sp);
            }
            std::vector<std::pair<float, int32_t>> c;
            c.reserve(K);
            for (size_t j = 0; j < K; ++j) {
                const float z = (items[j].first - mx) * inv_t;
                if (z > -30.0f) c.push_back({z, items[j].second});
                else break;
            }
            if (c.empty()) return {{items[0].second, 1.0}};
            double sum = 0.0;
            std::vector<double> pr(c.size());
            for (size_t j = 0; j < c.size(); ++j) sum += pr[j] = std::exp(double(c[j].first));
            size_t n = c.size();
            if (sp.top_p < 1.0f) {
                double acc = 0.0;
                for (size_t j = 0; j < c.size(); ++j) {
                    acc += pr[j] / sum;
                    if (acc >= double(sp.top_p)) { n = j + 1; break; }
                }
            }
            if (sp.min_p > 0.0f) {
                const double thr = double(sp.min_p) * pr[0];
                size_t m = 0;
                while (m < n && pr[m] >= thr) ++m;
                n = std::max<size_t>(m, 1u);
            }
            double tot = 0.0;
            for (size_t j = 0; j < n; ++j) tot += pr[j];
            std::vector<std::pair<int32_t, double>> dist;
            dist.reserve(n);
            const double inv_tot = 1.0 / tot;
            for (size_t j = 0; j < n; ++j) dist.push_back({c[j].second, pr[j] * inv_tot});
            return dist;
        }

        const double Z_full = double(tk.Z);
        if (items.empty() || !(Z_full > 0.0)) {
            auto full = fallback_fn();
            return build_target_dist(full.data(), V, sp);
        }
        std::vector<double> pr;
        pr.reserve(items.size());
        for (size_t j = 0; j < items.size(); ++j) {
            const float z = (items[j].first - mx) * inv_t;
            if (z <= -30.0f) break;
            pr.push_back(std::exp(double(z)));
        }
        if (pr.empty()) return {{items[0].second, 1.0}};

        size_t n = pr.size();
        bool certified = false;
        if (sp.top_p < 1.0f) {
            double acc = 0.0;
            for (size_t j = 0; j < pr.size(); ++j) {
                acc += pr[j] / Z_full;
                if (acc >= double(sp.top_p)) { n = j + 1; certified = true; break; }
            }
        } else if (sp.min_p > 0.0f) {
            const double cut_z = double((mb - mx) * inv_t);
            if (cut_z <= -30.0 || std::exp(cut_z) < double(sp.min_p)) certified = true;
        }
        if (!certified) {
            auto full = fallback_fn();
            return build_target_dist(full.data(), V, sp);
        }
        if (sp.min_p > 0.0f) {
            const double thr = double(sp.min_p) * pr[0];
            size_t m = 0;
            while (m < n && pr[m] >= thr) ++m;
            n = std::max<size_t>(m, 1u);
        }
        double tot = 0.0;
        for (size_t j = 0; j < n; ++j) tot += pr[j];
        std::vector<std::pair<int32_t, double>> dist;
        dist.reserve(n);
        const double inv_tot = 1.0 / tot;
        for (size_t j = 0; j < n; ++j) dist.push_back({items[j].second, pr[j] * inv_tot});
        return dist;
    }

    // 0.005 ms Host 16-gram exact suffix drafter (bypasses Card-1 DFly2.1 on repetitive code/JSON/tool greedy decode!)
    static uint32_t draft_suffix_16gram(const std::vector<int32_t>& hist, int32_t pending_tok,
                                        uint32_t max_k, std::array<int32_t, 8>& out_cand) {
        const size_t N = hist.size();
        if (N < 16u || max_k < 4u) return 0u;
        const size_t scan_lo = (N > 2048u) ? (N - 2048u) : 4u;
        size_t best_pos = 0;
        size_t best_len = 0;
        for (size_t i = N - 1u; i > scan_lo; --i) {
            if (hist[i] != pending_tok) continue;
            if (i + 1u >= N) continue;
            size_t mlen = 1u;
            const size_t lim = std::min<size_t>({size_t(16u), i, N - 1u});
            while (mlen < lim && hist[i - mlen] == hist[N - mlen]) ++mlen;
            if (mlen >= 4u && mlen > best_len) {
                best_len = mlen;
                best_pos = i;
                if (best_len >= 12u) break;
            }
        }
        if (best_len < 4u) return 0u;
        const uint32_t k = uint32_t(std::min<size_t>(max_k, N - 1u - best_pos));
        if (k < 4u) return 0u;
        out_cand[0] = pending_tok;
        for (uint32_t j = 0; j < k; ++j) out_cand[1u + j] = hist[best_pos + 1u + j];
        return k;
    }

    // Adaptive speculation depth K*(B_mb, ema_alpha, is_mixed):
    //   Mixed P+D -> always K=7 (free MoE ride on prefill's 512E loads!)
    //   Pure decode -> B_mb=1: K=7; B_mb=2: K=7 if alpha>=0.40 else 3; B_mb>=3: K=7/3/0 by alpha.
    uint32_t choose_adaptive_k(uint32_t B_mb, double ema_alpha, bool is_mixed) const {
        if (!use_dfly) return 0u;
        if (is_mixed || B_mb <= 1u) return 7u;
        if (B_mb == 2u) return (ema_alpha >= 0.40) ? 7u : 3u;
        if (ema_alpha >= 0.50) return 7u;
        if (ema_alpha >= 0.25) return 3u;
        return 0u;
    }

    // Run ONE decode round (either Card-1 DFly2.1 + PP-2 verify_block or standard T=1 decode).
    // Returns false when the job finishes (EOS, length, cancel, or eff_max_ctx).
    bool step_decode_round(Job& job, GenerationResult& r, std::mt19937_64& rng,
                           std::vector<int32_t>& hist, int32_t& pending_tok) {
        const uint32_t spos = hy4->position();
        if (spos + 1u >= eff_max_ctx) { r.finish = "length"; return false; }
        const uint32_t rem_ctx = eff_max_ctx - spos - 1u;
        const uint32_t rem_tok = (job.sp.max_tokens > r.tokens.size())
            ? uint32_t(job.sp.max_tokens - r.tokens.size()) : 0u;
        const bool can_dfly = use_dfly && (rem_ctx >= 8u) && (rem_tok >= 2u);
        const int32_t in_tok = pending_tok;
        const size_t V = hy4->config().vocab;

        if (can_dfly && job.sp.greedy()) {
            uint32_t k_use = 7u;
            const auto dr = hy4->dfly_draft(in_tok, 0xFFFFFFFFu, nullptr, nullptr, {}, dfly_conf_thr, &k_use);
            if (k_use == 0u) {
                const int32_t nt = hy4->forward_argmax(std::span<const int32_t>(&in_tok, 1));
                hist.push_back(in_tok);
                pending_tok = nt;
                r.rounds++;
                live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                return emit_tok(job, r, nt);
            }
            std::array<int32_t, 8> cand{};
            cand[0] = in_tok;
            for (uint32_t i = 0; i < k_use; ++i) cand[1 + i] = dr[i];
            const auto ver = hy4->verify_block(std::span<const int32_t>(cand.data(), 1u + k_use), /*want_logits=*/false);
            uint32_t n_acc = 0;
            std::vector<int32_t> emitted;
            emitted.reserve(1u + k_use);
            while (n_acc < k_use && ver.argmax[n_acc] == dr[n_acc]) {
                emitted.push_back(dr[n_acc]);
                ++n_acc;
            }
            emitted.push_back(ver.argmax[n_acc]);
            hy4->commit_verify(n_acc + 1u);

            hist.push_back(in_tok);
            for (size_t i = 0; i + 1 < emitted.size(); ++i) hist.push_back(emitted[i]);
            pending_tok = emitted.back();
            r.rounds++;
            r.drafts_offered += k_use;
            r.drafts_accepted += n_acc;
            dfly_offered_.fetch_add(k_use, std::memory_order_relaxed);
            dfly_accepted_.fetch_add(n_acc, std::memory_order_relaxed);
            live_decode_rounds.fetch_add(1, std::memory_order_relaxed);

            for (int32_t tok_id : emitted) {
                if (!emit_tok(job, r, tok_id)) return false;
            }
            return true;
        }

        if (can_dfly) {
            // Exact stochastic rejection sampling: 100% lossless target distribution!
            const bool full_vocab_fast = (job.sp.top_k <= 0 && job.sp.top_p >= 1.0f && job.sp.min_p <= 0.0f);
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            const float inv_t = 1.0f / job.sp.temperature;

            if (full_vocab_fast) {
                // ULTRA-FAST 0-LOGIT-D2H ON-DEVICE EXACT SOFTMAX DFly2.1 (<1 KiB D2H vs 7.24 MiB, 0 CPU exp()!)
                std::array<float, 7> u_draws{};
                for (int i = 0; i < 7; ++i) u_draws[size_t(i)] = float(u01(rng));
                const auto sdr = hy4->dfly_draft_stoch(in_tok, inv_t, u_draws, dfly_conf_thr);
                const uint32_t k_use = sdr.k;
                if (k_use == 0u) {
                    const auto lg = hy4->forward(std::span<const int32_t>(&in_tok, 1), true);
                    const int32_t nt = sample_logits(lg, job.sp, rng);
                    hist.push_back(in_tok);
                    pending_tok = nt;
                    r.rounds++;
                    live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                    return emit_tok(job, r, nt);
                }
                std::array<int32_t, 8> cand{};
                cand[0] = in_tok;
                for (uint32_t i = 0; i < k_use; ++i) cand[1 + i] = sdr.steps[i].tok;
                const auto sver = hy4->verify_block_stoch(std::span<const int32_t>(cand.data(), 1u + k_use), inv_t);

                std::vector<int32_t> emitted;
                emitted.reserve(1u + k_use);
                uint32_t n_acc = 0;

                for (uint32_t i = 0; i < k_use; ++i) {
                    const double Z_p  = double(sver.Z[i]);
                    const double mp   = double(sver.max_lg[i]);
                    const double lp_d = double(sver.tok_lg[i]);
                    const double Z_q  = double(sdr.steps[i].Z);
                    const double mq   = double(sdr.steps[i].max_lg);
                    const double lq_d = double(sdr.steps[i].tok_lg);
                    const int32_t dtok = sdr.steps[i].tok;

                    const double dp = (lp_d - mp) * double(inv_t);
                    const double dq = (lq_d - mq) * double(inv_t);
                    const double p_d = (Z_p > 0.0) ? ((dp > -30.0) ? std::exp(std::min(0.0, dp)) / Z_p : 0.0)
                                                   : ((dtok == sver.argmax[i]) ? 1.0 : 0.0);
                    const double q_d = (Z_q > 0.0) ? ((dq > -30.0) ? std::exp(std::min(0.0, dq)) / Z_q : 0.0)
                                                   : 1.0;
                    const double acc_prob = (q_d > 0.0) ? std::min(1.0, p_d / q_d) : 0.0;
                    if (u01(rng) < acc_prob) {
                        emitted.push_back(dtok);
                        ++n_acc;
                    } else {
                        const float inv_zp = (Z_p > 0.0) ? float(1.0 / Z_p) : 0.0f;
                        const float inv_zq = (Z_q > 0.0) ? float(1.0 / Z_q) : 0.0f;
                        const int32_t picked = (inv_zp > 0.0f && inv_zq > 0.0f)
                            ? hy4->sample_residual_stoch(i, i, inv_t, float(u01(rng)), sdr.steps[i].max_lg, inv_zp, inv_zq)
                            : hy4->sample_verify_row_stoch(i, inv_t, float(u01(rng)));
                        emitted.push_back(picked);
                        break;
                    }
                }
                if (n_acc == k_use) {
                    emitted.push_back(hy4->sample_verify_row_stoch(k_use, inv_t, float(u01(rng))));
                }
                hy4->commit_verify(n_acc + 1u);

                hist.push_back(in_tok);
                for (size_t i = 0; i + 1 < emitted.size(); ++i) hist.push_back(emitted[i]);
                pending_tok = emitted.back();
                r.rounds++;
                r.drafts_offered += k_use;
                r.drafts_accepted += n_acc;
                dfly_offered_.fetch_add(k_use, std::memory_order_relaxed);
                dfly_accepted_.fetch_add(n_acc, std::memory_order_relaxed);
                live_decode_rounds.fetch_add(1, std::memory_order_relaxed);

                for (int32_t tok_id : emitted) {
                    if (!emit_tok(job, r, tok_id)) return false;
                }
                return true;
            }

            // Certified on-device Top-K fast path for top_p < 1.0 / top_k > 0 / min_p > 0 (40-70x less D2H, 100% lossless!)
            auto build_certified = [&](const Hy4LogitsTopK& tk,
                                       const std::function<std::vector<float>()>& fallback_fn)
                -> std::vector<std::pair<int32_t, double>> {
                const auto& sp = job.sp;
                std::vector<std::pair<float, int32_t>> items;
                items.reserve(tk.vals.size());
                const float mb = tk.max_m5;
                for (size_t j = 0; j < tk.vals.size(); ++j) {
                    if (tk.vals[j] > mb) items.push_back({tk.vals[j], tk.idxs[j]});
                }
                auto cmp = [](const auto& a, const auto& b) {
                    return a.first > b.first || (a.first == b.first && a.second < b.second);
                };
                std::sort(items.begin(), items.end(), cmp);

                const float mx = tk.max_m1;
                if (sp.top_k > 0) {
                    const size_t K = size_t(sp.top_k);
                    if (items.size() < K) {
                        auto full = fallback_fn();
                        return build_target_dist(full.data(), V, sp);
                    }
                    std::vector<std::pair<float, int32_t>> c;
                    c.reserve(K);
                    for (size_t j = 0; j < K; ++j) {
                        const float z = (items[j].first - mx) * inv_t;
                        if (z > -30.0f) c.push_back({z, items[j].second});
                        else break;
                    }
                    if (c.empty()) return {{items[0].second, 1.0}};
                    double sum = 0.0;
                    std::vector<double> pr(c.size());
                    for (size_t j = 0; j < c.size(); ++j) sum += pr[j] = std::exp(double(c[j].first));
                    size_t n = c.size();
                    if (sp.top_p < 1.0f) {
                        double acc = 0.0;
                        for (size_t j = 0; j < c.size(); ++j) {
                            acc += pr[j] / sum;
                            if (acc >= double(sp.top_p)) { n = j + 1; break; }
                        }
                    }
                    if (sp.min_p > 0.0f) {
                        const double thr = double(sp.min_p) * pr[0];
                        size_t m = 0;
                        while (m < n && pr[m] >= thr) ++m;
                        n = std::max<size_t>(m, 1u);
                    }
                    double tot = 0.0;
                    for (size_t j = 0; j < n; ++j) tot += pr[j];
                    std::vector<std::pair<int32_t, double>> dist;
                    dist.reserve(n);
                    const double inv_tot = 1.0 / tot;
                    for (size_t j = 0; j < n; ++j) dist.push_back({c[j].second, pr[j] * inv_tot});
                    return dist;
                }

                // top_k <= 0: use exact on-device full-vocab Z to certify top_p / min_p!
                const double Z_full = double(tk.Z);
                if (items.empty() || !(Z_full > 0.0)) {
                    auto full = fallback_fn();
                    return build_target_dist(full.data(), V, sp);
                }
                std::vector<double> pr;
                pr.reserve(items.size());
                for (size_t j = 0; j < items.size(); ++j) {
                    const float z = (items[j].first - mx) * inv_t;
                    if (z <= -30.0f) break;
                    pr.push_back(std::exp(double(z)));
                }
                if (pr.empty()) return {{items[0].second, 1.0}};

                size_t n = pr.size();
                bool certified = false;
                if (sp.top_p < 1.0f) {
                    double acc = 0.0;
                    for (size_t j = 0; j < pr.size(); ++j) {
                        acc += pr[j] / Z_full;
                        if (acc >= double(sp.top_p)) { n = j + 1; certified = true; break; }
                    }
                } else if (sp.min_p > 0.0f) {
                    const double cut_z = double((mb - mx) * inv_t);
                    if (cut_z <= -30.0 || std::exp(cut_z) < double(sp.min_p)) certified = true;
                }
                if (!certified) {
                    auto full = fallback_fn();
                    return build_target_dist(full.data(), V, sp);
                }
                if (sp.min_p > 0.0f) {
                    const double thr = double(sp.min_p) * pr[0];
                    size_t m = 0;
                    while (m < n && pr[m] >= thr) ++m;
                    n = std::max<size_t>(m, 1u);
                }
                double tot = 0.0;
                for (size_t j = 0; j < n; ++j) tot += pr[j];
                std::vector<std::pair<int32_t, double>> dist;
                dist.reserve(n);
                const double inv_tot = 1.0 / tot;
                for (size_t j = 0; j < n; ++j) dist.push_back({items[j].second, pr[j] * inv_tot});
                return dist;
            };

            std::array<std::vector<std::pair<int32_t, double>>, 7> q_dists;
            auto sample_step_tk = [&](int step, const Hy4LogitsTopK& tk) -> int32_t {
                q_dists[size_t(step)] = build_certified(tk, [&]() { return hy4->download_dfly_logits_step(uint32_t(step)); });
                return draw_dist(q_dists[size_t(step)], rng);
            };
            uint32_t k_use = 7u;
            const auto dr = hy4->dfly_draft_topk(in_tok, inv_t, sample_step_tk, dfly_conf_thr, &k_use);
            if (k_use == 0u) {
                const auto lg = hy4->forward(std::span<const int32_t>(&in_tok, 1), true);
                const int32_t nt = sample_logits(lg, job.sp, rng);
                hist.push_back(in_tok);
                pending_tok = nt;
                r.rounds++;
                live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
                return emit_tok(job, r, nt);
            }
            std::array<int32_t, 8> cand{};
            cand[0] = in_tok;
            for (uint32_t i = 0; i < k_use; ++i) cand[1 + i] = dr[i];
            const auto ver_tk = hy4->verify_block_topk(std::span<const int32_t>(cand.data(), 1u + k_use), inv_t);

            std::vector<int32_t> emitted;
            emitted.reserve(1u + k_use);
            uint32_t n_acc = 0;

            {
                if (stoch_q_dense_.size() < V) stoch_q_dense_.assign(V, 0.0);
                for (uint32_t i = 0; i < k_use; ++i) {
                    const auto p_dist = build_certified(ver_tk[i], [&]() { return hy4->download_verify_logits_row(i); });
                    const auto& q_dist = q_dists[i];
                    double p_d = 0.0, q_d = 0.0;
                    for (const auto& [tid, prob] : p_dist) if (tid == dr[i]) { p_d = prob; break; }
                    for (const auto& [tid, prob] : q_dist) if (tid == dr[i]) { q_d = prob; break; }
                    const double acc_prob = (q_d > 0.0) ? std::min(1.0, p_d / q_d) : 0.0;
                    if (u01(rng) < acc_prob) {
                        emitted.push_back(dr[i]);
                        ++n_acc;
                    } else {
                        for (const auto& [qtid, qprob] : q_dist)
                            if (qtid >= 0 && size_t(qtid) < V) stoch_q_dense_[size_t(qtid)] = qprob;
                        stoch_res_.clear();
                        double rsum = 0.0;
                        for (const auto& [tid, prob] : p_dist) {
                            const double q_v = (tid >= 0 && size_t(tid) < V) ? stoch_q_dense_[size_t(tid)] : 0.0;
                            const double diff = prob - q_v;
                            if (diff > 0.0) { stoch_res_.push_back({tid, diff}); rsum += diff; }
                        }
                        for (const auto& [qtid, _] : q_dist)
                            if (qtid >= 0 && size_t(qtid) < V) stoch_q_dense_[size_t(qtid)] = 0.0;
                        if (rsum > 1e-12 && !stoch_res_.empty()) {
                            double rem = u01(rng) * rsum;
                            int32_t picked = stoch_res_.back().first;
                            for (const auto& [tid, dv] : stoch_res_) {
                                rem -= dv;
                                if (rem <= 0.0) { picked = tid; break; }
                            }
                            emitted.push_back(picked);
                        } else {
                            emitted.push_back(draw_dist(p_dist, rng));
                        }
                        break;
                    }
                }
                if (n_acc == k_use) {
                    const auto bdist = build_certified(ver_tk[k_use], [&]() { return hy4->download_verify_logits_row(k_use); });
                    emitted.push_back(draw_dist(bdist, rng));
                }
            }
            hy4->commit_verify(n_acc + 1u);

            hist.push_back(in_tok);
            for (size_t i = 0; i + 1 < emitted.size(); ++i) hist.push_back(emitted[i]);
            pending_tok = emitted.back();
            r.rounds++;
            r.drafts_offered += k_use;
            r.drafts_accepted += n_acc;
            dfly_offered_.fetch_add(k_use, std::memory_order_relaxed);
            dfly_accepted_.fetch_add(n_acc, std::memory_order_relaxed);
            live_decode_rounds.fetch_add(1, std::memory_order_relaxed);

            for (int32_t tok_id : emitted) {
                if (!emit_tok(job, r, tok_id)) return false;
            }
            return true;
        }

        // Standard T=1 decode fallback
        int32_t next_tok = -1;
        if (job.sp.greedy()) {
            next_tok = hy4->forward_argmax(std::span<const int32_t>(&in_tok, 1));
        } else {
            const auto lg = hy4->forward(std::span<const int32_t>(&in_tok, 1), true);
            next_tok = sample_logits(lg, job.sp, rng);
        }
        hist.push_back(in_tok);
        pending_tok = next_tok;
        r.rounds++;
        live_decode_rounds.fetch_add(1, std::memory_order_relaxed);
        return emit_tok(job, r, next_tok);
    }

    // Prepare slot from prefix cache (live HBM or Host RAM snapshot, SHA-256 multimodal safe!)
    bool attach_prefix(const std::vector<int32_t>& pr, const std::vector<Hy4MediaKey>& job_media,
                       const SamplingParams& sp, std::mt19937_64& rng,
                       GenerationResult& r, std::vector<int32_t>& hist, size_t& at, int32_t& pending_tok) {
        size_t live_len = 0;
        if (snap_budget > 0 && !live_history.empty() && live_history.size() < pr.size() &&
            size_t(hy4->position()) == live_history.size() &&
            hy4_mm_lcp_len(live_history, live_media, pr, job_media) == live_history.size()) {
            live_len = live_history.size();
        }
        size_t best_snap = SIZE_MAX, best_len = 0;
        if (snap_budget > 0) {
            for (size_t i = 0; i < snaps.size(); ++i) {
                const size_t L = snaps[i].tokens.size();
                if (L > pr.size() || L <= best_len) continue;
                if (L == pr.size() && snaps[i].last_logits.empty()) continue;
                if (hy4_mm_lcp_len(snaps[i].tokens, snaps[i].media, pr, job_media) != L) continue;
                best_snap = i;
                best_len = L;
            }
        }
        if (snap_budget > 0 && live_len > 0 && live_len >= best_len) {
            at = live_len;
            r.reused_tokens = uint32_t(live_len);
            hist = live_history;
            ink_snap_hits.fetch_add(1, std::memory_order_relaxed);
            ink_snap_restored_tokens.fetch_add(live_len, std::memory_order_relaxed);
            live_hbm_hits_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        if (best_snap != SIZE_MAX) {
            auto& sn = snaps[best_snap];
            sn.used = ++snap_tick;
            hy4->load_state_host(sn.buf.get(), uint32_t(best_len));
            at = best_len;
            r.reused_tokens = uint32_t(best_len);
            hist.assign(pr.begin(), pr.begin() + long(best_len));
            live_history = hist;
            live_media = sn.media;
            ink_snap_hits.fetch_add(1, std::memory_order_relaxed);
            ink_snap_restored_tokens.fetch_add(best_len, std::memory_order_relaxed);
            if (best_len == pr.size()) {
                pending_tok = sample_logits(sn.last_logits, sp, rng);
                return true;
            }
            return false;
        }
        hy4->reset();
        hist.clear();
        live_history.clear();
        live_media.clear();
        if (snap_budget > 0) ink_snap_misses.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    void run_single_job(const std::shared_ptr<Job>& job) {
        using clk = std::chrono::steady_clock;
        GenerationResult r{};
        r.prompt_tokens = uint32_t(job->prompt.size());
        const auto t0 = clk::now();
        std::chrono::steady_clock::time_point t1{};
        std::mt19937_64 rng(job->sp.seed >= 0
            ? uint64_t(job->sp.seed)
            : uint64_t(t0.time_since_epoch().count() ^ 0x9e3779b97f4a7c15ull));

        std::string err;
        try {
            const auto& pr = job->prompt;
            if (pr.empty()) throw std::runtime_error("empty prompt");
            if (pr.size() >= opt.max_model_len)
                throw std::runtime_error("prompt length exceeds max_model_len");

            slots_active.store(1, std::memory_order_relaxed);
            slots_prefilling.store(1, std::memory_order_relaxed);
            slots_decoding.store(0, std::memory_order_relaxed);

            size_t at = 0;
            int32_t pending_tok = -1;
            std::vector<int32_t> hist;
            const auto job_media = build_job_media_keys(*job);
            const bool exact_hit = attach_prefix(pr, job_media, job->sp, rng, r, hist, at, pending_tok);
            prepare_slot_vision_media(hy4->active_slot(), *job, job_media, at);

            if (!exact_hit) {
                std::vector<float> lg;
                while (at < pr.size()) {
                    const size_t n = std::min<size_t>(pr.size() - at, 131072u);
                    const bool last = (at + n == pr.size());
                    lg = hy4->forward(std::span<const int32_t>(pr.data() + at, n), last);
                    hist.insert(hist.end(), pr.begin() + long(at), pr.begin() + long(at + n));
                    at += n;
                    live_prefill_tokens.fetch_add(n, std::memory_order_relaxed);
                    bool cancelled = false;
                    { std::lock_guard lk(job->mu); cancelled = job->cancel; }
                    if (cancelled && !last) { r.finish = "abort"; break; }
                }
                if (r.finish == "abort") {
                    hy4->reset();
                    hist.clear();
                    live_history.clear();
                    live_media.clear();
                } else {
                    hy4->drop_slot_media_embeddings(hy4->active_slot());
                    live_history = hist;
                    live_media = job_media;
                    // Never block TTFT with synchronous HBM->Host snapshot dump; full turn snapshot runs AFTER job->done!
                    pending_tok = sample_logits(lg, job->sp, rng);
                }
            } else {
                hy4->drop_slot_media_embeddings(hy4->active_slot());
                live_media = job_media;
            }

            kv_used.store(hy4->state_bytes(hy4->capacity()), std::memory_order_relaxed);

            if (r.finish != "abort") {
                t1 = clk::now();
                r.prompt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                slots_prefilling.store(0, std::memory_order_relaxed);
                slots_decoding.store(1, std::memory_order_relaxed);

                bool cont = emit_tok(*job, r, pending_tok);
                while (cont && !shutting_down.load(std::memory_order_relaxed)) {
                    cont = step_decode_round(*job, r, rng, hist, pending_tok);
                }
                live_history = std::move(hist);
            }
        } catch (const std::exception& e) {
            err = e.what();
            std::fprintf(stderr, "[g2e] hy4_flash job error: %s\n", err.c_str());
            try { hy4->reset(); } catch (...) {}
            live_history.clear();
            live_media.clear();
        }

        const auto now = clk::now();
        if (t1.time_since_epoch().count() > 0)
            r.decode_ms = std::chrono::duration<double, std::milli>(now - t1).count();
        const bool want_turn_snap = err.empty() && r.finish != "abort" && snap_budget > 0 &&
                                    !live_history.empty() && size_t(hy4->position()) == live_history.size();
        {
            std::lock_guard lk(job->mu);
            job->gen = std::move(r);
            job->error = err;
            job->done = true;
        }
        job->cv.notify_one();

        slots_active.store(0, std::memory_order_relaxed);
        slots_prefilling.store(0, std::memory_order_relaxed);
        slots_decoding.store(0, std::memory_order_relaxed);

        if (want_turn_snap && queued() == 0 && live_history.size() <= 65536u) {
            try { save_snap(live_history, live_media, live_history.size(), nullptr); }
            catch (const std::exception& e) {
                std::fprintf(stderr, "[g2e] hy4_flash turn snapshot error: %s\n", e.what());
            }
        }
    }

    // Card-1-local DFly2.1 / 16-gram suffix drafting for one multi-slot ActiveSlot (safe during Card 0 parallel run!).
    void draft_slot_on_c1(ActiveSlot& sl, uint32_t k_target) {
        const uint32_t spos = hy4->slot_position(sl.hw_slot);
        sl.draft_cand[0] = sl.pending_tok;
        sl.draft_used_suffix = false;
        if (spos + 1u >= eff_max_ctx) {
            sl.draft_k = 0u;
            sl.draft_ready = true;
            return;
        }
        const uint32_t rem_ctx = eff_max_ctx - spos - 1u;
        const uint32_t rem_tok = (sl.job->sp.max_tokens > sl.r.tokens.size())
            ? uint32_t(sl.job->sp.max_tokens - sl.r.tokens.size()) : 0u;
        const uint32_t k_max = (use_dfly && k_target > 0u && rem_ctx >= 2u && rem_tok >= 2u)
            ? std::min<uint32_t>({k_target, 7u, rem_ctx - 1u, rem_tok - 1u}) : 0u;
        if (k_max == 0u) {
            sl.draft_k = 0u;
            sl.draft_ready = true;
            return;
        }

        const auto& sp = sl.job->sp;
        if (sp.greedy()) {
            const uint32_t sk = draft_suffix_16gram(sl.history, sl.pending_tok, k_max, sl.draft_cand);
            if (sk >= 4u) {
                sl.draft_k = sk;
                sl.draft_used_suffix = true;
                sl.draft_ready = true;
                suffix_draft_hits_.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            uint32_t k_use = k_max;
            const auto dr = hy4->dfly_draft_slot(sl.hw_slot, sl.pending_tok, k_max, dfly_conf_thr, &k_use);
            for (uint32_t i = 0; i < k_use; ++i) sl.draft_cand[1u + i] = dr[i];
            sl.draft_k = k_use;
            sl.draft_ready = true;
            return;
        }

        const float inv_t = 1.0f / sp.temperature;
        const bool full_vocab_fast = (sp.top_k <= 0 && sp.top_p >= 1.0f && sp.min_p <= 0.0f);
        if (full_vocab_fast) {
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            std::array<float, 7> u_draws{};
            for (int i = 0; i < 7; ++i) u_draws[size_t(i)] = float(u01(sl.rng));
            sl.draft_stoch = hy4->dfly_draft_stoch_slot(sl.hw_slot, sl.pending_tok, inv_t, u_draws, k_max, dfly_conf_thr);
            sl.draft_k = sl.draft_stoch.k;
            for (uint32_t i = 0; i < sl.draft_k; ++i) sl.draft_cand[1u + i] = sl.draft_stoch.steps[i].tok;
            sl.draft_ready = true;
            return;
        }

        auto sample_step_tk = [&](int step, const Hy4LogitsTopK& tk) -> int32_t {
            sl.draft_q_dists[size_t(step)] = build_certified_dist(tk, sp, inv_t, [&]() {
                return hy4->download_dfly_logits_step_slot(sl.hw_slot, uint32_t(step));
            });
            return draw_dist(sl.draft_q_dists[size_t(step)], sl.rng);
        };
        uint32_t k_use = k_max;
        const auto dr = hy4->dfly_draft_topk_slot(sl.hw_slot, sl.pending_tok, inv_t, sample_step_tk,
                                                  k_max, dfly_conf_thr, &k_use);
        for (uint32_t i = 0; i < k_use; ++i) sl.draft_cand[1u + i] = dr[i];
        sl.draft_k = k_use;
        sl.draft_ready = true;
    }

    // Card-1 half of a 2-MB Async PP-2 tick: runs Card 1 forward + verify/sample/emit + commit_verify_slot_c1 + next DFly draft!
    // Runs IN PARALLEL with Card 0 executing the OTHER microbatch!
    void process_mb_card1_and_draft(const PendingMb& pmb, uint32_t B_mb_next, bool is_mixed_next) {
        using clk = std::chrono::steady_clock;
        const size_t V = hy4->config().vocab;
        const Hy4MbHeadOut out = hy4->run_microbatch_card1(pmb.mb);
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        for (size_t i = 0; i < pmb.mb.slices.size(); ++i) {
            const auto& msl = pmb.mb.slices[i];
            auto& sl = *pmb.slot_ptrs[i];
            if (sl.done_flag) {
                if (msl.is_verify) sl.verify_in_flight = false;
                if (msl.want_last_logit) sl.pf_final_in_flight = false;
                continue;
            }

            if (!msl.is_verify) {
                const size_t n_tok = msl.tokens.size();
                sl.history.insert(sl.history.end(), msl.tokens.begin(), msl.tokens.end());
                sl.at += n_tok;
                live_prefill_tokens.fetch_add(n_tok, std::memory_order_relaxed);
                bool cancelled = false;
                { std::lock_guard lk(sl.job->mu); cancelled = sl.job->cancel; }
                if (cancelled && !msl.want_last_logit) {
                    sl.r.finish = "abort";
                    sl.aborted = true;
                    sl.done_flag = true;
                } else if (msl.want_last_logit) {
                    sl.pf_final_in_flight = false;
                    hy4->drop_slot_media_embeddings(sl.hw_slot);
                    sl.pending_tok = sample_logits(out.logits[i], sl.job->sp, sl.rng);
                    sl.t1 = clk::now();
                    sl.r.prompt_ms = std::chrono::duration<double, std::milli>(sl.t1 - sl.t0).count();
                    sl.prefill_done = true;
                    if (!emit_tok(*sl.job, sl.r, sl.pending_tok)) {
                        sl.done_flag = true;
                    } else if (hy4->slot_position(sl.hw_slot) + 1u >= eff_max_ctx) {
                        sl.r.finish = "length";
                        sl.done_flag = true;
                    } else {
                        const uint32_t kn = choose_adaptive_k(B_mb_next, sl.ema_alpha, is_mixed_next);
                        draft_slot_on_c1(sl, kn);
                    }
                }
                continue;
            }

            // Decode / Verify slice
            sl.verify_in_flight = false;
            const auto& sp = sl.job->sp;
            const uint32_t k_use = sl.draft_k;
            const int32_t in_tok = sl.draft_cand[0];
            std::vector<int32_t> emitted;
            emitted.reserve(1u + k_use);
            uint32_t n_acc = 0u;

            if (k_use == 0u) {
                int32_t nt = -1;
                if (sp.greedy()) {
                    nt = out.argmax[i][0];
                } else {
                    const float inv_t = 1.0f / sp.temperature;
                    const bool full_vocab_fast = (sp.top_k <= 0 && sp.top_p >= 1.0f && sp.min_p <= 0.0f);
                    if (full_vocab_fast) {
                        nt = hy4->sample_verify_row_stoch_slot(msl.t_off, inv_t, float(u01(sl.rng)));
                    } else {
                        auto row_lg = hy4->download_verify_logits_row(msl.t_off);
                        nt = sample_logits(row_lg, sp, sl.rng);
                    }
                }
                emitted.push_back(nt);
            } else if (sp.greedy()) {
                while (n_acc < k_use && out.argmax[i][n_acc] == sl.draft_cand[1u + n_acc]) {
                    emitted.push_back(sl.draft_cand[1u + n_acc]);
                    ++n_acc;
                }
                emitted.push_back(out.argmax[i][n_acc]);
            } else {
                const float inv_t = 1.0f / sp.temperature;
                const bool full_vocab_fast = (sp.top_k <= 0 && sp.top_p >= 1.0f && sp.min_p <= 0.0f);
                if (full_vocab_fast && pmb.mb.head_mode == Hy4MbHeadMode::StochStats && !out.Z[i].empty()) {
                    for (uint32_t j = 0; j < k_use; ++j) {
                        const double Z_p  = double(out.Z[i][j]);
                        const double mp   = double(out.max_lg[i][j]);
                        const double lp_d = double(out.tok_lg[i][j]);
                        const double Z_q  = double(sl.draft_stoch.steps[j].Z);
                        const double mq   = double(sl.draft_stoch.steps[j].max_lg);
                        const double lq_d = double(sl.draft_stoch.steps[j].tok_lg);
                        const int32_t dtok = sl.draft_cand[1u + j];
                        const double dp = (lp_d - mp) * double(inv_t);
                        const double dq = (lq_d - mq) * double(inv_t);
                        const double p_d = (Z_p > 0.0) ? ((dp > -30.0) ? std::exp(std::min(0.0, dp)) / Z_p : 0.0)
                                                       : ((dtok == out.argmax[i][j]) ? 1.0 : 0.0);
                        const double q_d = (Z_q > 0.0) ? ((dq > -30.0) ? std::exp(std::min(0.0, dq)) / Z_q : 0.0)
                                                       : 1.0;
                        const double acc_prob = (q_d > 0.0) ? std::min(1.0, p_d / q_d) : 0.0;
                        if (u01(sl.rng) < acc_prob) {
                            emitted.push_back(dtok);
                            ++n_acc;
                        } else {
                            const float inv_zp = (Z_p > 0.0) ? float(1.0 / Z_p) : 0.0f;
                            const float inv_zq = (Z_q > 0.0) ? float(1.0 / Z_q) : 0.0f;
                            const int32_t picked = (inv_zp > 0.0f && inv_zq > 0.0f)
                                ? hy4->sample_residual_stoch_slot(sl.hw_slot, msl.t_off + j, j, inv_t,
                                                                  float(u01(sl.rng)), sl.draft_stoch.steps[j].max_lg,
                                                                  inv_zp, inv_zq)
                                : hy4->sample_verify_row_stoch_slot(msl.t_off + j, inv_t, float(u01(sl.rng)));
                            emitted.push_back(picked);
                            break;
                        }
                    }
                    if (n_acc == k_use) {
                        emitted.push_back(hy4->sample_verify_row_stoch_slot(msl.t_off + k_use, inv_t, float(u01(sl.rng))));
                    }
                } else {
                    // Certified Top-K (or rare heterogeneous full-vocab fallback inside a CertifiedTopK batch)
                    if (stoch_q_dense_.size() < V) stoch_q_dense_.assign(V, 0.0);
                    auto get_p_dist = [&](uint32_t row_j) -> std::vector<std::pair<int32_t, double>> {
                        if (!full_vocab_fast && pmb.mb.head_mode == Hy4MbHeadMode::CertifiedTopK && row_j < out.topk[i].size()) {
                            return build_certified_dist(out.topk[i][row_j], sp, inv_t, [&]() {
                                return hy4->download_verify_logits_row(msl.t_off + row_j);
                            });
                        }
                        auto full = hy4->download_verify_logits_row(msl.t_off + row_j);
                        return build_target_dist(full.data(), V, sp);
                    };
                    auto get_q_dist = [&](uint32_t step_j) -> std::vector<std::pair<int32_t, double>> {
                        if (!full_vocab_fast) return sl.draft_q_dists[step_j];
                        auto qfull = hy4->download_dfly_logits_step_slot(sl.hw_slot, step_j);
                        return build_target_dist(qfull.data(), V, sp);
                    };
                    for (uint32_t j = 0; j < k_use; ++j) {
                        const auto p_dist = get_p_dist(j);
                        const auto q_dist = get_q_dist(j);
                        const int32_t dtok = sl.draft_cand[1u + j];
                        double p_d = 0.0, q_d = 0.0;
                        for (const auto& [tid, prob] : p_dist) if (tid == dtok) { p_d = prob; break; }
                        for (const auto& [tid, prob] : q_dist) if (tid == dtok) { q_d = prob; break; }
                        const double acc_prob = (q_d > 0.0) ? std::min(1.0, p_d / q_d) : 0.0;
                        if (u01(sl.rng) < acc_prob) {
                            emitted.push_back(dtok);
                            ++n_acc;
                        } else {
                            for (const auto& [qtid, qprob] : q_dist)
                                if (qtid >= 0 && size_t(qtid) < V) stoch_q_dense_[size_t(qtid)] = qprob;
                            stoch_res_.clear();
                            double rsum = 0.0;
                            for (const auto& [tid, prob] : p_dist) {
                                const double q_v = (tid >= 0 && size_t(tid) < V) ? stoch_q_dense_[size_t(tid)] : 0.0;
                                const double diff = prob - q_v;
                                if (diff > 0.0) { stoch_res_.push_back({tid, diff}); rsum += diff; }
                            }
                            for (const auto& [qtid, _] : q_dist)
                                if (qtid >= 0 && size_t(qtid) < V) stoch_q_dense_[size_t(qtid)] = 0.0;
                            if (rsum > 1e-12 && !stoch_res_.empty()) {
                                double rem = u01(sl.rng) * rsum;
                                int32_t picked = stoch_res_.back().first;
                                for (const auto& [tid, dv] : stoch_res_) {
                                    rem -= dv;
                                    if (rem <= 0.0) { picked = tid; break; }
                                }
                                emitted.push_back(picked);
                            } else {
                                emitted.push_back(draw_dist(p_dist, sl.rng));
                            }
                            break;
                        }
                    }
                    if (n_acc == k_use) {
                        const auto bdist = get_p_dist(k_use);
                        emitted.push_back(draw_dist(bdist, sl.rng));
                    }
                }
            }

            hy4->commit_verify_slot_c1(sl.hw_slot, n_acc + 1u);
            sl.history.push_back(in_tok);
            for (size_t e = 0; e + 1u < emitted.size(); ++e) sl.history.push_back(emitted[e]);
            sl.pending_tok = emitted.back();
            sl.draft_ready = false;
            sl.r.rounds++;
            if (k_use > 0u) {
                sl.r.drafts_offered += k_use;
                sl.r.drafts_accepted += n_acc;
                dfly_offered_.fetch_add(k_use, std::memory_order_relaxed);
                dfly_accepted_.fetch_add(n_acc, std::memory_order_relaxed);
                sl.ema_alpha = 0.70 * sl.ema_alpha + 0.30 * (double(n_acc) / double(k_use));
            }
            live_decode_rounds.fetch_add(1, std::memory_order_relaxed);

            bool cont = true;
            for (int32_t tok_id : emitted) {
                if (!emit_tok(*sl.job, sl.r, tok_id)) { cont = false; break; }
            }
            if (!cont) {
                sl.done_flag = true;
            } else if (hy4->slot_position(sl.hw_slot) + 1u >= eff_max_ctx) {
                sl.r.finish = "length";
                sl.done_flag = true;
            } else {
                const uint32_t kn = choose_adaptive_k(B_mb_next, sl.ema_alpha, is_mixed_next);
                draft_slot_on_c1(sl, kn);
            }
        }
    }

    // 3-Tier Prefix Cache Attachment for Multi-Slot In-HBM Architecture (0 PCIe KV swapping!):
    //   Tier 1: Idle in-HBM live slot exact/prefix hit (0 ms!)
    //   Tier 2: Live in-HBM HBM-to-HBM clone via copy_slot_prefix_hbm (<0.3 ms!)
    //   Tier 3: Host-RAM Snapshot restore (load_slot_state_host)
    //   Returns true iff exact_hit (full prompt matched + pending_tok sampled).
    bool attach_slot_prefix(ActiveSlot& sl, const std::vector<std::shared_ptr<ActiveSlot>>& active) {
        const auto& pr = sl.job->prompt;
        const uint32_t ns = hy4->num_slots();
        sl.media = build_job_media_keys(*sl.job);

        // Bit-exact SHA-256 multimodal usable prefix length inside a state of length `pos` (SWA 2048-ring -> 1536-tok rewind!):
        auto usable_prefix_len = [&](const std::vector<int32_t>& src_hist,
                                     const std::vector<Hy4MediaKey>& src_media,
                                     bool has_exact_logits) -> size_t {
            const size_t pos = src_hist.size();
            if (pos < 64u) return 0u;
            size_t L = hy4_mm_lcp_len(src_hist, src_media, pr, sl.media);
            if (L == pr.size() && L == pos && has_exact_logits) return L;
            if (L >= pr.size()) L = hy4_clamp_outside_media(pr.size() - 1u, src_media, sl.media);
            if (L == pos) return L;
            // Rewind to 4-token Sparse group boundary within 1536 tokens of `pos` (100% bit-exact SWA & Sparse!)
            L = hy4_clamp_outside_media(L & ~size_t(3u), src_media, sl.media);
            L &= ~size_t(3u);
            if (L >= 64u && (pos - L) <= 1536u &&
                hy4_clamp_outside_media(L, src_media, sl.media) == L) return L;
            return 0u;
        };

        // 1. Tier 1: Best idle in-HBM slot (exact OR 0-ms in-place rewind within 1536-tok SWA ring window!)
        int best_idle = -1;
        size_t best_idle_len = 0;
        if (snap_budget > 0) {
            for (uint32_t h = 0; h < ns; ++h) {
                if (slot_meta[h].busy) continue;
                const auto& hist = slot_meta[h].history;
                if (size_t(hy4->slot_position(h)) != hist.size()) continue;
                const size_t L = usable_prefix_len(hist, slot_meta[h].media, !slot_meta[h].last_logits.empty());
                if (L > best_idle_len) { best_idle = int(h); best_idle_len = L; }
            }
        }

        // 2. Tier 2: Best HBM-to-HBM prefix clone source (busy OR idle slot, with 1536-tok SWA rewind!)
        int best_clone_src = -1;
        size_t best_clone_len = 0;
        if (snap_budget > 0) {
            for (const auto& act : active) {
                if (act->in_flight_refs > 0 || act->prep_at != act->at) continue;
                const uint32_t h = act->hw_slot;
                if (size_t(hy4->slot_position(h)) != act->history.size()) continue;
                const size_t L = usable_prefix_len(act->history, act->media, false);
                if (L > best_clone_len) { best_clone_src = int(h); best_clone_len = L; }
            }
        }

        // 3. Tier 3: Best Host-RAM snapshot (exact OR 1536-tok SWA rewind!)
        size_t best_snap = SIZE_MAX, best_snap_len = 0;
        if (snap_budget > 0) {
            for (size_t i = 0; i < snaps.size(); ++i) {
                const size_t L = usable_prefix_len(snaps[i].tokens, snaps[i].media, !snaps[i].last_logits.empty());
                if (L > best_snap_len) { best_snap = i; best_snap_len = L; }
            }
        }

        // Choose best tier: Tier 1 >= Tier 2 >= Tier 3 on ties!
        if (best_idle >= 0 && best_idle_len >= best_clone_len && best_idle_len >= best_snap_len) {
            const uint32_t h = uint32_t(best_idle);
            const bool exact_end = (best_idle_len == slot_meta[h].history.size());
            if (exact_end || hy4->rewind_slot_hbm(h, uint32_t(best_idle_len))) {
                slot_meta[h].busy = true;
                slot_meta[h].last_used_tick = ++slot_tick;
                slot_meta[h].snap_pending = false;
                sl.hw_slot = h;
                sl.at = best_idle_len;
                sl.prep_at = best_idle_len;
                sl.r.reused_tokens = uint32_t(best_idle_len);
                sl.history.assign(pr.begin(), pr.begin() + long(best_idle_len));
                slot_meta[h].history = sl.history;
                slot_meta[h].media = sl.media;
                prepare_slot_vision_media(h, *sl.job, sl.media, best_idle_len);
                ink_snap_hits.fetch_add(1, std::memory_order_relaxed);
                ink_snap_restored_tokens.fetch_add(best_idle_len, std::memory_order_relaxed);
                live_hbm_hits_.fetch_add(1, std::memory_order_relaxed);
                if (best_idle_len == pr.size() && exact_end && !slot_meta[h].last_logits.empty()) {
                    hy4->drop_slot_media_embeddings(h);
                    sl.pending_tok = sample_logits(slot_meta[h].last_logits, sl.job->sp, sl.rng);
                    return true;
                }
                return false;
            }
        }

        // Claim LRU idle hardware slot
        uint32_t dst_h = ns;
        uint64_t best_tick = std::numeric_limits<uint64_t>::max();
        for (uint32_t h = 0; h < ns; ++h) {
            if (slot_meta[h].busy) continue;
            if (int(h) == best_clone_src && dst_h < ns) continue;
            if (slot_meta[h].last_used_tick < best_tick || (int(dst_h) == best_clone_src)) {
                best_tick = slot_meta[h].last_used_tick;
                dst_h = h;
            }
        }
        if (dst_h >= ns) throw std::runtime_error("hy4: no free HBM slot");

        slot_meta[dst_h].busy = true;
        slot_meta[dst_h].last_used_tick = ++slot_tick;
        slot_meta[dst_h].snap_pending = false;
        slot_meta[dst_h].last_logits.clear();
        sl.hw_slot = dst_h;

        if (best_clone_src >= 0 && uint32_t(best_clone_src) != dst_h && best_clone_len >= best_snap_len) {
            if (hy4->copy_slot_prefix_hbm(dst_h, uint32_t(best_clone_src), uint32_t(best_clone_len))) {
                sl.at = best_clone_len;
                sl.prep_at = best_clone_len;
                sl.r.reused_tokens = uint32_t(best_clone_len);
                sl.history.assign(pr.begin(), pr.begin() + long(best_clone_len));
                slot_meta[dst_h].history = sl.history;
                slot_meta[dst_h].media = sl.media;
                prepare_slot_vision_media(dst_h, *sl.job, sl.media, best_clone_len);
                ink_snap_hits.fetch_add(1, std::memory_order_relaxed);
                ink_snap_restored_tokens.fetch_add(best_clone_len, std::memory_order_relaxed);
                live_hbm_hits_.fetch_add(1, std::memory_order_relaxed);
                live_hbm_clones_.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
        }

        if (best_snap != SIZE_MAX) {
            auto& sn = snaps[best_snap];
            sn.used = ++snap_tick;
            const bool exact_end = (best_snap_len == sn.tokens.size());
            if (hy4->load_slot_state_host_prefix(dst_h, sn.buf.get(), uint32_t(sn.tokens.size()), uint32_t(best_snap_len))) {
                sl.at = best_snap_len;
                sl.prep_at = best_snap_len;
                sl.r.reused_tokens = uint32_t(best_snap_len);
                sl.history.assign(pr.begin(), pr.begin() + long(best_snap_len));
                slot_meta[dst_h].history = sl.history;
                slot_meta[dst_h].media = sl.media;
                prepare_slot_vision_media(dst_h, *sl.job, sl.media, best_snap_len);
                ink_snap_hits.fetch_add(1, std::memory_order_relaxed);
                ink_snap_restored_tokens.fetch_add(best_snap_len, std::memory_order_relaxed);
                if (best_snap_len == pr.size() && exact_end && !sn.last_logits.empty()) {
                    hy4->drop_slot_media_embeddings(dst_h);
                    sl.pending_tok = sample_logits(sn.last_logits, sl.job->sp, sl.rng);
                    return true;
                }
                return false;
            }
        }

        hy4->reset_slot(dst_h);
        sl.at = 0;
        sl.prep_at = 0;
        sl.history.clear();
        slot_meta[dst_h].history.clear();
        slot_meta[dst_h].media = sl.media;
        prepare_slot_vision_media(dst_h, *sl.job, sl.media, 0u);
        if (snap_budget > 0) ink_snap_misses.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    // Persistent In-HBM Multi-Slot + 2-MB Async PP-2 + Unified Mixed Prefill+Decode Scheduler!
    //   - ZERO PCIe KV swapping: all 1..8 slots stay permanently resident in Dual-Gaudi2 HBM.
    //   - Zero C=1 regression: solo decode & short solo prefill use direct fast path; long C=1 prefill
    //     uses persistent 2-MB async PP-2 at 100% full 12.9K tok/s while remaining preemptible in <=300 ms!
    //   - C=2..8 pure decode: length-balanced G0/G1 zigzag 2-MB async PP-2 (Card 0 || Card 1 + DFly2.1)
    //     with adaptive K*(B_mb, ema_alpha) + 16-gram suffix drafter.
    //   - Mixed P+D: Sarathi/PipeSwift chunked prefill + piggybacked K=7 decode (free MoE ride!).
    void run_multislot_scheduler() {
        using clk = std::chrono::steady_clock;
        std::vector<std::shared_ptr<ActiveSlot>> active;
        bool has_inflight = false;
        PendingMb inflight;
        bool has_prefetched = false;
        PendingMb prefetched;
        int next_io = 0;
        size_t pf_rr_cursor = 0;

        auto choose_pf_chunk_target = [](size_t init_rem) -> size_t {
            if (init_rem >= 24576u) return 4096u;
            if (init_rem >= 8192u)  return 2048u;
            if (init_rem >= 2048u)  return 1024u;
            if (init_rem >= 1024u)  return 512u;
            return 256u;
        };

        auto retire_slot = [&](const std::shared_ptr<ActiveSlot>& sl_ptr, const std::string& err) {
            auto& sl = *sl_ptr;
            const uint32_t h = sl.hw_slot;
            const auto now = clk::now();
            if (sl.t1.time_since_epoch().count() > 0)
                sl.r.decode_ms = std::chrono::duration<double, std::milli>(now - sl.t1).count();
            const bool clean_ok = err.empty() && !sl.aborted && sl.r.finish != "abort";
            if (!clean_ok) {
                try { hy4->reset_slot(h); } catch (...) {}
                slot_meta[h].history.clear();
                slot_meta[h].media.clear();
                slot_meta[h].last_logits.clear();
                slot_meta[h].snap_pending = false;
            } else {
                slot_meta[h].history = sl.history;
                slot_meta[h].media = sl.media;
                slot_meta[h].last_logits.clear();
                slot_meta[h].snap_pending = (snap_budget > 0 && sl.history.size() >= 64u &&
                                             sl.history.size() <= 65536u &&
                                             size_t(hy4->slot_position(h)) == sl.history.size());
            }
            slot_meta[h].busy = false;
            slot_meta[h].last_used_tick = ++slot_tick;
            {
                std::lock_guard lk(sl.job->mu);
                sl.job->gen = std::move(sl.r);
                sl.job->error = err;
                sl.job->done = true;
            }
            sl.job->cv.notify_one();
        };

        auto retire_done_slots = [&]() {
            for (size_t i = 0; i < active.size(); ) {
                if (active[i]->done_flag && active[i]->in_flight_refs == 0) {
                    auto ptr = std::move(active[i]);
                    active.erase(active.begin() + long(i));
                    retire_slot(ptr, ptr->err);
                } else {
                    ++i;
                }
            }
        };

        auto flush_idle_snaps = [&]() {
            if (!active.empty() || has_inflight || queued() > 0 || snap_budget == 0) return;
            for (uint32_t h = 0; h < hy4->num_slots(); ++h) {
                if (queued() > 0 || shutting_down.load(std::memory_order_relaxed)) break;
                if (!slot_meta[h].busy && slot_meta[h].snap_pending) {
                    slot_meta[h].snap_pending = false;
                    if (!slot_meta[h].history.empty() &&
                        size_t(hy4->slot_position(h)) == slot_meta[h].history.size()) {
                        try { save_snap(slot_meta[h].history, slot_meta[h].media, slot_meta[h].history.size(), nullptr, h); }
                        catch (...) {}
                    }
                }
            }
        };

        while (!shutting_down.load(std::memory_order_relaxed)) {
            apply_pending_prefix_budget();
            retire_done_slots();

            // 1. Admit newly arrived jobs into free HBM slots (safe between ticks: both Card 0 & Card 1 idle!)
            {
                std::unique_lock lk(sched_mu);
                if (active.empty() && !has_inflight && !has_prefetched) {
                    sched_cv.wait_for(lk, std::chrono::milliseconds(50), [&] {
                        return shutting_down.load(std::memory_order_relaxed) ||
                               !queue.empty() || has_pending_prefix_budget();
                    });
                }
                while (active.size() < hy4->num_slots() && !queue.empty()) {
                    auto job = std::move(queue.front());
                    queue.pop_front();
                    lk.unlock();

                    auto sl = std::make_shared<ActiveSlot>();
                    sl->job = std::move(job);
                    sl->r.prompt_tokens = uint32_t(sl->job->prompt.size());
                    sl->t0 = clk::now();
                    sl->rng.seed(sl->job->sp.seed >= 0
                        ? uint64_t(sl->job->sp.seed)
                        : uint64_t(sl->t0.time_since_epoch().count() ^ 0x9e3779b97f4a7c15ull));
                    try {
                        if (sl->job->prompt.empty()) throw std::runtime_error("empty prompt");
                        if (sl->job->prompt.size() >= eff_max_ctx)
                            throw std::runtime_error("prompt length exceeds max_model_len");
                        const bool exact_hit = attach_slot_prefix(*sl, active);
                        sl->pf_chunk_target = choose_pf_chunk_target(sl->job->prompt.size() - sl->at);
                        if (exact_hit) {
                            sl->prefill_done = true;
                            sl->t1 = clk::now();
                            sl->r.prompt_ms = std::chrono::duration<double, std::milli>(sl->t1 - sl->t0).count();
                            if (!emit_tok(*sl->job, sl->r, sl->pending_tok)) {
                                sl->done_flag = true;
                                retire_slot(sl, "");
                                lk.lock();
                                continue;
                            }
                        }
                        active.push_back(std::move(sl));
                    } catch (const std::exception& e) {
                        const std::string init_err = e.what();
                        {
                            std::lock_guard jlk(sl->job->mu);
                            sl->job->gen = std::move(sl->r);
                            sl->job->error = init_err;
                            sl->job->done = true;
                        }
                        sl->job->cv.notify_one();
                    }
                    lk.lock();
                }
            }
            if (shutting_down.load(std::memory_order_relaxed)) break;

            if (active.empty() && !has_inflight && !has_prefetched) {
                slots_active.store(0, std::memory_order_relaxed);
                slots_prefilling.store(0, std::memory_order_relaxed);
                slots_decoding.store(0, std::memory_order_relaxed);
                flush_idle_snaps();
                continue;
            }

            uint32_t n_pre_tot = 0, n_dec_tot = 0;
            for (const auto& sl : active) {
                if (sl->done_flag) continue;
                if (sl->prefill_done) ++n_dec_tot; else ++n_pre_tot;
            }
            slots_active.store(n_pre_tot + n_dec_tot, std::memory_order_relaxed);
            slots_prefilling.store(n_pre_tot, std::memory_order_relaxed);
            slots_decoding.store(n_dec_tot, std::memory_order_relaxed);

            // 2. Zero-Regression Solo C=1 Fast Path (when only 1 active slot, pipeline empty, queue empty):
            //    - Solo decode: runs exact C=1 step_decode_round (25 ms granularity -> admits 2nd request in <=25 ms!)
            //    - Short solo prefill (<=4096 tok): runs exact C=1 hy4->forward (0% overhead on 512..4K!)
            if (!has_inflight && !has_prefetched && active.size() == 1u && !active[0]->done_flag && queued() == 0) {
                auto& sl = *active[0];
                if (sl.prefill_done) {
                    try {
                        hy4->set_active_slot(sl.hw_slot);
                        sl.draft_ready = false;  // will re-draft cleanly if 2nd request joins!
                        if (!step_decode_round(*sl.job, sl.r, sl.rng, sl.history, sl.pending_tok)) {
                            sl.done_flag = true;
                        }
                    } catch (const std::exception& e) {
                        sl.err = e.what();
                        sl.done_flag = true;
                    }
                    retire_done_slots();
                    continue;
                }
                const size_t rem = sl.job->prompt.size() - sl.at;
                try {
                    hy4->set_active_slot(sl.hw_slot);
                    std::vector<float> lg;
                    const size_t done_n = hy4->forward_prefill_yieldable(
                        std::span<const int32_t>(sl.job->prompt.data() + sl.at, rem),
                        /*want_logits=*/true, &lg,
                        [&]() {
                            if (queued() > 0 || shutting_down.load(std::memory_order_relaxed)) return true;
                            std::lock_guard jlk(sl.job->mu);
                            return sl.job->cancel;
                        });
                    sl.history.insert(sl.history.end(),
                                      sl.job->prompt.begin() + long(sl.at),
                                      sl.job->prompt.begin() + long(sl.at + done_n));
                    sl.at += done_n;
                    sl.prep_at = sl.at;
                    live_prefill_tokens.fetch_add(done_n, std::memory_order_relaxed);
                    bool cancelled = false;
                    { std::lock_guard jlk(sl.job->mu); cancelled = sl.job->cancel; }
                    if (cancelled && sl.at < sl.job->prompt.size()) {
                        sl.r.finish = "abort";
                        sl.aborted = true;
                        sl.done_flag = true;
                    } else if (sl.at == sl.job->prompt.size()) {
                        hy4->drop_slot_media_embeddings(sl.hw_slot);
                        sl.pending_tok = sample_logits(lg, sl.job->sp, sl.rng);
                        sl.t1 = clk::now();
                        sl.r.prompt_ms = std::chrono::duration<double, std::milli>(sl.t1 - sl.t0).count();
                        sl.prefill_done = true;
                        if (!emit_tok(*sl.job, sl.r, sl.pending_tok)) sl.done_flag = true;
                    }
                } catch (const std::exception& e) {
                    sl.err = e.what();
                    sl.done_flag = true;
                }
                retire_done_slots();
                continue;
            }

            // 3. Build next_mb for our persistent 2-MB Async PP-2 pipeline!
            std::vector<std::shared_ptr<ActiveSlot>> dec_avail;
            std::vector<std::shared_ptr<ActiveSlot>> pf_avail;
            size_t total_rem_pf = 0;
            for (const auto& sl : active) {
                if (sl->done_flag) continue;
                if (sl->prefill_done) {
                    if (!sl->verify_in_flight) dec_avail.push_back(sl);
                } else {
                    if (!sl->pf_final_in_flight && sl->prep_at < sl->job->prompt.size()) {
                        pf_avail.push_back(sl);
                        total_rem_pf += (sl->job->prompt.size() - sl->prep_at);
                    }
                }
            }

            bool has_next = false;
            PendingMb next_mb;
            const bool is_mixed_now = (n_pre_tot > 0u && n_dec_tot > 0u);
            const uint32_t B_mb_est = std::max<uint32_t>(1u, std::min<uint32_t>(4u, (n_dec_tot + 1u) / 2u));

            auto pick_pf_slot = [&]() -> std::shared_ptr<ActiveSlot> {
                if (pf_avail.empty()) return nullptr;
                // SJF priority for short agent tool-response prompts (<= 2048 rem) -> instant TTFT, zero HOL blocking!
                std::shared_ptr<ActiveSlot> shortest;
                size_t best_rem = 2049u;
                for (const auto& s : pf_avail) {
                    const size_t r = s->job->prompt.size() - s->prep_at;
                    if (r < best_rem) { best_rem = r; shortest = s; }
                }
                if (shortest) return shortest;
                // Fair Round-Robin across long prefills so all concurrent requests finish together!
                auto chosen = pf_avail[pf_rr_cursor % pf_avail.size()];
                ++pf_rr_cursor;
                return chosen;
            };

            try {
                if (has_prefetched) {
                    next_mb = std::move(prefetched);
                    has_prefetched = false;
                    has_next = true;
                } else if (n_dec_tot == 0u && !pf_avail.empty()) {
                    // Regime A: Pure Prefill (1..8 slots, persistent 3-stage t_prep || Card 0 || Card 1 PP-2!)
                    auto pf_sl = pick_pf_slot();
                    const auto& pr = pf_sl->job->prompt;
                    const size_t rem = pr.size() - pf_sl->prep_at;
                    size_t chunk = pf_sl->pf_chunk_target ? pf_sl->pf_chunk_target : choose_pf_chunk_target(rem);
                    if (n_pre_tot >= 4u && chunk > 2048u) chunk = 2048u;
                    const size_t take = std::min<size_t>(rem, chunk);
                    const bool is_last = (pf_sl->prep_at + take == pr.size());
                    Hy4MbSlice slice{};
                    slice.slot = pf_sl->hw_slot;
                    slice.tokens.assign(pr.begin() + long(pf_sl->prep_at), pr.begin() + long(pf_sl->prep_at + take));
                    slice.is_verify = false;
                    slice.want_last_logit = is_last;
                    slice.explicit_pos = uint32_t(pf_sl->prep_at);
                    pf_sl->prep_at += take;
                    if (is_last) pf_sl->pf_final_in_flight = true;
                    pf_sl->in_flight_refs++;
                    next_mb.slot_ptrs = {pf_sl};
                    next_mb.mb = hy4->prepare_microbatch(next_io, {std::move(slice)}, Hy4MbHeadMode::ArgmaxOnly);
                    next_io = (next_io + 1) % 3;
                    has_next = true;
                } else if (!dec_avail.empty() || !pf_avail.empty()) {
                    // Regime B (Pure Multi-Slot Decode) OR Regime C (Unified Mixed Prefill + Decode)!
                    // Select decode group G (balanced zigzag half when priming from idle, else all dec_avail up to 4)
                    std::vector<std::shared_ptr<ActiveSlot>> grp;
                    if (!dec_avail.empty()) {
                        if (!has_inflight && dec_avail.size() >= 2u) {
                            // Length-balanced zigzag partition -> G0 takes even sorted indices, G1 takes odd next tick!
                            std::sort(dec_avail.begin(), dec_avail.end(), [&](const auto& a, const auto& b) {
                                return hy4->slot_position(a->hw_slot) > hy4->slot_position(b->hw_slot);
                            });
                            for (size_t k = 0; k < dec_avail.size() && grp.size() < 4u; k += 2u) grp.push_back(dec_avail[k]);
                        } else {
                            for (size_t k = 0; k < dec_avail.size() && grp.size() < 4u; ++k) grp.push_back(dec_avail[k]);
                        }
                    }

                    // Ensure every verify slot in grp has its Card-1 DFly2.1 / suffix draft ready!
                    const uint32_t B_g = uint32_t(grp.size());
                    for (auto& s : grp) {
                        if (!s->draft_ready) {
                            const uint32_t kt = choose_adaptive_k(B_g, s->ema_alpha, is_mixed_now);
                            draft_slot_on_c1(*s, kt);
                        }
                    }

                    // Decide head_mode across verify slices in grp
                    bool any_stoch = false, any_topk = false;
                    for (const auto& s : grp) {
                        if (!s->job->sp.greedy()) {
                            any_stoch = true;
                            if (s->job->sp.top_k > 0 || s->job->sp.top_p < 1.0f || s->job->sp.min_p > 0.0f)
                                any_topk = true;
                        }
                    }
                    const Hy4MbHeadMode hmode = any_topk ? Hy4MbHeadMode::CertifiedTopK
                                              : (any_stoch ? Hy4MbHeadMode::StochStats : Hy4MbHeadMode::ArgmaxOnly);

                    std::vector<Hy4MbSlice> slices;
                    std::vector<float> inv_ts;
                    uint32_t t_head_used = 0u;
                    for (auto& s : grp) {
                        const uint32_t n_tok = 1u + s->draft_k;
                        const uint32_t qt = (n_tok == 1u) ? 1u : ((n_tok <= 4u) ? 4u : 8u);
                        t_head_used += qt;
                        Hy4MbSlice slc{};
                        slc.slot = s->hw_slot;
                        slc.tokens.assign(s->draft_cand.begin(), s->draft_cand.begin() + long(n_tok));
                        slc.is_verify = true;
                        slc.want_last_logit = false;
                        slices.push_back(std::move(slc));
                        inv_ts.push_back(s->job->sp.greedy() ? 1.0f : (1.0f / s->job->sp.temperature));
                        s->verify_in_flight = true;
                        s->in_flight_refs++;
                        next_mb.slot_ptrs.push_back(s);
                    }

                    // Piggyback prefill chunk inside the same microbatch (Sarathi/PipeSwift Unified Mixed P+D!)
                    if (!pf_avail.empty()) {
                        const uint32_t B_tok = (mix_btok_override > 0u) ? mix_btok_override
                                             : ((total_rem_pf > 16384u || n_pre_tot >= 2u) ? 512u : 256u);
                        if (B_tok > t_head_used) {
                            auto pf_sl = pick_pf_slot();
                            const auto& pr = pf_sl->job->prompt;
                            const size_t rem = pr.size() - pf_sl->prep_at;
                            const size_t avail_pf = size_t(B_tok - t_head_used);
                            size_t take = 0;
                            bool is_last = false;
                            if (rem <= avail_pf) {
                                take = rem;
                                is_last = true;
                            } else {
                                take = (avail_pf >= 16u) ? (avail_pf & ~size_t(15u)) : avail_pf;
                                is_last = false;
                            }
                            if (take > 0) {
                                Hy4MbSlice slc{};
                                slc.slot = pf_sl->hw_slot;
                                slc.tokens.assign(pr.begin() + long(pf_sl->prep_at), pr.begin() + long(pf_sl->prep_at + take));
                                slc.is_verify = false;
                                slc.want_last_logit = is_last;
                                slc.explicit_pos = uint32_t(pf_sl->prep_at);
                                pf_sl->prep_at += take;
                                if (is_last) pf_sl->pf_final_in_flight = true;
                                pf_sl->in_flight_refs++;
                                slices.push_back(std::move(slc));
                                inv_ts.push_back(1.0f);
                                next_mb.slot_ptrs.push_back(pf_sl);
                            }
                        }
                    }

                    if (!slices.empty()) {
                        next_mb.mb = hy4->prepare_microbatch(next_io, std::move(slices), hmode, inv_ts);
                        next_io = (next_io + 1) % 3;
                        has_next = true;
                    }
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[g2e] hy4_flash mb prepare error: %s\n", e.what());
                for (auto& sp : next_mb.slot_ptrs) {
                    sp->err = e.what();
                    sp->done_flag = true;
                    sp->verify_in_flight = false;
                    sp->pf_final_in_flight = false;
                    sp->in_flight_refs = std::max(0, sp->in_flight_refs - 1);
                }
                has_next = false;
            }

            // 4. Execute 1 Pipelined PP-2 Tick: Card 0 (next_mb) || Card 1 (inflight + verify/commit/draft) || [t_prep (3rd pure-PF slot!)]
            if (has_inflight && has_next) {
                // Overlap host Engram+RoPE preparation of the NEXT Regime-A prefill chunk behind Card 0 || Card 1!
                bool launch_prep = false;
                int pref_io = 0;
                Hy4MbSlice pref_slice{};
                PendingMb pref_cand;
                if (!has_prefetched && n_dec_tot == 0u && inflight.mb.is_solo_pf && next_mb.mb.is_solo_pf && queued() == 0) {
                    std::vector<std::shared_ptr<ActiveSlot>> pf2;
                    for (const auto& sl : active) {
                        if (!sl->done_flag && !sl->prefill_done && !sl->pf_final_in_flight && sl->prep_at < sl->job->prompt.size())
                            pf2.push_back(sl);
                    }
                    if (!pf2.empty()) {
                        std::shared_ptr<ActiveSlot> psl;
                        size_t best_r = 2049u;
                        for (const auto& s : pf2) {
                            const size_t r = s->job->prompt.size() - s->prep_at;
                            if (r < best_r) { best_r = r; psl = s; }
                        }
                        if (!psl) { psl = pf2[pf_rr_cursor % pf2.size()]; ++pf_rr_cursor; }
                        const auto& pr = psl->job->prompt;
                        const size_t rem = pr.size() - psl->prep_at;
                        size_t chunk = psl->pf_chunk_target ? psl->pf_chunk_target : choose_pf_chunk_target(rem);
                        if (n_pre_tot >= 4u && chunk > 2048u) chunk = 2048u;
                        const size_t take = std::min<size_t>(rem, chunk);
                        const bool is_last = (psl->prep_at + take == pr.size());
                        pref_slice.slot = psl->hw_slot;
                        pref_slice.tokens.assign(pr.begin() + long(psl->prep_at), pr.begin() + long(psl->prep_at + take));
                        pref_slice.is_verify = false;
                        pref_slice.want_last_logit = is_last;
                        pref_slice.explicit_pos = uint32_t(psl->prep_at);
                        psl->prep_at += take;
                        if (is_last) psl->pf_final_in_flight = true;
                        psl->in_flight_refs++;
                        pref_cand.slot_ptrs = {psl};
                        pref_io = next_io;
                        next_io = (next_io + 1) % 3;
                        launch_prep = true;
                    }
                }

                std::exception_ptr ep0, ep1, ep_prep;
                std::thread tc0([&]() {
                    try { hy4->run_microbatch_card0(next_mb.mb); }
                    catch (...) { ep0 = std::current_exception(); }
                });
                std::thread tc1([&]() {
                    try { process_mb_card1_and_draft(inflight, B_mb_est, is_mixed_now); }
                    catch (...) { ep1 = std::current_exception(); }
                });
                std::thread tprep;
                if (launch_prep) {
                    tprep = std::thread([&]() {
                        try {
                            pref_cand.mb = hy4->prepare_microbatch(pref_io, {std::move(pref_slice)}, Hy4MbHeadMode::ArgmaxOnly);
                        } catch (...) { ep_prep = std::current_exception(); }
                    });
                }
                tc0.join();
                tc1.join();
                if (tprep.joinable()) tprep.join();
                if (launch_prep) {
                    if (ep_prep) {
                        std::string msg = "prep error";
                        try { std::rethrow_exception(ep_prep); } catch (const std::exception& ex) { msg = ex.what(); }
                        std::fprintf(stderr, "[g2e] hy4_flash async pf prep error: %s\n", msg.c_str());
                        for (auto& sp : pref_cand.slot_ptrs) {
                            sp->err = msg; sp->done_flag = true; sp->pf_final_in_flight = false;
                            sp->in_flight_refs = std::max(0, sp->in_flight_refs - 1);
                        }
                    } else {
                        prefetched = std::move(pref_cand);
                        has_prefetched = true;
                    }
                }
                for (auto& sp : inflight.slot_ptrs) sp->in_flight_refs = std::max(0, sp->in_flight_refs - 1);
                if (ep1) {
                    std::string msg = "card1 error";
                    try { std::rethrow_exception(ep1); } catch (const std::exception& ex) { msg = ex.what(); }
                    std::fprintf(stderr, "[g2e] hy4_flash card1 mb error: %s\n", msg.c_str());
                    for (auto& sp : inflight.slot_ptrs) {
                        sp->err = msg; sp->done_flag = true; sp->verify_in_flight = false; sp->pf_final_in_flight = false;
                    }
                }
                if (ep0) {
                    std::string msg = "card0 error";
                    try { std::rethrow_exception(ep0); } catch (const std::exception& ex) { msg = ex.what(); }
                    std::fprintf(stderr, "[g2e] hy4_flash card0 mb error: %s\n", msg.c_str());
                    for (auto& sp : next_mb.slot_ptrs) {
                        sp->err = msg; sp->done_flag = true; sp->verify_in_flight = false; sp->pf_final_in_flight = false;
                        sp->in_flight_refs = std::max(0, sp->in_flight_refs - 1);
                    }
                    has_inflight = false;
                } else {
                    inflight = std::move(next_mb);
                    has_inflight = true;
                }
            } else if (has_next) {
                try {
                    hy4->run_microbatch_card0(next_mb.mb);
                    inflight = std::move(next_mb);
                    has_inflight = true;
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[g2e] hy4_flash card0 prime error: %s\n", e.what());
                    for (auto& sp : next_mb.slot_ptrs) {
                        sp->err = e.what(); sp->done_flag = true; sp->verify_in_flight = false; sp->pf_final_in_flight = false;
                        sp->in_flight_refs = std::max(0, sp->in_flight_refs - 1);
                    }
                }
            } else if (has_inflight) {
                try {
                    process_mb_card1_and_draft(inflight, B_mb_est, is_mixed_now);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[g2e] hy4_flash card1 drain error: %s\n", e.what());
                    for (auto& sp : inflight.slot_ptrs) {
                        sp->err = e.what(); sp->done_flag = true; sp->verify_in_flight = false; sp->pf_final_in_flight = false;
                    }
                }
                for (auto& sp : inflight.slot_ptrs) sp->in_flight_refs = std::max(0, sp->in_flight_refs - 1);
                has_inflight = false;
            }

            retire_done_slots();
        }
    }

    void scheduler_loop() {
        if (opt.slots > 1u) {
            run_multislot_scheduler();
            return;
        }
        while (!shutting_down.load(std::memory_order_relaxed)) {
            apply_pending_prefix_budget();
            std::shared_ptr<Job> job;
            {
                std::unique_lock lk(sched_mu);
                sched_cv.wait_for(lk, std::chrono::milliseconds(50), [&] {
                    return shutting_down.load(std::memory_order_relaxed) ||
                           !queue.empty() || has_pending_prefix_budget();
                });
                if (shutting_down.load(std::memory_order_relaxed)) break;
                if (!queue.empty()) {
                    job = std::move(queue.front());
                    queue.pop_front();
                }
            }
            if (job) run_single_job(job);
        }
    }
};

}  // namespace

std::unique_ptr<ServerBackend> make_hy4_flash_backend(Options opt) {
    return std::make_unique<Hy4FlashBackend>(std::move(opt));
}

}  // namespace g2e::server
