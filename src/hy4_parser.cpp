// SPDX-License-Identifier: Apache-2.0
// Streaming reasoning & XML tool-call parser for Tencent Hy4.1-flash (HYV4FlashForConditionalGeneration).
#include "g2e/hy4_parser.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <initializer_list>
#include <set>

namespace g2e {
namespace {

const std::string kThinkStartPlain = "<think>";
const std::string kThinkEndPlain = "</think>";
const std::string kTcsStartPlain = "<tool_calls>";
const std::string kTcsEndPlain = "</tool_calls>";
const std::string kTcStartPlain = "<tool_call>";
const std::string kTcEndPlain = "</tool_call>";
const std::string kAkStartPlain = "<arg_key>";
const std::string kAkEndPlain = "</arg_key>";
const std::string kAvStartPlain = "<arg_value>";
const std::string kAvEndPlain = "</arg_value>";

size_t held_back(const std::string& s, std::initializer_list<const std::string*> tags) {
    size_t best = 0;
    for (const auto* t : tags) {
        if (!t || t->size() <= 1) continue;
        for (size_t n = std::min(s.size(), t->size() - 1); n > best; --n) {
            if (s.compare(s.size() - n, n, *t, 0, n) == 0) {
                best = n;
                break;
            }
        }
    }
    return best;
}

std::string trim(const std::string& s) {
    const auto a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    return s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}

std::string normalize_type(const std::string& raw) {
    const std::string lo = to_lower(raw);
    if (lo == "str" || lo == "text" || lo == "varchar" || lo == "char" || lo == "enum") return "string";
    if (lo == "bool" || lo == "binary") return "boolean";
    if (lo == "int" || lo.rfind("int", 0) == 0 || lo.rfind("uint", 0) == 0 ||
        lo.rfind("long", 0) == 0 || lo.rfind("short", 0) == 0 || lo.rfind("unsigned", 0) == 0)
        return "integer";
    if (lo == "float" || lo == "double" || lo.rfind("num", 0) == 0 || lo.rfind("float", 0) == 0) return "number";
    if (lo == "list") return "array";
    if (lo == "dict" || lo == "map") return "object";
    return lo;
}

void collect_schema_types(const nlohmann::ordered_json& schema, std::set<std::string>& types, bool& allows_null) {
    if (!schema.is_object()) {
        types.insert("string");
        return;
    }
    if (schema.contains("type")) {
        const auto& tv = schema["type"];
        if (tv.is_string()) {
            const std::string nt = normalize_type(tv.get<std::string>());
            if (nt == "null") allows_null = true;
            else types.insert(nt);
            return;
        }
        if (tv.is_array()) {
            for (const auto& item : tv) {
                if (item.is_string()) {
                    const std::string nt = normalize_type(item.get<std::string>());
                    if (nt == "null") allows_null = true;
                    else types.insert(nt);
                }
            }
            return;
        }
    }
    for (const char* uk : {"anyOf", "oneOf"}) {
        if (schema.contains(uk) && schema[uk].is_array()) {
            for (const auto& br : schema[uk]) collect_schema_types(br, types, allows_null);
            return;
        }
    }
    types.insert("string");
}

nlohmann::ordered_json parse_typed_arg(const std::string& raw, const nlohmann::ordered_json& arg_schema) {
    std::set<std::string> types;
    bool allows_null = false;
    collect_schema_types(arg_schema, types, allows_null);

    if (raw == "null" && allows_null) return nullptr;

    if (types.count("boolean")) {
        const std::string lo = to_lower(trim(raw));
        if (lo == "true") return true;
        if (lo == "false") return false;
    }

    if (types.count("integer")) {
        const std::string t = trim(raw);
        int64_t v = 0;
        const auto res = std::from_chars(t.data(), t.data() + t.size(), v);
        if (res.ec == std::errc() && res.ptr == t.data() + t.size()) return v;
    }

    if (types.count("number")) {
        const std::string t = trim(raw);
        if (!t.empty()) {
            if (t.find('.') != std::string::npos || t.find('e') != std::string::npos || t.find('E') != std::string::npos) {
                char* endp = nullptr;
                const double d = std::strtod(t.c_str(), &endp);
                if (endp == t.c_str() + t.size() && std::isfinite(d)) return d;
            } else {
                int64_t v = 0;
                const auto res = std::from_chars(t.data(), t.data() + t.size(), v);
                if (res.ec == std::errc() && res.ptr == t.data() + t.size()) return v;
            }
        }
    }

    bool has_complex = false;
    for (const auto& tp : types) {
        if (tp != "string" && tp != "boolean" && tp != "integer" && tp != "number") {
            has_complex = true;
            break;
        }
    }
    if (has_complex) {
        const auto parsed = nlohmann::ordered_json::parse(raw, nullptr, false);
        if (!parsed.is_discarded()) return parsed;
    }

    if (types.count("string")) return raw;

    const auto parsed = nlohmann::ordered_json::parse(raw, nullptr, false);
    if (!parsed.is_discarded()) return parsed;
    return raw;
}

// Find earliest occurrence among primary tag and optional plain fallback tag.
std::pair<size_t, size_t> find_tag(const std::string& s, const std::string& primary, const std::string& fallback,
                                   size_t from = 0) {
    const size_t p1 = s.find(primary, from);
    const size_t p2 = (fallback != primary) ? s.find(fallback, from) : std::string::npos;
    if (p1 == std::string::npos && p2 == std::string::npos) return {std::string::npos, 0};
    if (p2 == std::string::npos || (p1 != std::string::npos && p1 <= p2)) return {p1, primary.size()};
    return {p2, fallback.size()};
}

}  // namespace

Hy4Parser::Hy4Parser(bool reasoning, bool thinking_enabled, const nlohmann::ordered_json& tools, std::string suffix)
    : mode_(reasoning && thinking_enabled ? Mode::Reasoning : Mode::Content),
      tools_on_(tools.is_array() && !tools.empty()),
      tools_(tools),
      think_start_("<think" + suffix + ">"),
      think_end_("</think" + suffix + ">"),
      tcs_start_("<tool_calls" + suffix + ">"),
      tcs_end_("</tool_calls" + suffix + ">"),
      tc_start_("<tool_call" + suffix + ">"),
      tc_end_("</tool_call" + suffix + ">"),
      ak_start_("<arg_key" + suffix + ">"),
      ak_end_("</arg_key" + suffix + ">"),
      av_start_("<arg_value" + suffix + ">"),
      av_end_("</arg_value" + suffix + ">") {}

ToolCallOut Hy4Parser::parse_call(const std::string& block) const {
    ToolCallOut call;
    call.id = random_id("call_");

    const auto [ak0, ak0_len] = find_tag(block, ak_start_, kAkStartPlain, 0);
    std::string body;
    if (ak0 == std::string::npos) {
        call.name = trim(block);
    } else {
        call.name = trim(block.substr(0, ak0));
        body = block.substr(ak0);
    }
    if (call.name.empty()) return call;

    // Look up declared parameter schema for this function
    nlohmann::ordered_json props = nlohmann::ordered_json::object();
    if (tools_.is_array()) {
        for (const auto& t : tools_) {
            const auto& fn = (t.is_object() && t.contains("function")) ? t["function"] : t;
            if (fn.is_object() && fn.value("name", "") == call.name &&
                fn.contains("parameters") && fn["parameters"].is_object() &&
                fn["parameters"].contains("properties") && fn["parameters"]["properties"].is_object()) {
                props = fn["parameters"]["properties"];
                break;
            }
        }
    }

    nlohmann::ordered_json args = nlohmann::ordered_json::object();
    size_t p = 0;
    while (p < body.size()) {
        const auto [ks, ks_len] = find_tag(body, ak_start_, kAkStartPlain, p);
        if (ks == std::string::npos) break;
        const auto [ke, ke_len] = find_tag(body, ak_end_, kAkEndPlain, ks + ks_len);
        if (ke == std::string::npos) break;
        const std::string key = body.substr(ks + ks_len, ke - (ks + ks_len));

        const auto [vs, vs_len] = find_tag(body, av_start_, kAvStartPlain, ke + ke_len);
        if (vs == std::string::npos) break;
        const auto [ve, ve_len] = find_tag(body, av_end_, kAvEndPlain, vs + vs_len);
        const std::string raw = (ve == std::string::npos)
            ? body.substr(vs + vs_len)
            : body.substr(vs + vs_len, ve - (vs + vs_len));

        const nlohmann::ordered_json schema = props.contains(key) ? props[key] : nlohmann::ordered_json::object();
        args[key] = parse_typed_arg(raw, schema);
        if (ve == std::string::npos) break;
        p = ve + ve_len;
    }

    call.arguments = args.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    return call;
}

ParserDelta Hy4Parser::feed(const std::string& text, bool final) {
    buf_ += text;
    ParserDelta d;
    while (true) {
        if (mode_ == Mode::Reasoning) {
            if (buf_.compare(0, think_start_.size(), think_start_) == 0) buf_.erase(0, think_start_.size());
            else if (buf_.compare(0, kThinkStartPlain.size(), kThinkStartPlain) == 0) buf_.erase(0, kThinkStartPlain.size());

            const auto [e_pos, e_len] = find_tag(buf_, think_end_, kThinkEndPlain);
            size_t tc_pos = std::string::npos;
            if (tools_on_) {
                const auto [p1, _1] = find_tag(buf_, tcs_start_, kTcsStartPlain);
                const auto [p2, _2] = find_tag(buf_, tc_start_, kTcStartPlain);
                tc_pos = std::min(p1, p2);
            }
            if (tc_pos != std::string::npos && (e_pos == std::string::npos || tc_pos < e_pos)) {
                d.reasoning += buf_.substr(0, tc_pos);
                buf_.erase(0, tc_pos);
                mode_ = Mode::Content;
                continue;
            }
            if (e_pos != std::string::npos) {
                d.reasoning += buf_.substr(0, e_pos);
                buf_.erase(0, e_pos + e_len);
                mode_ = Mode::Content;
                continue;
            }
            const size_t hold = final ? 0
                : held_back(buf_, {&think_end_, &kThinkEndPlain, &tcs_start_, &kTcsStartPlain, &tc_start_, &kTcStartPlain});
            d.reasoning += buf_.substr(0, buf_.size() - hold);
            buf_.erase(0, buf_.size() - hold);
            break;
        }

        if (mode_ == Mode::Content) {
            // Strip any stray outer <tool_calls:opensource> / </tool_calls:opensource> tags cleanly when tools are enabled.
            if (tools_on_) {
                const auto [es_pos, es_len] = find_tag(buf_, tcs_start_, kTcsStartPlain);
                const auto [ee_pos, ee_len] = find_tag(buf_, tcs_end_, kTcsEndPlain);
                const auto [cs_pos, cs_len] = find_tag(buf_, tc_start_, kTcStartPlain);
                const size_t first = std::min({es_pos, ee_pos, cs_pos});
                if (first != std::string::npos) {
                    if (first > 0) {
                        const std::string pre = buf_.substr(0, first);
                        // Don't emit pure whitespace sitting between consecutive tool calls or before </tool_calls>
                        if (!(calls_ > 0 && pre.find_first_not_of(" \t\r\n") == std::string::npos)) {
                            d.content += pre;
                        }
                        buf_.erase(0, first);
                    }
                    if (es_pos == first) {
                        buf_.erase(0, es_len);
                        continue;
                    }
                    if (ee_pos == first) {
                        buf_.erase(0, ee_len);
                        continue;
                    }
                    // Starts with <tool_call...>
                    buf_.erase(0, cs_len);
                    mode_ = Mode::Tool;
                    continue;
                }
            }
            const size_t hold = (final || !tools_on_) ? 0
                : held_back(buf_, {&tcs_start_, &kTcsStartPlain, &tcs_end_, &kTcsEndPlain, &tc_start_, &kTcStartPlain});
            if (buf_.size() > hold) {
                const std::string emit = buf_.substr(0, buf_.size() - hold);
                if (!(calls_ > 0 && emit.find_first_not_of(" \t\r\n") == std::string::npos)) {
                    d.content += emit;
                }
                buf_.erase(0, buf_.size() - hold);
            }
            break;
        }

        // Mode::Tool: accumulate until </tool_call:opensource> (or </tool_call>)
        const auto [e_pos, e_len] = find_tag(buf_, tc_end_, kTcEndPlain);
        if (e_pos == std::string::npos && !final) break;
        const std::string block = (e_pos == std::string::npos) ? buf_ : buf_.substr(0, e_pos);
        buf_.erase(0, (e_pos == std::string::npos) ? buf_.size() : (e_pos + e_len));
        auto call = parse_call(block);
        if (!call.name.empty()) {
            d.tool_calls.push_back(std::move(call));
            ++calls_;
        }
        mode_ = Mode::Content;
        if (buf_.empty()) break;
    }
    return d;
}

}  // namespace g2e
