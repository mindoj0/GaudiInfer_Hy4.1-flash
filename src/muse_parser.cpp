#include "g2e/muse_parser.hpp"

#include <algorithm>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

namespace g2e {

namespace {

const std::string kStart = "<|start|>";
const std::string kMessage = "<|message|>";
const std::string kEom = "<|eom|>";
const std::string kEot = "<|eot|>";
const std::string kEndOfText = "<|end_of_text|>";
const std::string kAssistant = "assistant";
const std::string kTo = "to=";
const std::string kInvokeOpen = "<atem:invoke";
const std::string kInvokeClose = "</atem:invoke>";
const std::string kParamOpen = "<atem:parameter";
const std::string kParamClose = "</atem:parameter>";

bool is_space(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

size_t skip_ws(const std::string& s, size_t i) {
    while (i < s.size() && is_space(s[i])) ++i;
    return i;
}

bool starts_with(const std::string& s, size_t i, const std::string& t) {
    return i <= s.size() && s.size() - i >= t.size() && s.compare(i, t.size(), t) == 0;
}

std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && is_space(s[a])) ++a;
    size_t b = s.size();
    while (b > a && is_space(s[b - 1])) --b;
    return s.substr(a, b - a);
}

bool is_all_ws(const std::string& s) {
    for (char c : s)
        if (!is_space(c)) return false;
    return true;
}

bool is_ident_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
           c == '_' || c == '-';
}

void strip_control_markers(const std::string& s, std::string& out) {
    const std::string* markers[] = {&kEom, &kEot, &kEndOfText, &kStart};
    for (size_t i = 0; i < s.size();) {
        bool skipped = false;
        for (const std::string* m : markers) {
            if (starts_with(s, i, *m)) {
                i += m->size();
                skipped = true;
                break;
            }
        }
        if (!skipped) out.push_back(s[i++]);
    }
}

// match a literal at i: 1 matched (i advanced), 0 need more bytes, -1 mismatch
int match_literal(const std::string& s, size_t& i, const std::string& lit) {
    if (i >= s.size()) return 0;
    const size_t avail = s.size() - i;
    const size_t n = std::min(avail, lit.size());
    if (s.compare(i, n, lit, 0, n) != 0) return -1;
    if (avail < lit.size()) return 0;
    i += lit.size();
    return 1;
}

enum class HeaderKind { NeedMore, Matched, Invalid, Skip };
struct HeaderResult {
    HeaderKind kind = HeaderKind::NeedMore;
    size_t consumed = 0;
    std::string recipient;
};

// Grammar of a channel header:
//   ws* ( "<|start|>" ws* "assistant" )? ws* "to=" recipient "<|message|>"
// Stray close markers (<|eom|>, <|eot|>, <|end_of_text|>) before a header are consumed and skipped.
HeaderResult parse_header(const std::string& buf) {
    size_t i = skip_ws(buf, 0);
    if (i >= buf.size()) return {HeaderKind::NeedMore, 0, {}};

    // stray channel-close markers at header position
    for (const std::string* m : {&kEom, &kEot, &kEndOfText}) {
        const size_t avail = buf.size() - i;
        const size_t n = std::min(avail, m->size());
        if (buf.compare(i, n, *m, 0, n) != 0) continue;
        if (avail >= m->size()) return {HeaderKind::Skip, i + m->size(), {}};
        return {HeaderKind::NeedMore, 0, {}};
    }
    // partial prefix of <|start|> (all markers start with "<|", so this also covers earlier partials)
    {
        const size_t avail = buf.size() - i;
        if (avail < kStart.size() && buf.compare(i, avail, kStart, 0, avail) == 0)
            return {HeaderKind::NeedMore, 0, {}};
    }
    if (starts_with(buf, i, kStart)) {
        i += kStart.size();
        i = skip_ws(buf, i);
        if (i >= buf.size()) return {HeaderKind::NeedMore, 0, {}};
        const int r = match_literal(buf, i, kAssistant);
        if (r < 0) return {HeaderKind::Invalid, 0, {}};
        if (r == 0) return {HeaderKind::NeedMore, 0, {}};
        i = skip_ws(buf, i);
        if (i >= buf.size()) return {HeaderKind::NeedMore, 0, {}};
    }
    {
        const int r = match_literal(buf, i, kTo);
        if (r < 0) return {HeaderKind::Invalid, 0, {}};
        if (r == 0) return {HeaderKind::NeedMore, 0, {}};
    }
    const size_t recip_start = i;
    const size_t msg_pos = buf.find(kMessage, i);
    if (msg_pos != std::string::npos) {
        const std::string raw_recipient = buf.substr(recip_start, msg_pos - recip_start);
        if (raw_recipient.find('\r') != std::string::npos ||
            raw_recipient.find('\n') != std::string::npos)
            return {HeaderKind::Invalid, 0, {}};
        std::string recipient = trim_ws(raw_recipient);
        // Optional ` constrain=<ident>` suffix (framing.py HEADER_RE `(?: constrain=[a-zA-Z0-9_-]+)?`).
        static const std::string kConstrain = " constrain";
        const size_t cpos = recipient.find(kConstrain);
        if (cpos != std::string::npos) {
            const size_t eq = cpos + kConstrain.size();
            if (eq >= recipient.size() || recipient[eq] != '=') return {HeaderKind::Invalid, 0, {}};
            const std::string ident = recipient.substr(eq + 1);
            if (ident.empty()) return {HeaderKind::Invalid, 0, {}};
            for (char ch : ident)
                if (!is_ident_char(ch)) return {HeaderKind::Invalid, 0, {}};
            recipient = trim_ws(recipient.substr(0, cpos));
        }
        if (recipient.empty() || recipient.find('<') != std::string::npos)
            return {HeaderKind::Invalid, 0, {}};
        return {HeaderKind::Matched, msg_pos + kMessage.size(), std::move(recipient)};
    }
    // no complete <|message|> yet: validate that the recipient region can still become a header
    for (size_t j = recip_start; j < buf.size(); ++j) {
        if (buf[j] == '<') {
            const size_t avail = buf.size() - j;
            if (avail < kMessage.size() && kMessage.compare(0, avail, buf, j, avail) == 0)
                return {HeaderKind::NeedMore, 0, {}};
            return {HeaderKind::Invalid, 0, {}};
        }
        if (buf[j] == '\r' || buf[j] == '\n') return {HeaderKind::Invalid, 0, {}};
    }
    return {HeaderKind::NeedMore, 0, {}};
}

std::string xml_unescape(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        if (s[i] == '&') {
            if (s.compare(i, 5, "&amp;") == 0) { out.push_back('&'); i += 5; continue; }
            if (s.compare(i, 6, "&quot;") == 0) { out.push_back('"'); i += 6; continue; }
            if (s.compare(i, 5, "&#39;") == 0) { out.push_back('\''); i += 5; continue; }
            if (s.compare(i, 4, "&lt;") == 0) { out.push_back('<'); i += 4; continue; }
            if (s.compare(i, 4, "&gt;") == 0) { out.push_back('>'); i += 4; continue; }
            if (s.compare(i, 6, "&apos;") == 0) { out.push_back('\''); i += 6; continue; }
        }
        out.push_back(s[i++]);
    }
    return out;
}

// find the '>' closing a tag, ignoring '>' inside quoted attribute values
bool find_tag_end(const std::string& s, size_t start, size_t& end) {
    char quote = 0;
    for (size_t i = start; i < s.size(); ++i) {
        const char c = s[i];
        if (quote) {
            if (c == quote) quote = 0;
        } else if (c == '"' || c == '\'') {
            quote = c;
        } else if (c == '>') {
            end = i;
            return true;
        }
    }
    return false;
}

bool extract_attr(const std::string& attrs, const std::string& attr, std::string& out) {
    // Scan complete attributes so that key names inside quoted attribute values are never matched.
    const size_t n = attrs.size();
    size_t i = 0;
    while (i < n) {
        while (i < n && is_space(attrs[i])) ++i;
        if (i >= n) break;
        const size_t name_start = i;
        while (i < n && !is_space(attrs[i]) && attrs[i] != '=' && attrs[i] != '>' &&
               attrs[i] != '/' && attrs[i] != '"' && attrs[i] != '\'')
            ++i;
        const std::string name = attrs.substr(name_start, i - name_start);
        while (i < n && is_space(attrs[i])) ++i;
        if (i >= n || attrs[i] != '=') {
            if (i == name_start) ++i;
            continue;
        }
        ++i;  // consume '='
        while (i < n && is_space(attrs[i])) ++i;
        if (i >= n) return false;
        std::string value;
        if (attrs[i] == '"' || attrs[i] == '\'') {
            const char q = attrs[i++];
            const size_t e = attrs.find(q, i);
            if (e == std::string::npos) return false;
            value = xml_unescape(attrs.substr(i, e - i));
            i = e + 1;
        } else {
            const size_t val_start = i;
            while (i < n && !is_space(attrs[i]) && attrs[i] != '>') ++i;
            value = xml_unescape(attrs.substr(val_start, i - val_start));
        }
        if (!name.empty() && name == attr) {
            out = std::move(value);
            return true;
        }
    }
    return false;
}

bool schema_type_is_string(const nlohmann::ordered_json& schema) {
    if (!schema.is_object() || !schema.contains("type")) return false;
    const auto& t = schema["type"];
    if (t.is_string()) return t.get<std::string>() == "string";
    if (t.is_array()) {
        for (const auto& item : t)
            if (item.is_string() && item.get<std::string>() == "string") return true;
    }
    return false;
}

bool schema_type_allows_null(const nlohmann::ordered_json& schema) {
    if (!schema.is_object() || !schema.contains("type")) return false;
    const auto& t = schema["type"];
    if (t.is_string()) return t.get<std::string>() == "null";
    if (t.is_array()) {
        for (const auto& item : t)
            if (item.is_string() && item.get<std::string>() == "null") return true;
    }
    return false;
}

bool function_schema_param_kind(const nlohmann::ordered_json& fn, const std::string& key, bool& allows_null) {
    allows_null = false;
    if (!fn.is_object() || !fn.contains("parameters")) return false;
    const auto& params = fn["parameters"];
    if (!params.is_object() || !params.contains("properties")) return false;
    const auto& props = params["properties"];
    if (!props.is_object() || !props.contains(key)) return false;
    const auto& schema = props[key];
    allows_null = schema_type_allows_null(schema);
    return schema_type_is_string(schema);
}

bool tools_specify_string_param(const nlohmann::ordered_json& tools, const std::string& fn_name,
                                const std::string& key, bool& allows_null) {
    allows_null = false;
    if (!tools.is_array()) return false;
    auto member_fn = [](const nlohmann::ordered_json& member) -> const nlohmann::ordered_json* {
        if (!member.is_object()) return nullptr;
        if (member.contains("function") && member["function"].is_object()) return &member["function"];
        return &member;
    };
    // Prefer an exact unqualified top-level function match over a namespace member match.
    for (const auto& entry : tools) {
        if (!entry.is_object()) continue;
        if (entry.contains("tools") && entry["tools"].is_array()) continue;
        const nlohmann::ordered_json* fn = member_fn(entry);
        if (fn == nullptr || !fn->is_object()) continue;
        const std::string name = fn->value("name", std::string());
        if (!name.empty() && name == fn_name) {
            return function_schema_param_kind(*fn, key, allows_null);
        }
    }
    bool is_string = false;
    auto check_member = [&](const nlohmann::ordered_json& member, const std::string& ns) {
        const nlohmann::ordered_json* fn = member_fn(member);
        if (fn == nullptr || !fn->is_object()) return;
        const std::string name = fn->value("name", std::string());
        if (name.empty()) return;
        const bool matches = fn_name == name || (!ns.empty() && fn_name == ns + "." + name);
        if (!matches) return;
        bool member_allows_null = false;
        if (function_schema_param_kind(*fn, key, member_allows_null)) {
            is_string = true;
            if (member_allows_null) allows_null = true;
        }
    };
    for (const auto& entry : tools) {
        if (!entry.is_object()) continue;
        if (entry.contains("tools") && entry["tools"].is_array()) {
            const std::string ns = entry.value("name", std::string());
            for (const auto& member : entry["tools"]) check_member(member, ns);
        } else {
            check_member(entry, std::string());
        }
    }
    return is_string;
}

nlohmann::ordered_json parse_param_value(const std::string& raw, bool force_string, bool allows_null) {
    if (force_string) {
        if (allows_null && raw == "null") return nlohmann::ordered_json(nullptr);
        return nlohmann::ordered_json(raw);
    }
    auto parsed = nlohmann::ordered_json::parse(raw, nullptr, false);
    if (parsed.is_discarded()) return nlohmann::ordered_json(raw);
    return parsed;
}

const nlohmann::ordered_json* entry_function(const nlohmann::ordered_json& member) {
    if (!member.is_object()) return nullptr;
    if (member.contains("function") && member["function"].is_object()) return &member["function"];
    return &member;
}

bool is_namespace_entry(const nlohmann::ordered_json& entry) {
    return entry.is_object() && entry.contains("tools") && entry["tools"].is_array();
}

// True if fn_name is directly declared either as a flat function name or as a namespace-qualified
// `ns.member_name`.
bool tool_name_declared(const nlohmann::ordered_json& tools, const std::string& fn_name) {
    if (!tools.is_array()) return false;
    for (const auto& entry : tools) {
        if (!entry.is_object()) continue;
        if (is_namespace_entry(entry)) {
            const std::string ns = entry.value("name", std::string());
            for (const auto& member : entry["tools"]) {
                const nlohmann::ordered_json* fn = entry_function(member);
                if (fn == nullptr || !fn->is_object()) continue;
                const std::string name = fn->value("name", std::string());
                if (name.empty()) continue;
                const std::string qualified = ns.empty() ? name : ns + "." + name;
                if (fn_name == qualified) return true;
            }
        } else {
            const nlohmann::ordered_json* fn = entry_function(entry);
            if (fn == nullptr || !fn->is_object()) continue;
            const std::string name = fn->value("name", std::string());
            if (!name.empty() && fn_name == name) return true;
        }
    }
    return false;
}

// Official atem.py `wire_tool_name(key) == name` fallback: when a qualified `flat.flat` name is not
// itself declared, resolve it to the uniquely declared flat tool `flat`.
std::string resolve_tool_name(const nlohmann::ordered_json& tools, const std::string& fn_name) {
    if (!tools.is_array() || tools.empty()) return fn_name;
    if (tool_name_declared(tools, fn_name)) return fn_name;
    std::string match;
    bool multiple = false;
    for (const auto& entry : tools) {
        if (!entry.is_object()) continue;
        if (is_namespace_entry(entry)) continue;
        const nlohmann::ordered_json* fn = entry_function(entry);
        if (fn == nullptr || !fn->is_object()) continue;
        const std::string name = fn->value("name", std::string());
        if (name.empty() || name.find('.') != std::string::npos) continue;
        if (name + "." + name == fn_name) {
            if (match.empty()) match = name;
            else if (match != name) multiple = true;
        }
    }
    if (!match.empty() && !multiple) return match;
    return fn_name;
}

// find tag_name at a valid tag-name boundary (whitespace, '>' or '/')
bool find_open_tag(const std::string& s, const std::string& tag, size_t start, size_t& pos) {
    size_t from = start;
    while (true) {
        const size_t p = s.find(tag, from);
        if (p == std::string::npos) return false;
        const size_t after = p + tag.size();
        if (after < s.size()) {
            const char c = s[after];
            if (is_space(c) || c == '>' || c == '/') {
                pos = p;
                return true;
            }
        }
        from = p + 1;
    }
}

void parse_tool_body(const std::string& body, const std::string& recipient,
                     const nlohmann::ordered_json& tools,
                     std::vector<ToolCallOut>& out, int& calls) {
    size_t search = 0;
    while (true) {
        size_t open = 0;
        if (!find_open_tag(body, kInvokeOpen, search, open)) break;
        size_t tag_end = 0;
        if (!find_tag_end(body, open, tag_end)) break;
        const std::string invoke_attrs = body.substr(open + kInvokeOpen.size(), tag_end - (open + kInvokeOpen.size()));
        std::string fn_name;
        extract_attr(invoke_attrs, "name", fn_name);
        if (fn_name.empty()) fn_name = recipient;
        const size_t close = body.find(kInvokeClose, tag_end + 1);
        const size_t inner_end = close == std::string::npos ? body.size() : close;
        const std::string inner = body.substr(tag_end + 1, inner_end - (tag_end + 1));
        search = close == std::string::npos ? body.size() : close + kInvokeClose.size();
        if (fn_name.empty()) continue;
        fn_name = resolve_tool_name(tools, fn_name);

        nlohmann::ordered_json args = nlohmann::ordered_json::object();
        size_t p = 0;
        while (true) {
            size_t po = 0;
            if (!find_open_tag(inner, kParamOpen, p, po)) break;
            size_t pte = 0;
            if (!find_tag_end(inner, po, pte)) break;
            const std::string param_attrs = inner.substr(po + kParamOpen.size(), pte - (po + kParamOpen.size()));
            std::string key;
            extract_attr(param_attrs, "name", key);
            const size_t pclose = inner.find(kParamClose, pte + 1);
            size_t val_end = 0;
            size_t next = 0;
            if (pclose != std::string::npos) {
                val_end = pclose;
                next = pclose + kParamClose.size();
            } else {
                const size_t np = inner.find(kParamOpen, pte + 1);
                val_end = np == std::string::npos ? inner.size() : np;
                next = val_end;
            }
            if (!key.empty()) {
                const std::string raw = inner.substr(pte + 1, val_end - (pte + 1));
                bool allows_null = false;
                const bool force_string = tools_specify_string_param(tools, fn_name, key, allows_null);
                args[key] = parse_param_value(raw, force_string, allows_null);
            }
            if (next <= p) break;
            p = next;
        }
        ToolCallOut call;
        call.id = random_id("call_");
        call.name = fn_name;
        call.arguments = args.dump(-1, ' ', false, nlohmann::ordered_json::error_handler_t::replace);
        out.push_back(std::move(call));
        ++calls;
    }
}

bool is_horizontal_space(char c) {
    return c == ' ' || c == '\t' || c == '\r';
}

// Apply the FenceTracker._line decision for the fence run starting at pos.
// Mirrors framing.py: an opening fence is >= 3 backticks/tildes (a backtick info string may not contain
// another backtick); a closing fence matches the opening marker, has run >= opening width and only
// horizontal whitespace before line end or a channel close marker.
void apply_fence_line(const std::string& buf, size_t pos, char& fence_marker, size_t& fence_width) {
    size_t line_end = buf.find('\n', pos);
    if (line_end == std::string::npos) line_end = buf.size();
    size_t run = pos;
    while (run < line_end && buf[run] == buf[pos]) ++run;
    const size_t run_len = run - pos;
    size_t suffix_end = line_end;
    const std::string* close_markers[] = {&kEom, &kEot, &kEndOfText};
    for (const std::string* m : close_markers) {
        const size_t p = buf.find(*m, run);
        if (p != std::string::npos && p < suffix_end) suffix_end = p;
    }
    const char fc = buf[pos];
    const size_t backtick = buf.find('`', run);
    const bool suffix_has_backtick = backtick != std::string::npos && backtick < suffix_end;
    bool suffix_ws_only = true;
    for (size_t j = run; j < suffix_end; ++j) {
        if (!is_horizontal_space(buf[j])) {
            suffix_ws_only = false;
            break;
        }
    }
    if (fence_marker == 0) {
        if (run_len >= 3 && (fc == '~' || !suffix_has_backtick)) {
            fence_marker = fc;
            fence_width = run_len;
        }
    } else if (fc == fence_marker && run_len >= fence_width && suffix_ws_only) {
        fence_marker = 0;
    }
}

struct BodyScan {
    bool closed = false;
    size_t consumed = 0;
};

// Scan a channel body up to a close marker (<|eom|>, <|eot|>, <|end_of_text|>) that is not inside an
// open Markdown fence. `<|start|>` is never a body-close marker. Incomplete close markers and fence
// lines that cannot yet be classified are left in buf_ (hold-back) so streaming output matches oneshot.
BodyScan scan_body(const std::string& buf, bool final, char& fence_marker, size_t& fence_width, size_t& indent,
                   std::string& out, bool append_out) {
    const std::string* close_markers[] = {&kEom, &kEot, &kEndOfText};
    const size_t n = buf.size();
    size_t i = 0;
    auto emit = [&](char c) {
        if (append_out) out.push_back(c);
    };
    while (i < n) {
        const char c = buf[i];
        if (fence_marker == 0 && c == '<') {
            const size_t avail = n - i;
            const std::string* matched = nullptr;
            bool partial = false;
            for (const std::string* m : close_markers) {
                const size_t take = std::min(avail, m->size());
                if (buf.compare(i, take, *m, 0, take) != 0) continue;
                if (avail >= m->size()) {
                    matched = m;
                    break;
                }
                partial = true;
            }
            if (matched != nullptr) return {true, i + matched->size()};
            if (partial && !final) return {false, i};
        }
        if (indent <= 3 && (c == '`' || c == '~')) {
            bool hold = false;
            if (!final) {
                size_t end = i;
                while (end < n && buf[end] == c) ++end;
                if (!(end - i < 3 && end < n)) {
                    const bool has_nl = buf.find('\n', end) != std::string::npos;
                    if (!has_nl) {
                        bool has_close = false;
                        for (const std::string* m : close_markers) {
                            if (buf.find(*m, end) != std::string::npos) {
                                has_close = true;
                                break;
                            }
                        }
                        if (!has_close) hold = true;
                    }
                }
            }
            if (hold) return {false, i};
            apply_fence_line(buf, i, fence_marker, fence_width);
            indent = 4;
            emit(c);
            ++i;
            continue;
        }
        if (c == '\n') {
            indent = 0;
        } else if ((c == ' ' || c == '\t') && indent <= 3) {
            if (c == ' ') indent += 1;
            else indent += 4 - (indent % 4);
        } else {
            indent = 4;
        }
        emit(c);
        ++i;
    }
    return {false, i};
}

}  // namespace

MuseParser::MuseParser(bool parse_reasoning, nlohmann::ordered_json tools)
    : parse_reasoning_(parse_reasoning), tools_(std::move(tools)) {}

ParserDelta MuseParser::feed(const std::string& text, bool final) {
    buf_ += text;
    ParserDelta d;
    while (true) {
        if (state_ == State::Header) {
            const HeaderResult hr = parse_header(buf_);
            if (hr.kind == HeaderKind::Skip) {
                buf_.erase(0, hr.consumed);
                continue;
            }
            if (hr.kind == HeaderKind::Matched) {
                buf_.erase(0, hr.consumed);
                recipient_ = hr.recipient;
                seen_channel_ = true;
                tool_body_.clear();
                fence_marker_ = 0;
                fence_width_ = 3;
                line_indent_ = 0;
                if (recipient_ == "self") state_ = State::Reasoning;
                else if (recipient_ == "commentary") state_ = State::Commentary;
                else if (recipient_ == "user") state_ = State::User;
                else state_ = State::Tool;
                continue;
            }
            if (hr.kind == HeaderKind::Invalid) {
                // A body-close <|start|> that does not begin a valid channel header must not be kept at the
                // front while falling back to content (it would be seen as the same marker again).
                const size_t ws = skip_ws(buf_, 0);
                if (starts_with(buf_, ws, kStart)) buf_.erase(0, ws + kStart.size());
                tool_body_.clear();
                fence_marker_ = 0;
                fence_width_ = 3;
                line_indent_ = 0;
                state_ = State::User;  // plain-text fallback
                continue;
            }
            if (!final) break;
            // Trailing whitespace after a channel at EOF is not content.
            if (seen_channel_ && is_all_ws(buf_)) {
                buf_.clear();
                break;
            }
            // final in Header without a complete `to=...<|message|>` prefix: emit plain content,
            // stripping stray close markers
            strip_control_markers(buf_, d.content);
            buf_.clear();
            break;
        }
        if (state_ == State::Reasoning || state_ == State::Commentary || state_ == State::User) {
            const bool drop = state_ == State::Reasoning && !parse_reasoning_;
            std::string& out = state_ == State::Reasoning ? d.reasoning : d.content;
            std::string dropped;
            const BodyScan r = scan_body(buf_, final, fence_marker_, fence_width_, line_indent_,
                                         drop ? dropped : out, !drop);
            buf_.erase(0, r.consumed);
            if (r.closed) {
                state_ = State::Header;
                continue;
            }
            break;
        }
        // Tool body: buffer until the channel close marker (or EOF at final)
        {
            const BodyScan r = scan_body(buf_, final, fence_marker_, fence_width_, line_indent_, tool_body_, true);
            buf_.erase(0, r.consumed);
            if (r.closed) {
                parse_tool_body(tool_body_, recipient_, tools_, d.tool_calls, calls_);
                tool_body_.clear();
                state_ = State::Header;
                continue;
            }
            if (final) {
                parse_tool_body(tool_body_, recipient_, tools_, d.tool_calls, calls_);
                tool_body_.clear();
                state_ = State::Header;
                continue;
            }
            break;
        }
    }
    return d;
}

}  // namespace g2e
