// SPDX-License-Identifier: Apache-2.0
#include "g2e/mistral_parser.hpp"

#include <algorithm>
#include <random>

namespace g2e {

namespace {
const std::string kThinkStart = "[THINK]";
const std::string kThinkEnd   = "[/THINK]";
const std::string kToolCalls  = "[TOOL_CALLS]";
const std::string kArgs       = "[ARGS]";
const std::string kCallId     = "[CALL_ID]";
const std::string kEos        = "</s>";

size_t held_back(const std::string& s) {
    static const std::string* tags[] = {&kThinkStart, &kThinkEnd, &kToolCalls, &kArgs, &kCallId, &kEos};
    size_t best = 0;
    for (const auto* t : tags) {
        const size_t lim = std::min(s.size(), t->size() - 1);
        for (size_t n = lim; n > best; --n) {
            if (s.compare(s.size() - n, n, *t, 0, n) == 0) {
                best = n;
                break;
            }
        }
    }
    return best;
}

std::string mistral_call_id() {
    static constexpr char kChars[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    thread_local std::mt19937_64 rng(std::random_device{}());
    std::uniform_int_distribution<size_t> dist(0, sizeof(kChars) - 2);
    std::string id(9, '0');
    for (char& c : id) c = kChars[dist(rng)];
    return id;
}

std::string trim_ws(std::string s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) s.erase(s.begin());
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) s.pop_back();
    return s;
}
}  // namespace

void MistralParser::flush_tool(ParserDelta& d) {
    const std::string name = trim_ws(tool_name_);
    if (!name.empty()) {
        ToolCallOut c;
        const std::string cid = trim_ws(tool_id_);
        c.id = cid.empty() ? mistral_call_id() : cid;
        c.name = name;
        const std::string args = trim_ws(tool_args_);
        c.arguments = args.empty() ? "{}" : args;
        d.tool_calls.push_back(std::move(c));
        ++calls_;
    }
    tool_name_.clear();
    tool_id_.clear();
    tool_args_.clear();
}

ParserDelta MistralParser::feed(const std::string& text, bool final) {
    ParserDelta d;
    buf_ += text;

    auto starts = [&](const std::string& t) {
        return buf_.size() >= t.size() && buf_.compare(0, t.size(), t) == 0;
    };

    while (!buf_.empty()) {
        // Find earliest '[' or '<' (or '{' when in ToolName)
        size_t pos = std::string::npos;
        auto scan_ch = [&](char ch) {
            const size_t p = buf_.find(ch);
            if (p != std::string::npos && p < pos) pos = p;
        };
        scan_ch('[');
        scan_ch('<');
        if (state_ == State::ToolName) scan_ch('{');

        auto emit_plain = [&](const std::string& chunk) {
            if (chunk.empty()) return;
            switch (state_) {
                case State::Content:    d.content += chunk; break;
                case State::Reasoning:  d.reasoning += chunk; break;
                case State::ToolName:   tool_name_ += chunk; break;
                case State::ToolCallId: tool_id_ += chunk; break;
                case State::ToolArgs:   tool_args_ += chunk; break;
            }
        };

        if (pos == std::string::npos) {
            emit_plain(buf_);
            buf_.clear();
            break;
        }
        if (pos > 0) {
            emit_plain(buf_.substr(0, pos));
            buf_.erase(0, pos);
        }

        // Now buf_[0] is '[', '<', or '{' (in ToolName)
        if (state_ == State::ToolName && buf_[0] == '{') {
            state_ = State::ToolArgs;
            tool_args_.push_back('{');
            buf_.erase(0, 1);
            continue;
        }
        if (starts(kThinkStart)) {
            buf_.erase(0, kThinkStart.size());
            if (parse_reasoning_ && state_ == State::Content) state_ = State::Reasoning;
            continue;
        }
        if (starts(kThinkEnd)) {
            buf_.erase(0, kThinkEnd.size());
            if (state_ == State::Reasoning) state_ = State::Content;
            continue;
        }
        if (starts(kToolCalls)) {
            buf_.erase(0, kToolCalls.size());
            if (state_ == State::ToolName || state_ == State::ToolCallId || state_ == State::ToolArgs) {
                flush_tool(d);
            }
            state_ = State::ToolName;
            tool_name_.clear();
            tool_id_.clear();
            tool_args_.clear();
            continue;
        }
        if (starts(kCallId)) {
            buf_.erase(0, kCallId.size());
            if (state_ == State::ToolName) state_ = State::ToolCallId;
            continue;
        }
        if (starts(kArgs)) {
            buf_.erase(0, kArgs.size());
            if (state_ == State::ToolName || state_ == State::ToolCallId) state_ = State::ToolArgs;
            continue;
        }
        if (starts(kEos)) {
            buf_.erase(0, kEos.size());
            continue;
        }

        // Could buf_ be an incomplete prefix of a known marker?
        if (!final && held_back(buf_) == buf_.size()) break;

        // Literal '[' or '<'
        emit_plain(buf_.substr(0, 1));
        buf_.erase(0, 1);
    }

    if (final && (state_ == State::ToolName || state_ == State::ToolCallId || state_ == State::ToolArgs)) {
        flush_tool(d);
        state_ = State::Content;
    }
    return d;
}

}  // namespace g2e
