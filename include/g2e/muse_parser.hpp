// Streaming parser for Muse-Glimmer-1.5-30B output (the response template of its tokenizer/HF converter,
// MUSE_GLIMMER_RESPONSE_TEMPLATE, after chat_template.jinja).
//
// The chat template's generation prompt is the bare `<|start|>assistant`; the model then emits a channel
// header ` to=<recipient><|message|>BODY` (or `<|start|>assistant to=<recipient><|message|>BODY` for
// subsequent channels):
//     to=self<|message|>...<|eom|>                  private reasoning -> ParserDelta::reasoning
//     to=commentary<|message|>...<|eom|>            user-visible intermediate update -> ParserDelta::content
//     to=user<|message|>...(<|eot|>|<|eom|>|EOF)    final answer -> ParserDelta::content
//     to=<fn><|message|>...(<|eom|>|<|eot|>|EOF)    ATEM tool call(s) -> ParserDelta::tool_calls
//
// Channel scoping is structural: while inside reasoning / commentary / user content only the channel
// close markers are watched, so a literal <atem:invoke> echoed in that text is never a tool call.
// Tool call bodies are buffered until the channel closes and then parsed (XML entities in attributes,
// JSON values parsed unless the tools schema declares the parameter type "string").
#pragma once

#include <nlohmann/json.hpp>

#include "g2e/qwen3_parser.hpp"  // ParserDelta, ToolCallOut, random_id

#include <string>

namespace g2e {

class MuseParser {
public:
    explicit MuseParser(bool parse_reasoning = true, nlohmann::ordered_json tools = nullptr);
    ParserDelta feed(const std::string& text, bool final);
    int tool_calls_seen() const { return calls_; }

private:
    enum class State { Header, Reasoning, Commentary, User, Tool };

    bool parse_reasoning_ = true;
    nlohmann::ordered_json tools_;
    State state_ = State::Header;
    std::string buf_;
    std::string recipient_;
    std::string tool_body_;
    // Markdown fence tracker (mirrors the official framing.py FenceTracker) for channel bodies.
    char fence_marker_ = 0;  // 0 = no fence, '`' or '~' inside an open fence
    size_t fence_width_ = 3;
    size_t line_indent_ = 0;  // columns of leading whitespace on the current line (capped by scan rules)
    bool seen_channel_ = false;
    int calls_ = 0;
};

}  // namespace g2e
