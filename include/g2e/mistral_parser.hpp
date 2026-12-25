// SPDX-License-Identifier: Apache-2.0
// Streaming parser for Mistral 5 (Tekken v13+/v15) output:
//   - Reasoning blocks: [THINK] ... [/THINK] -> ParserDelta::reasoning
//   - Tool calls:       [TOOL_CALLS]func_name([CALL_ID]id)?[ARGS]{...} (or func_name{...}) -> ParserDelta::tool_calls
//   - Regular text:     -> ParserDelta::content
#pragma once

#include "g2e/qwen3_parser.hpp"  // ParserDelta, ToolCallOut

#include <string>

namespace g2e {

class MistralParser {
public:
    explicit MistralParser(bool parse_reasoning = true) : parse_reasoning_(parse_reasoning) {}
    ParserDelta feed(const std::string& text, bool final);
    int tool_calls_seen() const { return calls_; }

private:
    enum class State { Content, Reasoning, ToolName, ToolCallId, ToolArgs };
    void flush_tool(ParserDelta& d);

    bool parse_reasoning_ = true;
    State state_ = State::Content;
    std::string buf_, tool_name_, tool_id_, tool_args_;
    int calls_ = 0;
};

}  // namespace g2e
