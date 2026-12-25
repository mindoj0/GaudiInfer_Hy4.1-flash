// SPDX-License-Identifier: Apache-2.0
// Streaming reasoning & XML tool-call parser for Tencent Hy4.1-flash (HYV4FlashForConditionalGeneration).
// Matches vllm/tool_parsers/hy_v4_tool_parser.py and Hy4.1-flash chat_template.jinja:
//   - Reasoning: <think:opensource> ... </think:opensource> (also accepts unsuffixed <think>...</think>)
//   - Tool calls:
//       <tool_calls:opensource>
//         <tool_call:opensource>NAME
//           <arg_key:opensource>KEY</arg_key:opensource><arg_value:opensource>VAL</arg_value:opensource>
//         </tool_call:opensource>
//       </tool_calls:opensource>
//     (also accepts bare <tool_call:opensource> or unsuffixed <tool_calls>/<tool_call>/<arg_key>/<arg_value>).
#pragma once

#include "g2e/qwen3_parser.hpp"

#include <nlohmann/json.hpp>

#include <string>

namespace g2e {

class Hy4Parser {
public:
    Hy4Parser(bool reasoning, bool thinking_enabled, const nlohmann::ordered_json& tools,
              std::string suffix = ":opensource");
    ParserDelta feed(const std::string& text, bool final);
    int tool_calls_seen() const { return calls_; }

private:
    enum class Mode { Reasoning, Content, Tool };
    ToolCallOut parse_call(const std::string& block) const;

    Mode mode_;
    bool tools_on_;
    nlohmann::ordered_json tools_;
    std::string buf_;
    int calls_ = 0;

    std::string think_start_, think_end_;
    std::string tcs_start_, tcs_end_;
    std::string tc_start_, tc_end_;
    std::string ak_start_, ak_end_;
    std::string av_start_, av_end_;
};

}  // namespace g2e
