// Shared sampling parameters and generation result types (model-independent).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace g2e {

struct SamplingParams {
    float temperature = 1.0f;  // <= 1e-5: greedy
    float top_p = 1.0f;
    int top_k = 0;             // 0: off
    float min_p = 0.0f;
    int64_t seed = -1;
    uint32_t max_tokens = 16;
    std::vector<int32_t> stop_token_ids;  // extra stop tokens (reported as stop_reason)
    bool ignore_eos = false;
    bool greedy() const { return temperature <= 1e-5f; }
};

struct GenerationResult {
    std::vector<int32_t> tokens;    // generated tokens (a stop token included)
    std::string finish = "length";  // "stop" | "length" | "abort"
    int32_t stop_token = -1;        // the extra stop token that ended it (-1: none or an EOS token)
    uint32_t prompt_tokens = 0, reused_tokens = 0;
    double prompt_ms = 0, decode_ms = 0;
    uint32_t rounds = 0, drafts_offered = 0, drafts_accepted = 0;
};

}  // namespace g2e
