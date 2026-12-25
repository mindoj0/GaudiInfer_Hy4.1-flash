// SPDX-License-Identifier: Apache-2.0
// Tencent Hy4.1-flash 0-Synapse Direct-SCAL Vision Tower (27L ViT-1152/4304/16H/72d + Perceive 2x2 Merger).
// Runs directly on Card 0's DirectRuntime (0.87 GiB BF16 HBM, 0 Synapse conflict, 0 Radeon wakeup).
#pragma once

#include "g2e/vision.hpp"
#include "g2e/weights.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace g2e {

class DirectRuntime;

struct Hy4VisionConfig {
    uint32_t layers = 27;
    uint32_t hidden_size = 1152;
    uint32_t intermediate_size = 4304;
    uint32_t num_attention_heads = 16;
    uint32_t head_dim = 72;
    float layer_norm_eps = 1e-6f;
    float rms_norm_eps = 1e-5f;
    uint32_t patch_size = 16;
    uint32_t spatial_merge_size = 2;
    uint32_t max_image_size = 2048;
    uint32_t position_edge = 128;
    uint32_t out_hidden_size = 3072;
    uint32_t min_pixels = 4096;
    uint32_t max_pixels = 4194304;
    std::array<float, 3> image_mean{{0.5f, 0.5f, 0.5f}};
    std::array<float, 3> image_std{{0.5f, 0.5f, 0.5f}};
    int32_t image_token_id = 120120;
    int32_t image_start_token_id = 120118;
    int32_t image_end_token_id = 120119;
    int32_t video_token_id = 120124;

    static Hy4VisionConfig from_pack(const WeightPack& pack);
};

// Exact match to HYV4VLImageProcessor:smart_resize (factor=32, min_pixels=4096, max_pixels=4194304).
std::pair<uint32_t, uint32_t> hy4_smart_resize(int height, int width, uint32_t factor = 32,
                                               uint32_t min_pixels = 4096,
                                               uint32_t max_pixels = 4194304);

// PIL-compatible Bicubic (Catmull-Rom a=-0.5, antialiased filterscale) RGB8 resize.
std::vector<uint8_t> hy4_resize_rgb_bicubic(const uint8_t* src, int src_w, int src_h, int dst_w, int dst_h);

// Self-contained FIPS-180-4 SHA-256 over image geometry + canonicalised F32 patch bytes.
std::array<uint8_t, 32> sha256_hy4_image(const VisionImage& img);

// RGB8 -> Hy4 VisionImage: smart_resize -> PIL bicubic -> ((u8/255)-mean)/std -> row-major [grid_h*grid_w, 768].
VisionImage preprocess_hy4_image(const uint8_t* rgb, int width, int height, const Hy4VisionConfig& cfg = {});

class Hy4Vision {
public:
    Hy4Vision(DirectRuntime& rt0, const WeightPack& pack);
    ~Hy4Vision();
    Hy4Vision(const Hy4Vision&) = delete;
    Hy4Vision& operator=(const Hy4Vision&) = delete;

    const Hy4VisionConfig& config() const;
    double last_ms() const;

    // Encode one preprocessed image on Card 0 Direct-SCAL -> returns Host BF16 [tokens * 3072]
    // where tokens = (grid_h/2) * (grid_w/2 + 1) (includes per-row perceive.image_newline!).
    std::vector<uint16_t> encode_to_host(const VisionImage& img);

    struct Impl;
private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace g2e
