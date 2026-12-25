// Muse-Glimmer-1.5-30B canonical video processor public structures and helpers.
//
// This header intentionally contains only standard-library types so that lightweight server translation
// units can include it without pulling in device/runtime or other model headers.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace g2e {

struct MuseVideo {
    uint32_t grid_t = 0, grid_h = 0, grid_w = 0;  // grid_t = temporal frame pairs
    uint32_t resized_h = 0, resized_w = 0, tokens_per_group = 0;
    std::vector<double> pair_timestamps;               // seconds, length grid_t
    std::vector<float> patches;                        // [grid_t * grid_h * grid_w, pt*C*ps*ps]
    std::vector<std::array<uint8_t, 32>> group_hashes; // per-pair SHA-256, length grid_t
    uint32_t total_tokens() const { return grid_t * tokens_per_group; }
};

struct MuseVideoSamplePlan {
    std::vector<uint32_t> frame_indices;
    std::vector<double> pair_timestamps;
};

struct MuseVideoDecodeOptions {
    uint32_t max_tokens = 256;
    uint32_t patch_size = 14;
    uint32_t merge_size = 2;
    uint32_t patch_temporal = 2;
    uint32_t video_compression_ratio = 4;
    double target_fps = 2.0;
    uint32_t max_frames = 600;
    uint64_t max_encoded_bytes = 100ull << 20;
    uint32_t max_source_frames = 108000;
    int timeout_seconds = 180;
    const std::atomic<bool>* cancel = nullptr;
};

MuseVideoSamplePlan muse_sample_video_indices(uint32_t frame_count, double duration_s,
                                             double target_fps = 2.0, uint32_t max_frames = 600,
                                             uint32_t patch_temporal = 2);

std::string muse_format_video_timestamp(double ts_seconds);

std::array<uint8_t, 32> sha256_muse_video_group(uint32_t grid_h, uint32_t grid_w, uint32_t resized_h,
                                                uint32_t resized_w, uint32_t tokens_per_group,
                                                const float* pair_patches, size_t pair_patch_floats,
                                                char tag = 'V');

MuseVideo preprocess_muse_video_frames(const std::vector<const uint8_t*>& rgb_frames, int width, int height,
                                       const std::vector<double>& pair_timestamps = {},
                                       uint32_t max_tokens = 256, uint32_t patch_size = 14,
                                       uint32_t merge_size = 2, uint32_t patch_temporal = 2,
                                       uint32_t video_compression_ratio = 4, double default_fps = 2.0,
                                       const std::atomic<bool>* cancel = nullptr);

MuseVideo decode_muse_video_bytes(const uint8_t* data, size_t size,
                                  const MuseVideoDecodeOptions& opt = {});

}  // namespace g2e
