#pragma once

#include <filesystem>

namespace coin_washer {

/// Configuration parameters for the coin and washer pipeline.
struct PipelineConfig {
    /// Uniform scale factor applied to the input image before processing (> 0).
    double resize_scale = 0.5;
    /// CLAHE clip limit (> 0).
    double clahe_clip_limit = 2.0;
    /// CLAHE tile grid size N for an N x N grid (>= 1).
    int clahe_tile_grid_size = 8;

    /// Loads configuration from an OpenCV YAML file; throws std::runtime_error on invalid input.
    static PipelineConfig load_yaml(const std::filesystem::path& path);

    /// Writes configuration to an OpenCV YAML file; throws std::runtime_error on failure.
    void save_yaml(const std::filesystem::path& path) const;
};

}  // namespace coin_washer
