#pragma once

#include "coin_washer/config.hpp"
#include "coin_washer/types.hpp"

#include <opencv2/core/mat.hpp>

namespace coin_washer {

/// Main detection and classification pipeline.
class CoinWasherPipeline {
public:
    explicit CoinWasherPipeline(PipelineConfig config = PipelineConfig{});

    /// Runs detection and classification on a BGR (or grayscale) image.
    /// Throws std::invalid_argument if the input image is empty or has unsupported channels.
    PipelineResult run(const cv::Mat& bgr_image) const;

    const PipelineConfig& config() const noexcept { return config_; }

private:
    PipelineConfig config_;
};

}  // namespace coin_washer
