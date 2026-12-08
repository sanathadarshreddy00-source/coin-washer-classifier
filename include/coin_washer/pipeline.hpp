#pragma once

#include "coin_washer/config.hpp"
#include "coin_washer/svm_classifier.hpp"
#include "coin_washer/types.hpp"

#include <opencv2/core/mat.hpp>

#include <optional>

namespace coin_washer {

/// Main detection and classification pipeline supporting "hybrid_fft" and "contour_svm".
class CoinWasherPipeline {
public:
    explicit CoinWasherPipeline(PipelineConfig config = PipelineConfig{});

    /// Runs detection and classification on a BGR (or grayscale) image.
    /// Throws std::invalid_argument if the input image is empty or has unsupported channels.
    PipelineResult run(const cv::Mat& bgr_image) const;

    const PipelineConfig& config() const noexcept { return config_; }

private:
    PipelineConfig config_;
    std::optional<SvmClassifier> svm_classifier_;
};

}  // namespace coin_washer
