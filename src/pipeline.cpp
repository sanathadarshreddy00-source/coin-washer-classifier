#include "coin_washer/pipeline.hpp"

#include <opencv2/imgproc.hpp>

#include <chrono>
#include <stdexcept>

namespace coin_washer {

CoinWasherPipeline::CoinWasherPipeline(PipelineConfig config)
    : config_(config) {
    if (config_.resize_scale <= 0.0) {
        throw std::invalid_argument("PipelineConfig::resize_scale must be > 0.");
    }
    if (config_.clahe_clip_limit <= 0.0) {
        throw std::invalid_argument("PipelineConfig::clahe_clip_limit must be > 0.");
    }
    if (config_.clahe_tile_grid_size < 1) {
        throw std::invalid_argument("PipelineConfig::clahe_tile_grid_size must be >= 1.");
    }
}

PipelineResult CoinWasherPipeline::run(const cv::Mat& bgr_image) const {
    if (bgr_image.empty()) {
        throw std::invalid_argument("Input image is empty.");
    }
    if (bgr_image.channels() != 1 && bgr_image.channels() != 3) {
        throw std::invalid_argument("Input image must have 1 or 3 channels.");
    }

    const auto start = std::chrono::steady_clock::now();

    cv::Mat gray;
    if (bgr_image.channels() == 3) {
        cv::cvtColor(bgr_image, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = bgr_image;
    }

    cv::Mat working;
    if (config_.resize_scale != 1.0) {
        const int interp = (config_.resize_scale < 1.0) ? cv::INTER_AREA : cv::INTER_LINEAR;
        cv::resize(gray, working, cv::Size(), config_.resize_scale, config_.resize_scale, interp);
    } else {
        working = gray;
    }

    // Pipeline skeleton: detection and classification stages will be implemented in Step 4.
    PipelineResult result;
    const auto end = std::chrono::steady_clock::now();
    result.runtime_ms = std::chrono::duration<double, std::milli>(end - start).count();
    return result;
}

}  // namespace coin_washer
