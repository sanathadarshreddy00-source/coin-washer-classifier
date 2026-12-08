#include "coin_washer/pipeline.hpp"

#include "coin_washer/detector.hpp"
#include "coin_washer/features.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace coin_washer {

CoinWasherPipeline::CoinWasherPipeline(PipelineConfig config)
    : config_(std::move(config)) {
    if (config_.pipeline_mode != "hybrid_fft" && config_.pipeline_mode != "contour_svm") {
        throw std::invalid_argument("Unsupported pipeline_mode: " + config_.pipeline_mode);
    }
    if (config_.resize_scale <= 0.0) {
        throw std::invalid_argument("PipelineConfig::resize_scale must be > 0.");
    }
    if (config_.clahe_clip_limit <= 0.0) {
        throw std::invalid_argument("PipelineConfig::clahe_clip_limit must be > 0.");
    }
    if (config_.clahe_tile_grid_size < 1) {
        throw std::invalid_argument("PipelineConfig::clahe_tile_grid_size must be >= 1.");
    }
    if (config_.pipeline_mode == "contour_svm") {
        svm_classifier_ = SvmClassifier::load_yaml(config_.svm_model_path);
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

    cv::Mat bgr_full;
    if (bgr_image.channels() == 1) {
        cv::cvtColor(bgr_image, bgr_full, cv::COLOR_GRAY2BGR);
    } else {
        bgr_full = bgr_image;
    }

    cv::Mat bgr_work;
    if (config_.resize_scale != 1.0) {
        const int interp = (config_.resize_scale < 1.0) ? cv::INTER_AREA : cv::INTER_LINEAR;
        cv::resize(bgr_full, bgr_work, cv::Size(), config_.resize_scale, config_.resize_scale, interp);
    } else {
        bgr_work = bgr_full;
    }

    cv::Mat lab_work;
    cv::Mat gray_work;
    cv::cvtColor(bgr_work, lab_work, cv::COLOR_BGR2Lab);
    cv::cvtColor(bgr_work, gray_work, cv::COLOR_BGR2GRAY);

    cv::Mat blurred;
    cv::GaussianBlur(gray_work, blurred, cv::Size(0, 0), 1.0);
    cv::Mat gx;
    cv::Mat gy;
    cv::Mat grad_mag;
    cv::Sobel(blurred, gx, CV_32F, 1, 0, 3, 1.0 / 8.0);
    cv::Sobel(blurred, gy, CV_32F, 0, 1, 3, 1.0 / 8.0);
    cv::magnitude(gx, gy, grad_mag);

    const bool use_contour_svm = (config_.pipeline_mode == "contour_svm");
    const std::vector<Circle> outer_circles = use_contour_svm
        ? detect_outer_circles_contour(lab_work, gray_work, config_, nullptr, &grad_mag)
        : detect_outer_circles(lab_work, gray_work, config_);

    PipelineResult result;
    result.detections.reserve(outer_circles.size());
    const float inv_scale = static_cast<float>(1.0 / config_.resize_scale);

    for (const auto& c_work : outer_circles) {
        Detection det;
        det.circle.center.x = c_work.center.x * inv_scale;
        det.circle.center.y = c_work.center.y * inv_scale;
        det.circle.radius = c_work.radius * inv_scale;

        if (use_contour_svm) {
            const auto feat = extract_object_features(lab_work, gray_work, grad_mag, c_work, config_);
            const auto [label, conf] = svm_classifier_->predict(feat);
            det.label = label;
            det.confidence = conf;
            det.fft_high_low_ratio = feat[8];
        } else {
            const HoleFeatures hole = analyze_washer_hole(lab_work, gray_work, grad_mag, c_work, config_);
            det.hole_radius_ratio = static_cast<float>(hole.equiv_radius_ratio);

            if (hole.has_hole) {
                det.label = ObjectClass::Washer;
                det.confidence = static_cast<float>(std::clamp(hole.inlier_fraction, 0.0, 1.0));
            } else {
                const TextureFeatures tex = analyze_coin_texture_fft(gray_work, c_work, config_);
                det.fft_high_low_ratio = static_cast<float>(tex.fft_high_low_ratio);
                if (tex.fft_high_low_ratio > config_.fft_high_low_threshold) {
                    det.label = ObjectClass::Coin;
                    det.confidence = static_cast<float>(std::clamp(
                        tex.fft_high_low_ratio / (tex.fft_high_low_ratio + config_.fft_high_low_threshold),
                        0.0, 1.0));
                } else {
                    det.label = ObjectClass::Unknown;
                    det.confidence = static_cast<float>(1.0 - std::clamp(
                        tex.fft_high_low_ratio / (config_.fft_high_low_threshold + 1e-6), 0.0, 1.0));
                }
            }
        }

        result.detections.push_back(det);
    }

    const auto end = std::chrono::steady_clock::now();
    result.runtime_ms = std::chrono::duration<double, std::milli>(end - start).count();
    return result;
}

}  // namespace coin_washer
