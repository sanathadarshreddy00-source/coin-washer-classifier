#include "coin_washer/visualization.hpp"

#include <opencv2/imgproc.hpp>

#include <cmath>
#include <stdexcept>
#include <string>

namespace coin_washer {

cv::Mat draw_detections(const cv::Mat& bgr_image, const PipelineResult& result) {
    if (bgr_image.empty()) {
        throw std::invalid_argument("Cannot draw detections on an empty image.");
    }

    cv::Mat canvas;
    if (bgr_image.channels() == 1) {
        cv::cvtColor(bgr_image, canvas, cv::COLOR_GRAY2BGR);
    } else {
        canvas = bgr_image.clone();
    }

    cv::Mat coin_overlay = canvas.clone();
    int coin_count = 0;
    int washer_count = 0;
    int unknown_count = 0;

    for (const auto& det : result.detections) {
        const cv::Point center(
            static_cast<int>(std::lround(det.circle.center.x)),
            static_cast<int>(std::lround(det.circle.center.y)));
        const int radius = static_cast<int>(std::lround(det.circle.radius));
        if (radius <= 0) {
            continue;
        }

        if (det.label == ObjectClass::Coin) {
            ++coin_count;
            cv::circle(coin_overlay, center, radius, cv::Scalar(0, 204, 255), cv::FILLED, cv::LINE_AA);
        } else if (det.label == ObjectClass::Washer) {
            ++washer_count;
        } else {
            ++unknown_count;
        }
    }

    if (coin_count > 0) {
        cv::addWeighted(coin_overlay, 0.3, canvas, 0.7, 0.0, canvas);
    }

    for (const auto& det : result.detections) {
        const cv::Point center(
            static_cast<int>(std::lround(det.circle.center.x)),
            static_cast<int>(std::lround(det.circle.center.y)));
        const int radius = static_cast<int>(std::lround(det.circle.radius));
        if (radius <= 0) {
            continue;
        }

        cv::Scalar color(160, 160, 160);
        if (det.label == ObjectClass::Coin) {
            color = cv::Scalar(50, 180, 255);
        } else if (det.label == ObjectClass::Washer) {
            color = cv::Scalar(255, 80, 0);
        }
        cv::circle(canvas, center, radius, color, 3, cv::LINE_AA);
    }

    const std::string banner =
        "Coins: " + std::to_string(coin_count) +
        " | Washers: " + std::to_string(washer_count) +
        (unknown_count > 0 ? (" | Unknown: " + std::to_string(unknown_count)) : "");

    cv::rectangle(canvas, cv::Point(0, 0), cv::Point(canvas.cols, 48), cv::Scalar(20, 20, 20), cv::FILLED);
    cv::putText(canvas, banner, cv::Point(16, 33), cv::FONT_HERSHEY_SIMPLEX, 0.9,
                cv::Scalar(255, 255, 255), 2, cv::LINE_AA);

    return canvas;
}

}  // namespace coin_washer
