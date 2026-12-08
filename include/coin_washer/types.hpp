#pragma once

#include <opencv2/core/types.hpp>

#include <string>
#include <vector>

namespace coin_washer {

/// Classification labels for detected circular objects.
enum class ObjectClass {
    Coin,
    Washer,
    Unknown
};

/// Returns a stable lowercase string representation for logging and reports.
inline std::string to_string(ObjectClass label) {
    switch (label) {
        case ObjectClass::Coin:
            return "coin";
        case ObjectClass::Washer:
            return "washer";
        case ObjectClass::Unknown:
            return "unknown";
    }
    return "unknown";
}

/// 2D circle in image pixel coordinates (original input image frame).
struct Circle {
    cv::Point2f center{0.0f, 0.0f};
    float radius = 0.0f;
};

/// Single detected and classified object.
struct Detection {
    Circle circle;
    ObjectClass label = ObjectClass::Unknown;
    float confidence = 0.0f;
    float hole_radius_ratio = 0.0f;
    float fft_high_low_ratio = 0.0f;
};

/// Output of running the detection and classification pipeline on one image.
struct PipelineResult {
    std::vector<Detection> detections;
    double runtime_ms = 0.0;
};

}  // namespace coin_washer
