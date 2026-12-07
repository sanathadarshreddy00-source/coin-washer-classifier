#pragma once

#include "coin_washer/types.hpp"

#include <opencv2/core/mat.hpp>

namespace coin_washer {

/// Draws detections and a summary count banner onto a copy of the input image.
cv::Mat draw_detections(const cv::Mat& bgr_image, const PipelineResult& result);

}  // namespace coin_washer
