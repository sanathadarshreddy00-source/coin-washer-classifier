#pragma once

#include "coin_washer/types.hpp"

#include <cstdint>
#include <optional>
#include <vector>

namespace coin_washer {

/// Output of algebraic or robust circle fitting.
struct CircleFitResult {
    Circle circle;
    int inlier_count = 0;
    double mean_inlier_residual = 0.0;
    bool valid = false;
};

/// Computes the unique circumcircle passing through three non-collinear 2D points.
/// Returns std::nullopt if the points are collinear or degenerate.
std::optional<Circle> circumcircle_3pts(const cv::Point2f& p1,
                                        const cv::Point2f& p2,
                                        const cv::Point2f& p3);

/// Fits a circle using centered Kasa algebraic least squares.
CircleFitResult fit_circle_kasa(const std::vector<cv::Point2f>& points);

/// Fits a circle robustly using deterministic 3-point RANSAC followed by a Kasa refit on inliers.
CircleFitResult fit_circle_ransac(const std::vector<cv::Point2f>& points,
                                  double inlier_threshold_px,
                                  int max_iterations,
                                  std::uint32_t seed);

}  // namespace coin_washer
