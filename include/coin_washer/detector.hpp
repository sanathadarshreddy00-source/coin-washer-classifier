#pragma once

#include "coin_washer/config.hpp"
#include "coin_washer/types.hpp"

#include <opencv2/core/mat.hpp>

#include <string>
#include <vector>

namespace coin_washer {

/// Per-proposal diagnostic record from outer circle detection.
struct ProposalDebug {
    Circle proposal;
    Circle fitted;
    int rim_points = 0;
    int inliers = 0;
    double inlier_ratio = 0.0;
    double body_fg_fraction = 0.0;
    int covered_octants = 0;
    std::string status;
};

/// Optional intermediate outputs from outer circle detectors for root-cause inspection.
struct DetectorDebug {
    cv::Mat fg_mask;
    int num_contours = 0;
    std::vector<ProposalDebug> proposals;
};

/// Pipeline 1 detector: multi-pass HOUGH_GRADIENT_ALT proposals followed by
/// directional 3-channel CIE Lab radial-gradient RANSAC refinement.
std::vector<Circle> detect_outer_circles(const cv::Mat& lab_work,
                                         const cv::Mat& gray_work,
                                         const PipelineConfig& cfg,
                                         DetectorDebug* debug = nullptr);

/// Pipeline 2 detector: fast multi-channel CIE Lab Canny contour extraction,
/// outer-rim RANSAC circle fitting, edge-support check, and local-annulus validation.
std::vector<Circle> detect_outer_circles_contour(const cv::Mat& lab_work,
                                                 const cv::Mat& gray_work,
                                                 const PipelineConfig& cfg,
                                                 DetectorDebug* debug = nullptr,
                                                 const cv::Mat* precomputed_grad_mag = nullptr);

}  // namespace coin_washer
