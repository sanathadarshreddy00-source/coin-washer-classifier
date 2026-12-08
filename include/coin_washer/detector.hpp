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

/// Optional intermediate outputs from detect_outer_circles for root-cause inspection.
struct DetectorDebug {
    cv::Mat fg_mask;
    int num_contours = 0;
    std::vector<ProposalDebug> proposals;
};

/// Detects outer circular boundaries of coins and washers in working-resolution images
/// using Lab foreground proposals followed by directional radial-gradient RANSAC refinement.
std::vector<Circle> detect_outer_circles(const cv::Mat& lab_work,
                                         const cv::Mat& gray_work,
                                         const PipelineConfig& cfg,
                                         DetectorDebug* debug = nullptr);

}  // namespace coin_washer
