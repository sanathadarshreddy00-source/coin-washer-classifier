#pragma once

#include <filesystem>
#include <string>

namespace coin_washer {

/// Configuration parameters for the coin and washer pipeline.
struct PipelineConfig {
    /// Pipeline selection ("hybrid_fft" or "contour_svm").
    std::string pipeline_mode = "hybrid_fft";

    /// Uniform scale factor applied to the input image before processing (> 0).
    double resize_scale = 0.5;
    /// CLAHE clip limit (> 0).
    double clahe_clip_limit = 2.0;
    /// CLAHE tile grid size N for an N x N grid (>= 1).
    int clahe_tile_grid_size = 8;

    /// Scale-relative outer radius bounds as fractions of min(width, height).
    double min_radius_ratio = 0.020;
    double max_radius_ratio = 0.110;

    /// Local-annulus Lab foreground threshold.
    double bg_delta_e_thresh = 12.0;

    /// Multi-pass HoughCircles (HOUGH_GRADIENT_ALT) proposal parameters.
    double hough_dp = 1.5;
    double hough_canny_high = 150.0;
    double hough_circularity = 0.72;

    /// Radial rim sampling and RANSAC circle refinement parameters.
    int rim_num_rays = 72;
    double rim_search_inner_ratio = 0.78;
    double rim_search_outer_ratio = 1.18;
    double rim_peak_rel_thresh = 0.45;
    double rim_min_grad = 7.0;
    double ransac_inlier_thresh_px = 3.0;
    int ransac_max_iterations = 250;
    int ransac_seed = 42;
    double ransac_min_inlier_ratio = 0.45;
    double body_min_fg_fraction = 0.40;

    /// Stage 1: Radial-gradient inner-ring RANSAC + local-background CIE Lab washer hole criteria.
    double hole_outer_annulus_inner = 1.15;
    double hole_outer_annulus_outer = 1.45;
    double hole_max_chroma_diff = 12.0;
    double hole_max_l_darker = 85.0;
    double hole_max_l_brighter = 25.0;
    double hole_min_radius_ratio = 0.16;
    double hole_max_radius_ratio = 0.65;
    double hole_max_center_offset = 0.15;
    double hole_max_interior_grad = 14.0;
    double hole_min_rim_grad = 6.0;
    double hole_min_inlier_fraction = 0.45;

    /// Stage 2: Mean-subtracted radial Hann-windowed 2D FFT texture analysis.
    double coin_roi_ratio = 0.75;
    double fft_dc_cutoff = 0.08;
    double fft_low_cutoff = 0.30;
    double fft_high_cutoff = 0.35;
    double fft_high_low_threshold = 0.08;

    /// Pipeline 2 (contour_svm): Multi-channel Lab Canny contour detector + linear SVM.
    std::string svm_model_path = "configs/svm_model.yaml";
    double contour_canny_l_low = 25.0;
    double contour_canny_l_high = 75.0;
    double contour_canny_ab_low = 12.0;
    double contour_canny_ab_high = 36.0;
    double contour_min_hull_fill = 0.65;
    double contour_min_edge_support = 0.45;
    double svm_c = 1.0;

    /// Loads configuration from an OpenCV YAML file; throws std::runtime_error on invalid input.
    static PipelineConfig load_yaml(const std::filesystem::path& path);

    /// Writes configuration to an OpenCV YAML file; throws std::runtime_error on failure.
    void save_yaml(const std::filesystem::path& path) const;
};

}  // namespace coin_washer
