#include "coin_washer/config.hpp"

#include <opencv2/core/persistence.hpp>

#include <stdexcept>
#include <string>

namespace coin_washer {
namespace {

template <typename T>
void read_optional(const cv::FileStorage& fs, const char* key, T& target) {
    if (!fs[key].empty()) {
        fs[key] >> target;
    }
}

void validate_config(const PipelineConfig& cfg) {
    if (cfg.pipeline_mode != "hybrid_fft" && cfg.pipeline_mode != "contour_svm") {
        throw std::runtime_error("Invalid config: unsupported pipeline_mode '" + cfg.pipeline_mode + "'.");
    }
    if (cfg.resize_scale <= 0.0) {
        throw std::runtime_error("Invalid config: resize_scale must be > 0.");
    }
    if (cfg.clahe_clip_limit <= 0.0) {
        throw std::runtime_error("Invalid config: clahe_clip_limit must be > 0.");
    }
    if (cfg.clahe_tile_grid_size < 1) {
        throw std::runtime_error("Invalid config: clahe_tile_grid_size must be >= 1.");
    }
    if (cfg.min_radius_ratio <= 0.0 || cfg.max_radius_ratio <= cfg.min_radius_ratio) {
        throw std::runtime_error("Invalid config: radius ratios must satisfy 0 < min < max.");
    }
    if (cfg.bg_delta_e_thresh <= 0.0) {
        throw std::runtime_error("Invalid config: bg_delta_e_thresh must be > 0.");
    }
    if (cfg.hough_dp <= 0.0 || cfg.hough_canny_high <= 0.0 ||
        cfg.hough_circularity <= 0.0 || cfg.hough_circularity > 1.0) {
        throw std::runtime_error("Invalid config: invalid Hough proposal parameters.");
    }
    if (cfg.rim_num_rays < 8) {
        throw std::runtime_error("Invalid config: rim_num_rays must be >= 8.");
    }
    if (cfg.rim_search_inner_ratio <= 0.0 ||
        cfg.rim_search_outer_ratio <= cfg.rim_search_inner_ratio) {
        throw std::runtime_error("Invalid config: rim_search ratios must satisfy 0 < inner < outer.");
    }
    if (cfg.rim_peak_rel_thresh <= 0.0 || cfg.rim_peak_rel_thresh > 1.0) {
        throw std::runtime_error("Invalid config: rim_peak_rel_thresh must be in (0, 1].");
    }
    if (cfg.rim_min_grad < 0.0 || cfg.ransac_inlier_thresh_px <= 0.0 ||
        cfg.ransac_max_iterations < 1 || cfg.ransac_min_inlier_ratio <= 0.0 ||
        cfg.ransac_min_inlier_ratio > 1.0 || cfg.body_min_fg_fraction < 0.0 ||
        cfg.body_min_fg_fraction > 1.0) {
        throw std::runtime_error("Invalid config: invalid rim/RANSAC/body parameters.");
    }
    if (cfg.hole_outer_annulus_inner <= 1.0 ||
        cfg.hole_outer_annulus_outer <= cfg.hole_outer_annulus_inner) {
        throw std::runtime_error("Invalid config: outer annulus ratios must satisfy 1 < inner < outer.");
    }
    if (cfg.hole_min_radius_ratio <= 0.0 ||
        cfg.hole_max_radius_ratio <= cfg.hole_min_radius_ratio ||
        cfg.hole_max_center_offset <= 0.0 || cfg.hole_max_interior_grad <= 0.0 ||
        cfg.hole_min_rim_grad < 0.0 || cfg.hole_min_inlier_fraction <= 0.0 ||
        cfg.hole_min_inlier_fraction > 1.0) {
        throw std::runtime_error("Invalid config: invalid washer hole validation parameters.");
    }
    if (cfg.coin_roi_ratio <= 0.0 || cfg.coin_roi_ratio >= 1.0 ||
        cfg.fft_dc_cutoff < 0.0 || cfg.fft_low_cutoff <= cfg.fft_dc_cutoff ||
        cfg.fft_high_cutoff < cfg.fft_low_cutoff || cfg.fft_high_cutoff >= 1.0 ||
        cfg.fft_high_low_threshold < 0.0) {
        throw std::runtime_error("Invalid config: invalid FFT texture parameters.");
    }
    if (cfg.contour_canny_l_low <= 0.0 || cfg.contour_canny_l_high <= cfg.contour_canny_l_low ||
        cfg.contour_canny_ab_low <= 0.0 || cfg.contour_canny_ab_high <= cfg.contour_canny_ab_low ||
        cfg.contour_min_hull_fill <= 0.0 || cfg.contour_min_hull_fill > 1.0 ||
        cfg.contour_min_edge_support <= 0.0 || cfg.contour_min_edge_support > 1.0 ||
        cfg.svm_c <= 0.0 ||
        (cfg.pipeline_mode == "contour_svm" && cfg.svm_model_path.empty())) {
        throw std::runtime_error("Invalid config: invalid contour_svm parameters.");
    }
}

}  // namespace

PipelineConfig PipelineConfig::load_yaml(const std::filesystem::path& path) {
    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("Config file does not exist: " + path.string());
    }

    cv::FileStorage fs(path.string(), cv::FileStorage::READ);
    if (!fs.isOpened()) {
        throw std::runtime_error("Failed to open YAML config file: " + path.string());
    }

    PipelineConfig cfg;
    read_optional(fs, "pipeline_mode", cfg.pipeline_mode);
    read_optional(fs, "resize_scale", cfg.resize_scale);
    read_optional(fs, "clahe_clip_limit", cfg.clahe_clip_limit);
    read_optional(fs, "clahe_tile_grid_size", cfg.clahe_tile_grid_size);

    read_optional(fs, "min_radius_ratio", cfg.min_radius_ratio);
    read_optional(fs, "max_radius_ratio", cfg.max_radius_ratio);
    read_optional(fs, "bg_delta_e_thresh", cfg.bg_delta_e_thresh);

    read_optional(fs, "hough_dp", cfg.hough_dp);
    read_optional(fs, "hough_canny_high", cfg.hough_canny_high);
    read_optional(fs, "hough_circularity", cfg.hough_circularity);

    read_optional(fs, "rim_num_rays", cfg.rim_num_rays);
    read_optional(fs, "rim_search_inner_ratio", cfg.rim_search_inner_ratio);
    read_optional(fs, "rim_search_outer_ratio", cfg.rim_search_outer_ratio);
    read_optional(fs, "rim_peak_rel_thresh", cfg.rim_peak_rel_thresh);
    read_optional(fs, "rim_min_grad", cfg.rim_min_grad);
    read_optional(fs, "ransac_inlier_thresh_px", cfg.ransac_inlier_thresh_px);
    read_optional(fs, "ransac_max_iterations", cfg.ransac_max_iterations);
    read_optional(fs, "ransac_seed", cfg.ransac_seed);
    read_optional(fs, "ransac_min_inlier_ratio", cfg.ransac_min_inlier_ratio);
    read_optional(fs, "body_min_fg_fraction", cfg.body_min_fg_fraction);

    read_optional(fs, "hole_outer_annulus_inner", cfg.hole_outer_annulus_inner);
    read_optional(fs, "hole_outer_annulus_outer", cfg.hole_outer_annulus_outer);
    read_optional(fs, "hole_max_chroma_diff", cfg.hole_max_chroma_diff);
    read_optional(fs, "hole_max_l_darker", cfg.hole_max_l_darker);
    read_optional(fs, "hole_max_l_brighter", cfg.hole_max_l_brighter);
    read_optional(fs, "hole_min_radius_ratio", cfg.hole_min_radius_ratio);
    read_optional(fs, "hole_max_radius_ratio", cfg.hole_max_radius_ratio);
    read_optional(fs, "hole_max_center_offset", cfg.hole_max_center_offset);
    read_optional(fs, "hole_max_interior_grad", cfg.hole_max_interior_grad);
    read_optional(fs, "hole_min_rim_grad", cfg.hole_min_rim_grad);
    read_optional(fs, "hole_min_inlier_fraction", cfg.hole_min_inlier_fraction);

    read_optional(fs, "coin_roi_ratio", cfg.coin_roi_ratio);
    read_optional(fs, "fft_dc_cutoff", cfg.fft_dc_cutoff);
    read_optional(fs, "fft_low_cutoff", cfg.fft_low_cutoff);
    read_optional(fs, "fft_high_cutoff", cfg.fft_high_cutoff);
    read_optional(fs, "fft_high_low_threshold", cfg.fft_high_low_threshold);

    read_optional(fs, "svm_model_path", cfg.svm_model_path);
    read_optional(fs, "contour_canny_l_low", cfg.contour_canny_l_low);
    read_optional(fs, "contour_canny_l_high", cfg.contour_canny_l_high);
    read_optional(fs, "contour_canny_ab_low", cfg.contour_canny_ab_low);
    read_optional(fs, "contour_canny_ab_high", cfg.contour_canny_ab_high);
    read_optional(fs, "contour_min_hull_fill", cfg.contour_min_hull_fill);
    read_optional(fs, "contour_min_edge_support", cfg.contour_min_edge_support);
    read_optional(fs, "svm_c", cfg.svm_c);

    validate_config(cfg);
    return cfg;
}

void PipelineConfig::save_yaml(const std::filesystem::path& path) const {
    validate_config(*this);

    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }

    cv::FileStorage fs(path.string(), cv::FileStorage::WRITE);
    if (!fs.isOpened()) {
        throw std::runtime_error("Failed to open YAML config file for writing: " + path.string());
    }

    fs << "pipeline_mode" << pipeline_mode;
    fs << "resize_scale" << resize_scale;
    fs << "clahe_clip_limit" << clahe_clip_limit;
    fs << "clahe_tile_grid_size" << clahe_tile_grid_size;

    fs << "min_radius_ratio" << min_radius_ratio;
    fs << "max_radius_ratio" << max_radius_ratio;
    fs << "bg_delta_e_thresh" << bg_delta_e_thresh;

    fs << "hough_dp" << hough_dp;
    fs << "hough_canny_high" << hough_canny_high;
    fs << "hough_circularity" << hough_circularity;

    fs << "rim_num_rays" << rim_num_rays;
    fs << "rim_search_inner_ratio" << rim_search_inner_ratio;
    fs << "rim_search_outer_ratio" << rim_search_outer_ratio;
    fs << "rim_peak_rel_thresh" << rim_peak_rel_thresh;
    fs << "rim_min_grad" << rim_min_grad;
    fs << "ransac_inlier_thresh_px" << ransac_inlier_thresh_px;
    fs << "ransac_max_iterations" << ransac_max_iterations;
    fs << "ransac_seed" << ransac_seed;
    fs << "ransac_min_inlier_ratio" << ransac_min_inlier_ratio;
    fs << "body_min_fg_fraction" << body_min_fg_fraction;

    fs << "hole_outer_annulus_inner" << hole_outer_annulus_inner;
    fs << "hole_outer_annulus_outer" << hole_outer_annulus_outer;
    fs << "hole_max_chroma_diff" << hole_max_chroma_diff;
    fs << "hole_max_l_darker" << hole_max_l_darker;
    fs << "hole_max_l_brighter" << hole_max_l_brighter;
    fs << "hole_min_radius_ratio" << hole_min_radius_ratio;
    fs << "hole_max_radius_ratio" << hole_max_radius_ratio;
    fs << "hole_max_center_offset" << hole_max_center_offset;
    fs << "hole_max_interior_grad" << hole_max_interior_grad;
    fs << "hole_min_rim_grad" << hole_min_rim_grad;
    fs << "hole_min_inlier_fraction" << hole_min_inlier_fraction;

    fs << "coin_roi_ratio" << coin_roi_ratio;
    fs << "fft_dc_cutoff" << fft_dc_cutoff;
    fs << "fft_low_cutoff" << fft_low_cutoff;
    fs << "fft_high_cutoff" << fft_high_cutoff;
    fs << "fft_high_low_threshold" << fft_high_low_threshold;

    fs << "svm_model_path" << svm_model_path;
    fs << "contour_canny_l_low" << contour_canny_l_low;
    fs << "contour_canny_l_high" << contour_canny_l_high;
    fs << "contour_canny_ab_low" << contour_canny_ab_low;
    fs << "contour_canny_ab_high" << contour_canny_ab_high;
    fs << "contour_min_hull_fill" << contour_min_hull_fill;
    fs << "contour_min_edge_support" << contour_min_edge_support;
    fs << "svm_c" << svm_c;
}

}  // namespace coin_washer
