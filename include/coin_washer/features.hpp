#pragma once

#include "coin_washer/config.hpp"
#include "coin_washer/types.hpp"

#include <opencv2/core/mat.hpp>

namespace coin_washer {

/// Geometric and appearance measurements of a candidate washer hole.
struct HoleFeatures {
    bool has_hole = false;
    double equiv_radius_ratio = 0.0;
    double center_offset_ratio = 1.0;
    double inlier_fraction = 0.0;
    double interior_mean_grad = 0.0;
};

/// Frequency-domain texture measurements inside a coin candidate ROI.
struct TextureFeatures {
    double fft_high_low_ratio = 0.0;
    double high_freq_fraction = 0.0;
};

/// Verifies whether a detected outer circle contains a centered, coherent inner circular
/// rim whose interior matches the local matte tabletop in CIE Lab and low gradient energy.
HoleFeatures analyze_washer_hole(const cv::Mat& lab_work,
                                   const cv::Mat& gray_work,
                                   const cv::Mat& grad_mag,
                                   const Circle& circle,
                                   const PipelineConfig& cfg);

/// Computes mean-subtracted, radial Hann-windowed 2D FFT texture features inside the object ROI.
TextureFeatures analyze_coin_texture_fft(const cv::Mat& gray_work,
                                         const Circle& circle,
                                         const PipelineConfig& cfg);

}  // namespace coin_washer
