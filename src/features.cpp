#include "coin_washer/features.hpp"

#include "coin_washer/circle_fit.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace coin_washer {
namespace {

constexpr double kPi = 3.14159265358979323846;

double median_of(std::vector<uchar>& vals) {
    if (vals.empty()) {
        return 0.0;
    }
    const std::size_t mid = vals.size() / 2;
    std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
    return static_cast<double>(vals[mid]);
}

float bilinear_sample(const cv::Mat& img, float x, float y) {
    if (x < 0.0f || y < 0.0f || x > static_cast<float>(img.cols - 1) ||
        y > static_cast<float>(img.rows - 1)) {
        return 0.0f;
    }
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, img.cols - 1);
    const int y1 = std::min(y0 + 1, img.rows - 1);
    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);

    const float v00 = img.at<float>(y0, x0);
    const float v10 = img.at<float>(y0, x1);
    const float v01 = img.at<float>(y1, x0);
    const float v11 = img.at<float>(y1, x1);

    const float v0 = v00 + fx * (v10 - v00);
    const float v1 = v01 + fx * (v11 - v01);
    return v0 + fy * (v1 - v0);
}

}  // namespace

HoleFeatures analyze_washer_hole(const cv::Mat& lab_work,
                                   const cv::Mat& gray_work,
                                   const cv::Mat& grad_mag,
                                   const Circle& circle,
                                   const PipelineConfig& cfg) {
    if (lab_work.empty() || lab_work.type() != CV_8UC3) {
        throw std::invalid_argument("analyze_washer_hole expects a non-empty CV_8UC3 Lab image.");
    }
    if (gray_work.empty() || gray_work.type() != CV_8UC1 || gray_work.size() != lab_work.size()) {
        throw std::invalid_argument("analyze_washer_hole expects a matching CV_8UC1 grayscale image.");
    }
    if (grad_mag.empty() || grad_mag.type() != CV_32FC1 || grad_mag.size() != lab_work.size()) {
        throw std::invalid_argument("analyze_washer_hole expects a matching CV_32FC1 gradient magnitude map.");
    }

    HoleFeatures out;
    const double R = static_cast<double>(circle.radius);
    if (R < 4.0) {
        return out;
    }

    const int pad_r = static_cast<int>(std::ceil(cfg.hole_outer_annulus_outer * R)) + 2;
    const int x0 = std::max(0, static_cast<int>(std::floor(circle.center.x)) - pad_r);
    const int y0 = std::max(0, static_cast<int>(std::floor(circle.center.y)) - pad_r);
    const int x1 = std::min(lab_work.cols, static_cast<int>(std::ceil(circle.center.x)) + pad_r + 1);
    const int y1 = std::min(lab_work.rows, static_cast<int>(std::ceil(circle.center.y)) + pad_r + 1);
    if (x1 <= x0 || y1 <= y0) {
        return out;
    }

    const cv::Rect roi_rect(x0, y0, x1 - x0, y1 - y0);
    const cv::Mat lab_roi = lab_work(roi_rect);
    const cv::Mat gray_roi = gray_work(roi_rect);
    const cv::Mat grad_roi = grad_mag(roi_rect);
    const double local_cx = static_cast<double>(circle.center.x) - static_cast<double>(x0);
    const double local_cy = static_cast<double>(circle.center.y) - static_cast<double>(y0);

    // 1. Detect candidate inner hole circle via directional radial-gradient rays + RANSAC.
    cv::Mat blurred_roi;
    cv::GaussianBlur(gray_roi, blurred_roi, cv::Size(0, 0), 1.0);
    cv::Mat gx_roi;
    cv::Mat gy_roi;
    cv::Sobel(blurred_roi, gx_roi, CV_32F, 1, 0, 3, 1.0 / 8.0);
    cv::Sobel(blurred_roi, gy_roi, CV_32F, 0, 1, 3, 1.0 / 8.0);

    constexpr float kRayStep = 0.5f;
    const float r_min_valid = static_cast<float>(cfg.hole_min_radius_ratio * R);
    const float r_max_valid = static_cast<float>(cfg.hole_max_radius_ratio * R);
    const float r_scan_start = std::max(2.0f, 0.85f * r_min_valid);
    const float r_scan_end = std::min(static_cast<float>(0.85 * R), 1.10f * r_max_valid);
    if (r_scan_end <= r_scan_start + 2.0f * kRayStep) {
        return out;
    }

    std::vector<cv::Point2f> inner_pts;
    inner_pts.reserve(static_cast<std::size_t>(cfg.rim_num_rays));
    std::vector<float> strengths;

    for (int k = 0; k < cfg.rim_num_rays; ++k) {
        const double theta = (2.0 * kPi * static_cast<double>(k)) / static_cast<double>(cfg.rim_num_rays);
        const float ct = static_cast<float>(std::cos(theta));
        const float st = static_cast<float>(std::sin(theta));

        strengths.clear();
        for (float r = r_scan_start; r <= r_scan_end + 1e-4f; r += kRayStep) {
            const float px = static_cast<float>(local_cx) + r * ct;
            const float py = static_cast<float>(local_cy) + r * st;
            const float vx = bilinear_sample(gx_roi, px, py);
            const float vy = bilinear_sample(gy_roi, px, py);
            strengths.push_back(std::abs(vx * ct + vy * st));
        }

        if (strengths.size() < 3) {
            continue;
        }

        float best_val = 0.0f;
        int best_idx = -1;
        for (int m = 1; m < static_cast<int>(strengths.size()) - 1; ++m) {
            const float r_here = r_scan_start + static_cast<float>(m) * kRayStep;
            if (r_here < r_min_valid || r_here > r_max_valid) {
                continue;
            }
            const float v = strengths[static_cast<std::size_t>(m)];
            if (static_cast<double>(v) >= cfg.hole_min_rim_grad &&
                v >= strengths[static_cast<std::size_t>(m - 1)] &&
                v >= strengths[static_cast<std::size_t>(m + 1)] &&
                v > best_val) {
                best_val = v;
                best_idx = m;
            }
        }

        if (best_idx >= 0) {
            const float r_hit = r_scan_start + static_cast<float>(best_idx) * kRayStep;
            inner_pts.emplace_back(static_cast<float>(local_cx) + r_hit * ct,
                                   static_cast<float>(local_cy) + r_hit * st);
        }
    }

    if (inner_pts.size() < 6) {
        return out;
    }

    const CircleFitResult hole_fit = fit_circle_ransac(
        inner_pts, 2.5, 200, static_cast<std::uint32_t>(cfg.ransac_seed + 1));
    if (!hole_fit.valid) {
        return out;
    }

    out.inlier_fraction =
        static_cast<double>(hole_fit.inlier_count) / static_cast<double>(cfg.rim_num_rays);
    out.equiv_radius_ratio = static_cast<double>(hole_fit.circle.radius) / R;
    out.center_offset_ratio = std::hypot(
        static_cast<double>(hole_fit.circle.center.x) - local_cx,
        static_cast<double>(hole_fit.circle.center.y) - local_cy) / R;

    if (out.inlier_fraction < cfg.hole_min_inlier_fraction ||
        out.equiv_radius_ratio < cfg.hole_min_radius_ratio ||
        out.equiv_radius_ratio > cfg.hole_max_radius_ratio ||
        out.center_offset_ratio > cfg.hole_max_center_offset) {
        return out;
    }

    // 2. Sample local tabletop Lab reference from outer annulus [1.15 R, 1.45 R].
    const double ann_in_sq = std::pow(cfg.hole_outer_annulus_inner * R, 2);
    const double ann_out_sq = std::pow(cfg.hole_outer_annulus_outer * R, 2);

    std::vector<uchar> bg_l;
    std::vector<uchar> bg_a;
    std::vector<uchar> bg_b;
    bg_l.reserve(static_cast<std::size_t>(roi_rect.area() / 4));
    bg_a.reserve(static_cast<std::size_t>(roi_rect.area() / 4));
    bg_b.reserve(static_cast<std::size_t>(roi_rect.area() / 4));

    for (int y = 0; y < lab_roi.rows; ++y) {
        const double dy = static_cast<double>(y) - local_cy;
        const cv::Vec3b* row = lab_roi.ptr<cv::Vec3b>(y);
        for (int x = 0; x < lab_roi.cols; ++x) {
            const double dx = static_cast<double>(x) - local_cx;
            const double d2 = dx * dx + dy * dy;
            if (d2 >= ann_in_sq && d2 <= ann_out_sq) {
                bg_l.push_back(row[x][0]);
                bg_a.push_back(row[x][1]);
                bg_b.push_back(row[x][2]);
            }
        }
    }

    if (bg_l.empty()) {
        return out;
    }

    const double l_bg = median_of(bg_l);
    const double a_bg = median_of(bg_a);
    const double b_bg = median_of(bg_b);

    // 3. Verify eroded interior of the inner circle matches smooth tabletop background.
    const double hole_cx = static_cast<double>(hole_fit.circle.center.x);
    const double hole_cy = static_cast<double>(hole_fit.circle.center.y);
    const double inner_sample_r_sq = std::pow(std::max(2.0, 0.72 * static_cast<double>(hole_fit.circle.radius)), 2);

    std::vector<uchar> h_l;
    std::vector<uchar> h_a;
    std::vector<uchar> h_b;
    double grad_sum = 0.0;
    int grad_count = 0;

    for (int y = 0; y < lab_roi.rows; ++y) {
        const double dy = static_cast<double>(y) - hole_cy;
        const cv::Vec3b* row = lab_roi.ptr<cv::Vec3b>(y);
        const float* g_row = grad_roi.ptr<float>(y);
        for (int x = 0; x < lab_roi.cols; ++x) {
            const double dx = static_cast<double>(x) - hole_cx;
            if (dx * dx + dy * dy <= inner_sample_r_sq) {
                h_l.push_back(row[x][0]);
                h_a.push_back(row[x][1]);
                h_b.push_back(row[x][2]);
                grad_sum += static_cast<double>(g_row[x]);
                ++grad_count;
            }
        }
    }

    if (h_l.empty() || grad_count == 0) {
        return out;
    }

    const double l_h = median_of(h_l);
    const double a_h = median_of(h_a);
    const double b_h = median_of(h_b);
    out.interior_mean_grad = grad_sum / static_cast<double>(grad_count);

    const double chroma_diff = std::hypot(a_h - a_bg, b_h - b_bg);
    const bool bg_match =
        (chroma_diff <= cfg.hole_max_chroma_diff) &&
        ((l_bg - l_h) <= cfg.hole_max_l_darker) &&
        ((l_h - l_bg) <= cfg.hole_max_l_brighter);
    const bool smooth_interior = (out.interior_mean_grad <= cfg.hole_max_interior_grad);

    out.has_hole = bg_match && smooth_interior;
    return out;
}

TextureFeatures analyze_coin_texture_fft(const cv::Mat& gray_work,
                                         const Circle& circle,
                                         const PipelineConfig& cfg) {
    if (gray_work.empty() || gray_work.type() != CV_8UC1) {
        throw std::invalid_argument("analyze_coin_texture_fft expects a non-empty CV_8UC1 grayscale image.");
    }

    TextureFeatures out;
    const double r_roi = cfg.coin_roi_ratio * static_cast<double>(circle.radius);
    if (r_roi < 4.0) {
        return out;
    }

    const int half = static_cast<int>(std::ceil(r_roi));
    const int x0 = std::max(0, static_cast<int>(std::floor(circle.center.x)) - half);
    const int y0 = std::max(0, static_cast<int>(std::floor(circle.center.y)) - half);
    const int x1 = std::min(gray_work.cols, static_cast<int>(std::ceil(circle.center.x)) + half + 1);
    const int y1 = std::min(gray_work.rows, static_cast<int>(std::ceil(circle.center.y)) + half + 1);
    if (x1 <= x0 || y1 <= y0) {
        return out;
    }

    const cv::Mat roi_u8 = gray_work(cv::Rect(x0, y0, x1 - x0, y1 - y0));
    const double local_cx = static_cast<double>(circle.center.x) - static_cast<double>(x0);
    const double local_cy = static_cast<double>(circle.center.y) - static_cast<double>(y0);
    const double r_roi_sq = r_roi * r_roi;

    double sum_val = 0.0;
    int count = 0;
    for (int y = 0; y < roi_u8.rows; ++y) {
        const double dy = static_cast<double>(y) - local_cy;
        const uchar* row = roi_u8.ptr<uchar>(y);
        for (int x = 0; x < roi_u8.cols; ++x) {
            const double dx = static_cast<double>(x) - local_cx;
            if (dx * dx + dy * dy <= r_roi_sq) {
                sum_val += static_cast<double>(row[x]);
                ++count;
            }
        }
    }
    if (count < 16) {
        return out;
    }
    const double disc_mean = sum_val / static_cast<double>(count);

    const int opt_h = cv::getOptimalDFTSize(roi_u8.rows);
    const int opt_w = cv::getOptimalDFTSize(roi_u8.cols);
    cv::Mat padded = cv::Mat::zeros(opt_h, opt_w, CV_32F);

    for (int y = 0; y < roi_u8.rows; ++y) {
        const double dy = static_cast<double>(y) - local_cy;
        const uchar* src = roi_u8.ptr<uchar>(y);
        float* dst = padded.ptr<float>(y);
        for (int x = 0; x < roi_u8.cols; ++x) {
            const double dx = static_cast<double>(x) - local_cx;
            const double d2 = dx * dx + dy * dy;
            if (d2 <= r_roi_sq) {
                const double d = std::sqrt(d2);
                const double hann = 0.5 * (1.0 + std::cos(kPi * d / r_roi));
                dst[x] = static_cast<float>((static_cast<double>(src[x]) - disc_mean) * hann);
            }
        }
    }

    cv::Mat complex_dft;
    cv::dft(padded, complex_dft, cv::DFT_COMPLEX_OUTPUT);

    const double half_w = 0.5 * static_cast<double>(opt_w);
    const double half_h = 0.5 * static_cast<double>(opt_h);
    const double dc2 = cfg.fft_dc_cutoff * cfg.fft_dc_cutoff;
    const double low2 = cfg.fft_low_cutoff * cfg.fft_low_cutoff;
    const double high2 = cfg.fft_high_cutoff * cfg.fft_high_cutoff;

    double low_energy = 0.0;
    double high_energy = 0.0;

    for (int v = 0; v < opt_h; ++v) {
        const int sv = (v <= opt_h / 2) ? v : (v - opt_h);
        const double fy = static_cast<double>(sv) / half_h;
        const double fy2 = fy * fy;
        const cv::Vec2f* row = complex_dft.ptr<cv::Vec2f>(v);

        for (int u = 0; u < opt_w; ++u) {
            const int su = (u <= opt_w / 2) ? u : (u - opt_w);
            const double fx = static_cast<double>(su) / half_w;
            const double f2 = fx * fx + fy2;
            if (f2 < dc2 || f2 > 1.0) {
                continue;
            }
            const double re = static_cast<double>(row[u][0]);
            const double im = static_cast<double>(row[u][1]);
            const double power = re * re + im * im;

            if (f2 < low2) {
                low_energy += power;
            } else if (f2 >= high2) {
                high_energy += power;
            }
        }
    }

    out.fft_high_low_ratio = high_energy / (low_energy + 1e-9);
    out.high_freq_fraction = high_energy / (low_energy + high_energy + 1e-9);
    return out;
}

}  // namespace coin_washer
