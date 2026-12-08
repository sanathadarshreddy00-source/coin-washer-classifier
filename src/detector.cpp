#include "coin_washer/detector.hpp"

#include "coin_washer/circle_fit.hpp"
#include "coin_washer/metrics.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace coin_washer {
namespace {

constexpr double kPi = 3.14159265358979323846;

cv::Vec3f bilinear_sample_vec3f(const cv::Mat& img, float x, float y) {
    if (x < 0.0f || y < 0.0f || x > static_cast<float>(img.cols - 1) ||
        y > static_cast<float>(img.rows - 1)) {
        return cv::Vec3f(0.0f, 0.0f, 0.0f);
    }
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, img.cols - 1);
    const int y1 = std::min(y0 + 1, img.rows - 1);
    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);

    const cv::Vec3f v00 = img.at<cv::Vec3f>(y0, x0);
    const cv::Vec3f v10 = img.at<cv::Vec3f>(y0, x1);
    const cv::Vec3f v01 = img.at<cv::Vec3f>(y1, x0);
    const cv::Vec3f v11 = img.at<cv::Vec3f>(y1, x1);

    const cv::Vec3f v0 = v00 + fx * (v10 - v00);
    const cv::Vec3f v1 = v01 + fx * (v11 - v01);
    return v0 + fy * (v1 - v0);
}

double median_of(std::vector<uchar>& vals) {
    if (vals.empty()) {
        return 0.0;
    }
    const std::size_t mid = vals.size() / 2;
    std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
    return static_cast<double>(vals[mid]);
}

void append_unique_proposals(const std::vector<cv::Vec3f>& raw, std::vector<Circle>& proposals) {
    for (const auto& c : raw) {
        const Circle cand{{c[0], c[1]}, c[2]};
        bool duplicate = false;
        for (const auto& existing : proposals) {
            const double max_r = static_cast<double>(std::max(existing.radius, cand.radius));
            const double dc = center_distance(existing, cand);
            const double dr = std::abs(static_cast<double>(existing.radius) - static_cast<double>(cand.radius));
            if (dc < 0.20 * max_r && dr < 0.15 * max_r) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            proposals.push_back(cand);
        }
    }
}

cv::Mat compute_lab_grad_mag(const cv::Mat& lab_work,
                             cv::Mat* grad_x3_out = nullptr,
                             cv::Mat* grad_y3_out = nullptr) {
    cv::Mat lab_f;
    lab_work.convertTo(lab_f, CV_32F);
    cv::Mat lab_blurred;
    cv::GaussianBlur(lab_f, lab_blurred, cv::Size(0, 0), 1.2);
    cv::Mat grad_x3;
    cv::Mat grad_y3;
    cv::Sobel(lab_blurred, grad_x3, CV_32F, 1, 0, 3, 1.0 / 8.0);
    cv::Sobel(lab_blurred, grad_y3, CV_32F, 0, 1, 3, 1.0 / 8.0);

    cv::Mat grad_mag(lab_work.size(), CV_32FC1);
    for (int y = 0; y < lab_work.rows; ++y) {
        const cv::Vec3f* gx_row = grad_x3.ptr<cv::Vec3f>(y);
        const cv::Vec3f* gy_row = grad_y3.ptr<cv::Vec3f>(y);
        float* mag_row = grad_mag.ptr<float>(y);
        for (int x = 0; x < lab_work.cols; ++x) {
            const float n2 = gx_row[x].dot(gx_row[x]) + gy_row[x].dot(gy_row[x]);
            mag_row[x] = std::sqrt(n2);
        }
    }

    if (grad_x3_out) {
        *grad_x3_out = std::move(grad_x3);
    }
    if (grad_y3_out) {
        *grad_y3_out = std::move(grad_y3);
    }
    return grad_mag;
}

struct BodyCheckResult {
    bool ok = false;
    double fg_fraction = 0.0;
    int covered_octants = 0;
};

BodyCheckResult validate_local_body_foreground(const cv::Mat& lab_work,
                                               const cv::Mat& grad_mag,
                                               const Circle& circle,
                                               const PipelineConfig& cfg) {
    BodyCheckResult res;
    const double r_fit = static_cast<double>(circle.radius);
    const int lx0 = std::max(0, static_cast<int>(std::floor(circle.center.x - 1.45 * r_fit)));
    const int ly0 = std::max(0, static_cast<int>(std::floor(circle.center.y - 1.45 * r_fit)));
    const int lx1 = std::min(lab_work.cols - 1, static_cast<int>(std::ceil(circle.center.x + 1.45 * r_fit)));
    const int ly1 = std::min(lab_work.rows - 1, static_cast<int>(std::ceil(circle.center.y + 1.45 * r_fit)));

    const double ann_in_sq = std::pow(1.15 * r_fit, 2);
    const double ann_out_sq = std::pow(1.45 * r_fit, 2);
    std::vector<uchar> bg_l;
    std::vector<uchar> bg_a;
    std::vector<uchar> bg_b;
    for (int y = ly0; y <= ly1; y += 2) {
        const double dy = static_cast<double>(y) - static_cast<double>(circle.center.y);
        const cv::Vec3b* lab_row = lab_work.ptr<cv::Vec3b>(y);
        for (int x = lx0; x <= lx1; x += 2) {
            const double dx = static_cast<double>(x) - static_cast<double>(circle.center.x);
            const double d2 = dx * dx + dy * dy;
            if (d2 >= ann_in_sq && d2 <= ann_out_sq) {
                bg_l.push_back(lab_row[x][0]);
                bg_a.push_back(lab_row[x][1]);
                bg_b.push_back(lab_row[x][2]);
            }
        }
    }

    if (bg_l.empty()) {
        return res;
    }

    const double l_bg = median_of(bg_l);
    const double a_bg = median_of(bg_a);
    const double b_bg = median_of(bg_b);
    const double de_sq_thresh = cfg.bg_delta_e_thresh * cfg.bg_delta_e_thresh;

    const int bx0 = std::max(0, static_cast<int>(std::floor(circle.center.x - r_fit)));
    const int by0 = std::max(0, static_cast<int>(std::floor(circle.center.y - r_fit)));
    const int bx1 = std::min(lab_work.cols - 1, static_cast<int>(std::ceil(circle.center.x + r_fit)));
    const int by1 = std::min(lab_work.rows - 1, static_cast<int>(std::ceil(circle.center.y + r_fit)));
    const double body_r_in_sq = std::pow(0.55 * r_fit, 2);
    const double body_r_out_sq = std::pow(0.92 * r_fit, 2);

    int body_total = 0;
    int body_fg = 0;
    int octant_tot[8] = {};
    int octant_fg[8] = {};
    for (int y = by0; y <= by1; y += 2) {
        const double dy = static_cast<double>(y) - static_cast<double>(circle.center.y);
        const cv::Vec3b* lab_row = lab_work.ptr<cv::Vec3b>(y);
        const float* gm_row = grad_mag.ptr<float>(y);
        for (int x = bx0; x <= bx1; x += 2) {
            const double dx = static_cast<double>(x) - static_cast<double>(circle.center.x);
            const double d2 = dx * dx + dy * dy;
            if (d2 >= body_r_in_sq && d2 <= body_r_out_sq) {
                const int q = static_cast<int>(std::floor((std::atan2(dy, dx) + kPi) / (kPi * 0.25))) & 7;
                ++body_total;
                ++octant_tot[q];
                const double d0 = static_cast<double>(lab_row[x][0]) - l_bg;
                const double d1 = static_cast<double>(lab_row[x][1]) - a_bg;
                const double d2c = static_cast<double>(lab_row[x][2]) - b_bg;
                if ((d0 * d0 + d1 * d1 + d2c * d2c) >= de_sq_thresh || gm_row[x] >= 5.0f) {
                    ++body_fg;
                    ++octant_fg[q];
                }
            }
        }
    }

    res.fg_fraction = (body_total > 0)
        ? (static_cast<double>(body_fg) / static_cast<double>(body_total))
        : 0.0;
    for (int q = 0; q < 8; ++q) {
        if (octant_tot[q] > 0 &&
            static_cast<double>(octant_fg[q]) / static_cast<double>(octant_tot[q]) >= 0.25) {
            ++res.covered_octants;
        }
    }
    res.ok = (res.fg_fraction >= cfg.body_min_fg_fraction) && (res.covered_octants >= 6);
    return res;
}

struct CandidateEntry {
    Circle circle;
    std::size_t dbg_idx = 0;
};

std::vector<Circle> suppress_overlapping_circles(std::vector<CandidateEntry>& candidates,
                                                 DetectorDebug* debug) {
    std::sort(candidates.begin(), candidates.end(), [](const CandidateEntry& a, const CandidateEntry& b) {
        return a.circle.radius > b.circle.radius;
    });

    std::vector<Circle> final_circles;
    final_circles.reserve(candidates.size());
    for (const auto& cand : candidates) {
        bool suppressed = false;
        for (const auto& kept : final_circles) {
            const double d = center_distance(kept, cand.circle);
            const double iou = circle_iou(kept, cand.circle);
            if (d < 0.75 * static_cast<double>(kept.radius) || iou > 0.30) {
                suppressed = true;
                break;
            }
        }
        if (debug) {
            debug->proposals[cand.dbg_idx].status = suppressed ? "suppressed" : "kept";
        }
        if (!suppressed) {
            final_circles.push_back(cand.circle);
        }
    }
    return final_circles;
}

void validate_detector_inputs(const cv::Mat& lab_work, const cv::Mat& gray_work) {
    if (lab_work.empty() || lab_work.type() != CV_8UC3) {
        throw std::invalid_argument("Detector expects a non-empty CV_8UC3 Lab image.");
    }
    if (gray_work.empty() || gray_work.type() != CV_8UC1 ||
        gray_work.size() != lab_work.size()) {
        throw std::invalid_argument("Detector expects a matching CV_8UC1 grayscale image.");
    }
}

}  // namespace

std::vector<Circle> detect_outer_circles(const cv::Mat& lab_work,
                                         const cv::Mat& gray_work,
                                         const PipelineConfig& cfg,
                                         DetectorDebug* debug) {
    validate_detector_inputs(lab_work, gray_work);

    const double short_side = static_cast<double>(std::min(lab_work.cols, lab_work.rows));
    const double min_r = cfg.min_radius_ratio * short_side;
    const double max_r = cfg.max_radius_ratio * short_side;

    const int min_r_px = std::max(8, static_cast<int>(std::floor(min_r)));
    const int max_r_px = std::max(min_r_px + 2, static_cast<int>(std::ceil(max_r)));
    const double min_dist = std::max(10.0, 1.05 * static_cast<double>(min_r_px));

    cv::Mat blur_raw;
    cv::GaussianBlur(gray_work, blur_raw, cv::Size(0, 0), 1.2);
    std::vector<cv::Vec3f> raw_circles;
    cv::HoughCircles(blur_raw, raw_circles, cv::HOUGH_GRADIENT_ALT, cfg.hough_dp, min_dist,
                     cfg.hough_canny_high, cfg.hough_circularity, min_r_px, max_r_px);

    auto clahe = cv::createCLAHE(cfg.clahe_clip_limit,
                                 cv::Size(cfg.clahe_tile_grid_size, cfg.clahe_tile_grid_size));
    cv::Mat gray_clahe;
    clahe->apply(gray_work, gray_clahe);
    cv::Mat blur_clahe;
    cv::GaussianBlur(gray_clahe, blur_clahe, cv::Size(0, 0), 1.2);
    std::vector<cv::Vec3f> clahe_circles;
    cv::HoughCircles(blur_clahe, clahe_circles, cv::HOUGH_GRADIENT_ALT, cfg.hough_dp, min_dist,
                     cfg.hough_canny_high, cfg.hough_circularity, min_r_px, max_r_px);

    std::vector<Circle> proposals;
    proposals.reserve(raw_circles.size() + clahe_circles.size());
    append_unique_proposals(raw_circles, proposals);
    append_unique_proposals(clahe_circles, proposals);

    if (debug) {
        debug->fg_mask = gray_clahe.clone();
        debug->num_contours = static_cast<int>(proposals.size());
        debug->proposals.clear();
    }

    cv::Mat grad_x3;
    cv::Mat grad_y3;
    const cv::Mat grad_mag = compute_lab_grad_mag(lab_work, &grad_x3, &grad_y3);

    std::vector<CandidateEntry> candidates;
    constexpr float kRayStep = 0.5f;

    for (const auto& prop : proposals) {
        ProposalDebug pdbg;
        pdbg.proposal = prop;

        const float r_start = std::max(3.0f, static_cast<float>(cfg.rim_search_inner_ratio) * prop.radius);
        const float r_end = static_cast<float>(cfg.rim_search_outer_ratio) * prop.radius;
        if (r_end <= r_start + 2.0f * kRayStep) {
            if (debug) {
                pdbg.status = "few_rim_pts";
                debug->proposals.push_back(std::move(pdbg));
            }
            continue;
        }

        std::vector<cv::Point2f> rim_points;
        rim_points.reserve(static_cast<std::size_t>(cfg.rim_num_rays));
        std::vector<float> strengths;

        for (int k = 0; k < cfg.rim_num_rays; ++k) {
            const double theta = (2.0 * kPi * static_cast<double>(k)) / static_cast<double>(cfg.rim_num_rays);
            const float ct = static_cast<float>(std::cos(theta));
            const float st = static_cast<float>(std::sin(theta));

            strengths.clear();
            float s_max = 0.0f;
            for (float r = r_start; r <= r_end + 1e-4f; r += kRayStep) {
                const float px = prop.center.x + r * ct;
                const float py = prop.center.y + r * st;
                const cv::Vec3f vx = bilinear_sample_vec3f(grad_x3, px, py);
                const cv::Vec3f vy = bilinear_sample_vec3f(grad_y3, px, py);
                const cv::Vec3f dir_grad = vx * ct + vy * st;
                const float s = std::sqrt(dir_grad.dot(dir_grad));
                strengths.push_back(s);
                if (s > s_max) {
                    s_max = s;
                }
            }

            if (static_cast<double>(s_max) < cfg.rim_min_grad || strengths.size() < 3) {
                continue;
            }

            const float req = static_cast<float>(std::max(
                cfg.rim_min_grad, cfg.rim_peak_rel_thresh * static_cast<double>(s_max)));
            int best_idx = -1;
            for (int m = static_cast<int>(strengths.size()) - 2; m >= 1; --m) {
                const float v = strengths[static_cast<std::size_t>(m)];
                if (v >= req &&
                    v >= strengths[static_cast<std::size_t>(m - 1)] &&
                    v >= strengths[static_cast<std::size_t>(m + 1)]) {
                    best_idx = m;
                    break;
                }
            }

            if (best_idx >= 0) {
                const float r_hit = r_start + static_cast<float>(best_idx) * kRayStep;
                rim_points.emplace_back(prop.center.x + r_hit * ct, prop.center.y + r_hit * st);
            }
        }

        pdbg.rim_points = static_cast<int>(rim_points.size());
        if (rim_points.size() < 6) {
            if (debug) {
                pdbg.status = "few_rim_pts";
                debug->proposals.push_back(std::move(pdbg));
            }
            continue;
        }

        const CircleFitResult fit = fit_circle_ransac(
            rim_points,
            cfg.ransac_inlier_thresh_px,
            cfg.ransac_max_iterations,
            static_cast<std::uint32_t>(cfg.ransac_seed));

        if (!fit.valid) {
            if (debug) {
                pdbg.status = "ransac_invalid";
                debug->proposals.push_back(std::move(pdbg));
            }
            continue;
        }

        const double inlier_ratio =
            static_cast<double>(fit.inlier_count) / static_cast<double>(cfg.rim_num_rays);
        const double r_fit = static_cast<double>(fit.circle.radius);
        pdbg.fitted = fit.circle;
        pdbg.inliers = fit.inlier_count;
        pdbg.inlier_ratio = inlier_ratio;

        if (inlier_ratio < cfg.ransac_min_inlier_ratio) {
            if (debug) {
                pdbg.status = "low_inlier_ratio";
                debug->proposals.push_back(std::move(pdbg));
            }
            continue;
        }
        if (r_fit < min_r || r_fit > max_r) {
            if (debug) {
                pdbg.status = "radius_oob";
                debug->proposals.push_back(std::move(pdbg));
            }
            continue;
        }

        const BodyCheckResult body = validate_local_body_foreground(lab_work, grad_mag, fit.circle, cfg);
        pdbg.body_fg_fraction = body.fg_fraction;
        pdbg.covered_octants = body.covered_octants;

        if (!body.ok) {
            if (debug) {
                pdbg.status = "low_body_fg";
                debug->proposals.push_back(std::move(pdbg));
            }
            continue;
        }

        std::size_t dbg_idx = 0;
        if (debug) {
            pdbg.status = "candidate";
            dbg_idx = debug->proposals.size();
            debug->proposals.push_back(std::move(pdbg));
        }
        candidates.push_back({fit.circle, dbg_idx});
    }

    return suppress_overlapping_circles(candidates, debug);
}

std::vector<Circle> detect_outer_circles_contour(const cv::Mat& lab_work,
                                                 const cv::Mat& gray_work,
                                                 const PipelineConfig& cfg,
                                                 DetectorDebug* debug,
                                                 const cv::Mat* precomputed_grad_mag) {
    validate_detector_inputs(lab_work, gray_work);

    const double short_side = static_cast<double>(std::min(lab_work.cols, lab_work.rows));
    const double min_r = cfg.min_radius_ratio * short_side;
    const double max_r = cfg.max_radius_ratio * short_side;

    cv::Mat lab_smooth;
    cv::GaussianBlur(lab_work, lab_smooth, cv::Size(0, 0), 1.0);
    std::vector<cv::Mat> lab_ch;
    cv::split(lab_smooth, lab_ch);

    cv::Mat edge_l;
    cv::Mat edge_a;
    cv::Mat edge_b;
    cv::Canny(lab_ch[0], edge_l, cfg.contour_canny_l_low, cfg.contour_canny_l_high);
    cv::Canny(lab_ch[1], edge_a, cfg.contour_canny_ab_low, cfg.contour_canny_ab_high);
    cv::Canny(lab_ch[2], edge_b, cfg.contour_canny_ab_low, cfg.contour_canny_ab_high);

    cv::Mat edge_map = edge_l | edge_a | edge_b;
    const cv::Mat k3 = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
    const cv::Mat k5 = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::morphologyEx(edge_map, edge_map, cv::MORPH_CLOSE, k3);

    cv::Mat edge_support_map;
    cv::dilate(edge_map, edge_support_map, k5);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(edge_map, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);

    if (debug) {
        debug->fg_mask = edge_map.clone();
        debug->num_contours = static_cast<int>(contours.size());
        debug->proposals.clear();
    }

    cv::Mat owned_grad_mag;
    const cv::Mat* grad_mag_ptr = precomputed_grad_mag;
    if (!grad_mag_ptr || grad_mag_ptr->empty() ||
        grad_mag_ptr->size() != gray_work.size() ||
        grad_mag_ptr->type() != CV_32FC1) {
        cv::Mat gray_blur;
        cv::GaussianBlur(gray_work, gray_blur, cv::Size(0, 0), 1.0);
        cv::Mat gx;
        cv::Mat gy;
        cv::Sobel(gray_blur, gx, CV_32F, 1, 0, 3, 1.0 / 8.0);
        cv::Sobel(gray_blur, gy, CV_32F, 0, 1, 3, 1.0 / 8.0);
        cv::magnitude(gx, gy, owned_grad_mag);
        grad_mag_ptr = &owned_grad_mag;
    }
    const cv::Mat& grad_mag = *grad_mag_ptr;
    std::vector<CandidateEntry> candidates;
    const int ransac_iters = std::min(150, cfg.ransac_max_iterations);

    for (const auto& contour : contours) {
        if (contour.size() < 12) {
            continue;
        }

        cv::Point2f enc_c;
        float enc_r = 0.0f;
        cv::minEnclosingCircle(contour, enc_c, enc_r);
        if (static_cast<double>(enc_r) < 0.80 * min_r ||
            static_cast<double>(enc_r) > 1.35 * max_r) {
            continue;
        }

        std::vector<cv::Point> hull;
        cv::convexHull(contour, hull);
        const double hull_area = cv::contourArea(hull);
        const double hull_fill = hull_area / (kPi * static_cast<double>(enc_r) * static_cast<double>(enc_r));
        if (hull_fill < cfg.contour_min_hull_fill) {
            continue;
        }

        ProposalDebug pdbg;
        pdbg.proposal = Circle{enc_c, enc_r};

        std::vector<cv::Point2f> outer_pts;
        outer_pts.reserve(contour.size());
        const float rim_min_d = 0.78f * enc_r;
        for (const auto& pt : contour) {
            const float dx = static_cast<float>(pt.x) - enc_c.x;
            const float dy = static_cast<float>(pt.y) - enc_c.y;
            if (std::hypot(dx, dy) >= rim_min_d) {
                outer_pts.emplace_back(static_cast<float>(pt.x), static_cast<float>(pt.y));
            }
        }

        if (outer_pts.size() > 180) {
            std::vector<cv::Point2f> sampled;
            sampled.reserve(180);
            for (int i = 0; i < 180; ++i) {
                const std::size_t idx =
                    (static_cast<std::size_t>(i) * outer_pts.size()) / 180U;
                sampled.push_back(outer_pts[idx]);
            }
            outer_pts = std::move(sampled);
        }

        pdbg.rim_points = static_cast<int>(outer_pts.size());
        if (outer_pts.size() < 8) {
            if (debug) {
                pdbg.status = "few_rim_pts";
                debug->proposals.push_back(std::move(pdbg));
            }
            continue;
        }

        const CircleFitResult fit = fit_circle_ransac(
            outer_pts,
            cfg.ransac_inlier_thresh_px,
            ransac_iters,
            static_cast<std::uint32_t>(cfg.ransac_seed));

        if (!fit.valid) {
            if (debug) {
                pdbg.status = "ransac_invalid";
                debug->proposals.push_back(std::move(pdbg));
            }
            continue;
        }

        pdbg.fitted = fit.circle;
        const double r_fit = static_cast<double>(fit.circle.radius);
        if (r_fit < min_r || r_fit > max_r) {
            if (debug) {
                pdbg.status = "radius_oob";
                debug->proposals.push_back(std::move(pdbg));
            }
            continue;
        }

        int edge_hits = 0;
        for (int k = 0; k < cfg.rim_num_rays; ++k) {
            const double theta = (2.0 * kPi * static_cast<double>(k)) / static_cast<double>(cfg.rim_num_rays);
            const int px = static_cast<int>(std::lround(
                static_cast<double>(fit.circle.center.x) + r_fit * std::cos(theta)));
            const int py = static_cast<int>(std::lround(
                static_cast<double>(fit.circle.center.y) + r_fit * std::sin(theta)));
            if (px >= 0 && py >= 0 && px < edge_support_map.cols && py < edge_support_map.rows) {
                if (edge_support_map.at<uchar>(py, px) > 0) {
                    ++edge_hits;
                }
            }
        }

        const double edge_support =
            static_cast<double>(edge_hits) / static_cast<double>(cfg.rim_num_rays);
        pdbg.inliers = edge_hits;
        pdbg.inlier_ratio = edge_support;

        if (edge_support < cfg.contour_min_edge_support) {
            if (debug) {
                pdbg.status = "low_inlier_ratio";
                debug->proposals.push_back(std::move(pdbg));
            }
            continue;
        }

        const BodyCheckResult body = validate_local_body_foreground(lab_work, grad_mag, fit.circle, cfg);
        pdbg.body_fg_fraction = body.fg_fraction;
        pdbg.covered_octants = body.covered_octants;

        if (!body.ok) {
            if (debug) {
                pdbg.status = "low_body_fg";
                debug->proposals.push_back(std::move(pdbg));
            }
            continue;
        }

        std::size_t dbg_idx = 0;
        if (debug) {
            pdbg.status = "candidate";
            dbg_idx = debug->proposals.size();
            debug->proposals.push_back(std::move(pdbg));
        }
        candidates.push_back({fit.circle, dbg_idx});
    }

    return suppress_overlapping_circles(candidates, debug);
}

}  // namespace coin_washer
