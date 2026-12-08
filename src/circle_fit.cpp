#include "coin_washer/circle_fit.hpp"

#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

namespace coin_washer {
namespace {

struct ScoreResult {
    int inliers = 0;
    double mean_residual = std::numeric_limits<double>::infinity();
};

ScoreResult score_circle(const std::vector<cv::Point2f>& points,
                         const Circle& circle,
                         double inlier_threshold_px) {
    int count = 0;
    double residual_sum = 0.0;
    for (const auto& p : points) {
        const double d = std::hypot(
            static_cast<double>(p.x) - static_cast<double>(circle.center.x),
            static_cast<double>(p.y) - static_cast<double>(circle.center.y));
        const double err = std::abs(d - static_cast<double>(circle.radius));
        if (err <= inlier_threshold_px) {
            ++count;
            residual_sum += err;
        }
    }
    ScoreResult res;
    res.inliers = count;
    if (count > 0) {
        res.mean_residual = residual_sum / static_cast<double>(count);
    }
    return res;
}

}  // namespace

std::optional<Circle> circumcircle_3pts(const cv::Point2f& p1,
                                        const cv::Point2f& p2,
                                        const cv::Point2f& p3) {
    const double ax = static_cast<double>(p2.x) - static_cast<double>(p1.x);
    const double ay = static_cast<double>(p2.y) - static_cast<double>(p1.y);
    const double bx = static_cast<double>(p3.x) - static_cast<double>(p1.x);
    const double by = static_cast<double>(p3.y) - static_cast<double>(p1.y);

    const double d = 2.0 * (ax * by - ay * bx);
    if (std::abs(d) < 1e-5) {
        return std::nullopt;
    }

    const double a2 = ax * ax + ay * ay;
    const double b2 = bx * bx + by * by;
    const double ux = (by * a2 - ay * b2) / d;
    const double uy = (ax * b2 - bx * a2) / d;
    const double radius = std::hypot(ux, uy);

    if (!std::isfinite(radius) || radius <= 0.0) {
        return std::nullopt;
    }

    Circle c;
    c.center.x = static_cast<float>(static_cast<double>(p1.x) + ux);
    c.center.y = static_cast<float>(static_cast<double>(p1.y) + uy);
    c.radius = static_cast<float>(radius);
    return c;
}

CircleFitResult fit_circle_kasa(const std::vector<cv::Point2f>& points) {
    CircleFitResult out;
    if (points.size() < 3) {
        return out;
    }

    double mx = 0.0;
    double my = 0.0;
    for (const auto& p : points) {
        mx += static_cast<double>(p.x);
        my += static_cast<double>(p.y);
    }
    const double n = static_cast<double>(points.size());
    mx /= n;
    my /= n;

    cv::Matx33d ata = cv::Matx33d::zeros();
    cv::Vec3d atb(0.0, 0.0, 0.0);

    for (const auto& p : points) {
        const double x = static_cast<double>(p.x) - mx;
        const double y = static_cast<double>(p.y) - my;
        const double r2 = x * x + y * y;
        const cv::Vec3d row(2.0 * x, 2.0 * y, 1.0);

        for (int r = 0; r < 3; ++r) {
            atb(r) += row(r) * r2;
            for (int c = 0; c < 3; ++c) {
                ata(r, c) += row(r) * row(c);
            }
        }
    }

    cv::Vec3d sol;
    if (!cv::solve(cv::Mat(ata), cv::Mat(atb), sol, cv::DECOMP_SVD)) {
        return out;
    }

    const double a = sol(0);
    const double b = sol(1);
    const double r_sq = sol(2) + a * a + b * b;
    if (!std::isfinite(r_sq) || r_sq <= 0.0) {
        return out;
    }

    const double radius = std::sqrt(r_sq);
    if (!std::isfinite(radius) || radius <= 0.0) {
        return out;
    }

    out.circle.center = cv::Point2f(static_cast<float>(mx + a), static_cast<float>(my + b));
    out.circle.radius = static_cast<float>(radius);
    out.inlier_count = static_cast<int>(points.size());

    double residual_sum = 0.0;
    for (const auto& p : points) {
        const double d = std::hypot(
            static_cast<double>(p.x) - static_cast<double>(out.circle.center.x),
            static_cast<double>(p.y) - static_cast<double>(out.circle.center.y));
        residual_sum += std::abs(d - radius);
    }
    out.mean_inlier_residual = residual_sum / n;
    out.valid = true;
    return out;
}

CircleFitResult fit_circle_ransac(const std::vector<cv::Point2f>& points,
                                  double inlier_threshold_px,
                                  int max_iterations,
                                  std::uint32_t seed) {
    CircleFitResult best;
    if (points.size() < 3 || inlier_threshold_px <= 0.0 || max_iterations < 1) {
        return best;
    }

    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::size_t> dist(0, points.size() - 1);

    int best_inliers = 0;
    double best_residual = std::numeric_limits<double>::infinity();
    Circle best_circle;

    for (int iter = 0; iter < max_iterations; ++iter) {
        const std::size_t i1 = dist(rng);
        const std::size_t i2 = dist(rng);
        const std::size_t i3 = dist(rng);
        if (i1 == i2 || i2 == i3 || i1 == i3) {
            continue;
        }

        const auto cand = circumcircle_3pts(points[i1], points[i2], points[i3]);
        if (!cand.has_value()) {
            continue;
        }

        const ScoreResult score = score_circle(points, *cand, inlier_threshold_px);
        if (score.inliers > best_inliers ||
            (score.inliers == best_inliers && score.mean_residual < best_residual)) {
            best_inliers = score.inliers;
            best_residual = score.mean_residual;
            best_circle = *cand;
        }
    }

    if (best_inliers < 3) {
        return best;
    }

    std::vector<cv::Point2f> inlier_pts;
    inlier_pts.reserve(static_cast<std::size_t>(best_inliers));
    for (const auto& p : points) {
        const double d = std::hypot(
            static_cast<double>(p.x) - static_cast<double>(best_circle.center.x),
            static_cast<double>(p.y) - static_cast<double>(best_circle.center.y));
        if (std::abs(d - static_cast<double>(best_circle.radius)) <= inlier_threshold_px) {
            inlier_pts.push_back(p);
        }
    }

    CircleFitResult refit = fit_circle_kasa(inlier_pts);
    if (refit.valid) {
        const ScoreResult refit_score = score_circle(points, refit.circle, inlier_threshold_px);
        if (refit_score.inliers >= best_inliers) {
            best.circle = refit.circle;
            best.inlier_count = refit_score.inliers;
            best.mean_inlier_residual = refit_score.mean_residual;
            best.valid = true;
            return best;
        }
    }

    best.circle = best_circle;
    best.inlier_count = best_inliers;
    best.mean_inlier_residual = best_residual;
    best.valid = true;
    return best;
}

}  // namespace coin_washer
