#include "coin_washer/metrics.hpp"

#include <algorithm>
#include <cmath>

namespace coin_washer {
namespace {

constexpr double kPi = 3.14159265358979323846;

}  // namespace

double center_distance(const Circle& a, const Circle& b) {
    const double dx = static_cast<double>(a.center.x) - static_cast<double>(b.center.x);
    const double dy = static_cast<double>(a.center.y) - static_cast<double>(b.center.y);
    return std::hypot(dx, dy);
}

double circle_iou(const Circle& a, const Circle& b) {
    const double r1 = static_cast<double>(a.radius);
    const double r2 = static_cast<double>(b.radius);
    if (r1 <= 0.0 || r2 <= 0.0) {
        return 0.0;
    }

    const double area1 = kPi * r1 * r1;
    const double area2 = kPi * r2 * r2;
    const double d = center_distance(a, b);

    if (d >= r1 + r2) {
        return 0.0;
    }

    double intersection = 0.0;
    if (d <= std::abs(r1 - r2)) {
        const double r_min = std::min(r1, r2);
        intersection = kPi * r_min * r_min;
    } else {
        const double d2 = d * d;
        const double r1_2 = r1 * r1;
        const double r2_2 = r2 * r2;

        const double cos_alpha = std::clamp((d2 + r1_2 - r2_2) / (2.0 * d * r1), -1.0, 1.0);
        const double cos_beta = std::clamp((d2 + r2_2 - r1_2) / (2.0 * d * r2), -1.0, 1.0);

        const double alpha = std::acos(cos_alpha);
        const double beta = std::acos(cos_beta);

        const double term = (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2);
        const double triangle_term = 0.5 * std::sqrt(std::max(0.0, term));
        intersection = r1_2 * alpha + r2_2 * beta - triangle_term;
    }

    const double union_area = area1 + area2 - intersection;
    if (union_area <= 0.0) {
        return 0.0;
    }
    return std::clamp(intersection / union_area, 0.0, 1.0);
}

}  // namespace coin_washer
