#pragma once

#include "coin_washer/types.hpp"

namespace coin_washer {

/// Exact analytical Intersection-over-Union (IoU) of two circles in [0, 1].
/// Returns 0.0 if either radius is non-positive or the circles are disjoint.
double circle_iou(const Circle& a, const Circle& b);

/// Euclidean distance in pixels between two circle centers.
double center_distance(const Circle& a, const Circle& b);

}  // namespace coin_washer
