#pragma once

#include "coin_washer/types.hpp"

#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace coin_washer {

/// Annotated ground-truth object in full-resolution cv::imread(IMREAD_COLOR) pixel coordinates.
struct GroundTruthObject {
    std::string image;
    ObjectClass label = ObjectClass::Unknown;
    Circle circle;
};

/// Scene-grouped dataset split entry.
struct SplitEntry {
    std::string image;
    std::string scene_id;
    std::string split;
};

/// Parses "coin", "washer", or "unknown" (case-insensitive); throws std::invalid_argument otherwise.
ObjectClass parse_object_class(const std::string& text);

/// Loads annotations from CSV (`image,class,cx,cy,radius`).
std::vector<GroundTruthObject> load_annotations_csv(const std::filesystem::path& path);

/// Saves annotations to CSV (`image,class,cx,cy,radius`), sorted deterministically by image name.
void save_annotations_csv(const std::filesystem::path& path,
                          const std::vector<GroundTruthObject>& annotations);

/// Loads split manifest from CSV (`image,scene_id,split`), keyed by image filename.
std::map<std::string, SplitEntry> load_splits_csv(const std::filesystem::path& path);

/// Per-image detection and classification evaluation metrics.
struct ImageEvalResult {
    std::string image;
    std::string split;

    int gt_count = 0;
    int pred_count = 0;
    int tp = 0;
    int fp = 0;
    int fn = 0;

    double sum_iou = 0.0;
    double sum_center_err_px = 0.0;
    double sum_radius_rel_err = 0.0;

    int coin_as_coin = 0;
    int coin_as_washer = 0;
    int coin_as_unknown = 0;
    int washer_as_coin = 0;
    int washer_as_washer = 0;
    int washer_as_unknown = 0;

    double runtime_ms = 0.0;

    double precision() const noexcept;
    double recall() const noexcept;
    double f1() const noexcept;
    double mean_iou() const noexcept;
    double mean_center_err_px() const noexcept;
    double mean_radius_rel_err() const noexcept;
    double classification_accuracy() const noexcept;
};

/// Aggregated micro-averaged evaluation summary across multiple images.
struct DatasetEvalSummary {
    int num_images = 0;
    int gt_count = 0;
    int pred_count = 0;
    int tp = 0;
    int fp = 0;
    int fn = 0;

    double sum_iou = 0.0;
    double sum_center_err_px = 0.0;
    double sum_radius_rel_err = 0.0;

    int coin_as_coin = 0;
    int coin_as_washer = 0;
    int coin_as_unknown = 0;
    int washer_as_coin = 0;
    int washer_as_washer = 0;
    int washer_as_unknown = 0;

    double total_runtime_ms = 0.0;

    double mean_runtime_ms() const noexcept;
    double precision() const noexcept;
    double recall() const noexcept;
    double f1() const noexcept;
    double mean_iou() const noexcept;
    double mean_center_err_px() const noexcept;
    double mean_radius_rel_err() const noexcept;
    double classification_accuracy() const noexcept;
};

/// Evaluates predictions against ground truth using strict 1-to-1 greedy IoU matching.
ImageEvalResult evaluate_image(const std::string& image_name,
                               const std::vector<GroundTruthObject>& gt,
                               const std::vector<Detection>& preds,
                               double iou_threshold = 0.5,
                               double runtime_ms = 0.0,
                               const std::string& split = "");

/// Aggregates per-image results into a micro-averaged dataset summary.
DatasetEvalSummary aggregate_eval(const std::vector<ImageEvalResult>& results);

/// Formats a markdown evaluation report covering summary, confusion matrix, and per-image breakdown.
std::string format_eval_markdown(const std::vector<ImageEvalResult>& per_image,
                                 const DatasetEvalSummary& summary,
                                 const std::string& split_filter,
                                 double iou_threshold,
                                 const std::string& config_label);

}  // namespace coin_washer
