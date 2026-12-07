#include "coin_washer/evaluation.hpp"

#include "coin_washer/metrics.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace coin_washer {
namespace {

std::string trim(const std::string& s) {
    std::size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    std::size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

std::string to_lower(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::stringstream ss(line);
    std::string item;
    while (std::getline(ss, item, ',')) {
        fields.push_back(trim(item));
    }
    if (!line.empty() && line.back() == ',') {
        fields.emplace_back();
    }
    return fields;
}

double safe_div(double num, double den) noexcept {
    return (den > 0.0) ? (num / den) : 0.0;
}

double compute_precision(int tp, int fp) noexcept {
    return safe_div(static_cast<double>(tp), static_cast<double>(tp + fp));
}

double compute_recall(int tp, int fn) noexcept {
    return safe_div(static_cast<double>(tp), static_cast<double>(tp + fn));
}

double compute_f1(int tp, int fp, int fn) noexcept {
    const double p = compute_precision(tp, fp);
    const double r = compute_recall(tp, fn);
    return safe_div(2.0 * p * r, p + r);
}

double compute_class_acc(int cc, int cw, int cu, int wc, int ww, int wu) noexcept {
    const int total = cc + cw + cu + wc + ww + wu;
    return safe_div(static_cast<double>(cc + ww), static_cast<double>(total));
}

}  // namespace

ObjectClass parse_object_class(const std::string& text) {
    const std::string norm = to_lower(trim(text));
    if (norm == "coin") {
        return ObjectClass::Coin;
    }
    if (norm == "washer") {
        return ObjectClass::Washer;
    }
    if (norm == "unknown") {
        return ObjectClass::Unknown;
    }
    throw std::invalid_argument("Invalid ObjectClass string: '" + text + "'");
}

std::vector<GroundTruthObject> load_annotations_csv(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open annotations CSV: " + path.string());
    }

    std::vector<GroundTruthObject> result;
    std::string line;
    int line_num = 0;
    bool header_seen = false;

    while (std::getline(in, line)) {
        ++line_num;
        const std::string cleaned = trim(line);
        if (cleaned.empty()) {
            continue;
        }
        const auto cols = split_csv_line(cleaned);
        if (!header_seen) {
            if (cols.size() != 5 || cols[0] != "image" || cols[1] != "class" ||
                cols[2] != "cx" || cols[3] != "cy" || cols[4] != "radius") {
                throw std::runtime_error("Invalid annotations CSV header at line " +
                                         std::to_string(line_num) + ": " + cleaned);
            }
            header_seen = true;
            continue;
        }

        if (cols.size() != 5) {
            throw std::runtime_error("Malformed annotation row at line " + std::to_string(line_num));
        }

        GroundTruthObject obj;
        obj.image = cols[0];
        obj.label = parse_object_class(cols[1]);
        try {
            obj.circle.center.x = std::stof(cols[2]);
            obj.circle.center.y = std::stof(cols[3]);
            obj.circle.radius = std::stof(cols[4]);
        } catch (const std::exception&) {
            throw std::runtime_error("Invalid numeric coordinate at line " + std::to_string(line_num));
        }

        if (obj.image.empty() || obj.circle.radius <= 0.0f) {
            throw std::runtime_error("Invalid annotation values at line " + std::to_string(line_num));
        }
        result.push_back(std::move(obj));
    }

    if (!header_seen) {
        throw std::runtime_error("Empty annotations CSV (missing header): " + path.string());
    }
    return result;
}

void save_annotations_csv(const std::filesystem::path& path,
                          const std::vector<GroundTruthObject>& annotations) {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }

    std::vector<GroundTruthObject> sorted = annotations;
    std::stable_sort(sorted.begin(), sorted.end(), [](const GroundTruthObject& a, const GroundTruthObject& b) {
        return a.image < b.image;
    });

    std::ofstream out(path, std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open annotations CSV for writing: " + path.string());
    }

    out << "image,class,cx,cy,radius\n";
    out << std::fixed << std::setprecision(2);
    for (const auto& obj : sorted) {
        out << obj.image << ','
            << to_string(obj.label) << ','
            << obj.circle.center.x << ','
            << obj.circle.center.y << ','
            << obj.circle.radius << '\n';
    }
    if (!out.good()) {
        throw std::runtime_error("Failed while writing annotations CSV: " + path.string());
    }
}

std::map<std::string, SplitEntry> load_splits_csv(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open splits CSV: " + path.string());
    }

    std::map<std::string, SplitEntry> entries;
    std::string line;
    int line_num = 0;
    bool header_seen = false;

    while (std::getline(in, line)) {
        ++line_num;
        const std::string cleaned = trim(line);
        if (cleaned.empty()) {
            continue;
        }
        const auto cols = split_csv_line(cleaned);
        if (!header_seen) {
            if (cols.size() != 3 || cols[0] != "image" || cols[1] != "scene_id" || cols[2] != "split") {
                throw std::runtime_error("Invalid splits CSV header at line " +
                                         std::to_string(line_num) + ": " + cleaned);
            }
            header_seen = true;
            continue;
        }

        if (cols.size() != 3 || cols[0].empty() || cols[1].empty() || cols[2].empty()) {
            throw std::runtime_error("Malformed split row at line " + std::to_string(line_num));
        }

        SplitEntry entry{cols[0], cols[1], to_lower(cols[2])};
        if (entry.split != "dev" && entry.split != "test") {
            throw std::runtime_error("Invalid split value '" + cols[2] + "' at line " +
                                     std::to_string(line_num));
        }
        if (!entries.emplace(entry.image, entry).second) {
            throw std::runtime_error("Duplicate image in splits CSV: " + entry.image);
        }
    }

    if (!header_seen) {
        throw std::runtime_error("Empty splits CSV (missing header): " + path.string());
    }
    return entries;
}

double ImageEvalResult::precision() const noexcept { return compute_precision(tp, fp); }
double ImageEvalResult::recall() const noexcept { return compute_recall(tp, fn); }
double ImageEvalResult::f1() const noexcept { return compute_f1(tp, fp, fn); }
double ImageEvalResult::mean_iou() const noexcept { return safe_div(sum_iou, static_cast<double>(tp)); }
double ImageEvalResult::mean_center_err_px() const noexcept {
    return safe_div(sum_center_err_px, static_cast<double>(tp));
}
double ImageEvalResult::mean_radius_rel_err() const noexcept {
    return safe_div(sum_radius_rel_err, static_cast<double>(tp));
}
double ImageEvalResult::classification_accuracy() const noexcept {
    return compute_class_acc(coin_as_coin, coin_as_washer, coin_as_unknown,
                             washer_as_coin, washer_as_washer, washer_as_unknown);
}

double DatasetEvalSummary::mean_runtime_ms() const noexcept {
    return safe_div(total_runtime_ms, static_cast<double>(num_images));
}
double DatasetEvalSummary::precision() const noexcept { return compute_precision(tp, fp); }
double DatasetEvalSummary::recall() const noexcept { return compute_recall(tp, fn); }
double DatasetEvalSummary::f1() const noexcept { return compute_f1(tp, fp, fn); }
double DatasetEvalSummary::mean_iou() const noexcept { return safe_div(sum_iou, static_cast<double>(tp)); }
double DatasetEvalSummary::mean_center_err_px() const noexcept {
    return safe_div(sum_center_err_px, static_cast<double>(tp));
}
double DatasetEvalSummary::mean_radius_rel_err() const noexcept {
    return safe_div(sum_radius_rel_err, static_cast<double>(tp));
}
double DatasetEvalSummary::classification_accuracy() const noexcept {
    return compute_class_acc(coin_as_coin, coin_as_washer, coin_as_unknown,
                             washer_as_coin, washer_as_washer, washer_as_unknown);
}

ImageEvalResult evaluate_image(const std::string& image_name,
                               const std::vector<GroundTruthObject>& gt,
                               const std::vector<Detection>& preds,
                               double iou_threshold,
                               double runtime_ms,
                               const std::string& split) {
    if (iou_threshold <= 0.0 || iou_threshold > 1.0) {
        throw std::invalid_argument("iou_threshold must be in (0, 1].");
    }

    ImageEvalResult res;
    res.image = image_name;
    res.split = split;
    res.gt_count = static_cast<int>(gt.size());
    res.pred_count = static_cast<int>(preds.size());
    res.runtime_ms = runtime_ms;

    struct CandidatePair {
        double iou;
        std::size_t gt_idx;
        std::size_t pred_idx;
    };

    std::vector<CandidatePair> candidates;
    candidates.reserve(gt.size() * preds.size());
    for (std::size_t g = 0; g < gt.size(); ++g) {
        for (std::size_t p = 0; p < preds.size(); ++p) {
            const double iou = circle_iou(gt[g].circle, preds[p].circle);
            if (iou >= iou_threshold) {
                candidates.push_back({iou, g, p});
            }
        }
    }

    std::sort(candidates.begin(), candidates.end(), [](const CandidatePair& a, const CandidatePair& b) {
        if (a.iou != b.iou) {
            return a.iou > b.iou;
        }
        return std::tie(a.gt_idx, a.pred_idx) < std::tie(b.gt_idx, b.pred_idx);
    });

    std::vector<bool> gt_matched(gt.size(), false);
    std::vector<bool> pred_matched(preds.size(), false);

    for (const auto& pair : candidates) {
        if (gt_matched[pair.gt_idx] || pred_matched[pair.pred_idx]) {
            continue;
        }
        gt_matched[pair.gt_idx] = true;
        pred_matched[pair.pred_idx] = true;

        const auto& gt_obj = gt[pair.gt_idx];
        const auto& pred_obj = preds[pair.pred_idx];

        ++res.tp;
        res.sum_iou += pair.iou;
        res.sum_center_err_px += center_distance(gt_obj.circle, pred_obj.circle);
        if (gt_obj.circle.radius > 0.0f) {
            res.sum_radius_rel_err +=
                std::abs(static_cast<double>(pred_obj.circle.radius) -
                         static_cast<double>(gt_obj.circle.radius)) /
                static_cast<double>(gt_obj.circle.radius);
        }

        if (gt_obj.label == ObjectClass::Coin) {
            if (pred_obj.label == ObjectClass::Coin) {
                ++res.coin_as_coin;
            } else if (pred_obj.label == ObjectClass::Washer) {
                ++res.coin_as_washer;
            } else {
                ++res.coin_as_unknown;
            }
        } else if (gt_obj.label == ObjectClass::Washer) {
            if (pred_obj.label == ObjectClass::Coin) {
                ++res.washer_as_coin;
            } else if (pred_obj.label == ObjectClass::Washer) {
                ++res.washer_as_washer;
            } else {
                ++res.washer_as_unknown;
            }
        }
    }

    res.fp = res.pred_count - res.tp;
    res.fn = res.gt_count - res.tp;
    return res;
}

DatasetEvalSummary aggregate_eval(const std::vector<ImageEvalResult>& results) {
    DatasetEvalSummary summary;
    summary.num_images = static_cast<int>(results.size());
    for (const auto& r : results) {
        summary.gt_count += r.gt_count;
        summary.pred_count += r.pred_count;
        summary.tp += r.tp;
        summary.fp += r.fp;
        summary.fn += r.fn;
        summary.sum_iou += r.sum_iou;
        summary.sum_center_err_px += r.sum_center_err_px;
        summary.sum_radius_rel_err += r.sum_radius_rel_err;
        summary.coin_as_coin += r.coin_as_coin;
        summary.coin_as_washer += r.coin_as_washer;
        summary.coin_as_unknown += r.coin_as_unknown;
        summary.washer_as_coin += r.washer_as_coin;
        summary.washer_as_washer += r.washer_as_washer;
        summary.washer_as_unknown += r.washer_as_unknown;
        summary.total_runtime_ms += r.runtime_ms;
    }
    return summary;
}

std::string format_eval_markdown(const std::vector<ImageEvalResult>& per_image,
                                 const DatasetEvalSummary& summary,
                                 const std::string& split_filter,
                                 double iou_threshold,
                                 const std::string& config_label) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);

    os << "# Evaluation Report\n\n"
       << "- **Split:** `" << split_filter << "`\n"
       << "- **IoU Threshold:** " << iou_threshold << "\n"
       << "- **Config:** `" << config_label << "`\n"
       << "- **Images Evaluated:** " << summary.num_images << "\n\n";

    os << "## Detection Summary\n\n"
       << "| GT | Pred | TP | FP | FN | Precision | Recall | F1 | Mean IoU | Center Err (px) | Radius Rel Err (%) | Mean Runtime (ms) |\n"
       << "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
       << "| " << summary.gt_count
       << " | " << summary.pred_count
       << " | " << summary.tp
       << " | " << summary.fp
       << " | " << summary.fn
       << " | " << summary.precision()
       << " | " << summary.recall()
       << " | " << summary.f1()
       << " | " << summary.mean_iou()
       << " | " << std::setprecision(2) << summary.mean_center_err_px()
       << " | " << std::setprecision(2) << (summary.mean_radius_rel_err() * 100.0)
       << " | " << std::setprecision(2) << summary.mean_runtime_ms()
       << " |\n\n";

    os << "## Classification Confusion Matrix (Matched Detections)\n\n"
       << "- **Matched Classification Accuracy:** " << std::setprecision(3)
       << summary.classification_accuracy() << "\n\n"
       << "| GT \\ Pred | Coin | Washer | Unknown |\n"
       << "|---|---:|---:|---:|\n"
       << "| **Coin** | " << summary.coin_as_coin << " | " << summary.coin_as_washer
       << " | " << summary.coin_as_unknown << " |\n"
       << "| **Washer** | " << summary.washer_as_coin << " | " << summary.washer_as_washer
       << " | " << summary.washer_as_unknown << " |\n\n";

    os << "## Per-Image Breakdown\n\n"
       << "| Image | Split | GT | Pred | TP | FP | FN | Precision | Recall | F1 | Class Acc | Runtime (ms) |\n"
       << "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";

    for (const auto& r : per_image) {
        os << std::setprecision(3)
           << "| `" << r.image << "` | " << (r.split.empty() ? "-" : r.split)
           << " | " << r.gt_count
           << " | " << r.pred_count
           << " | " << r.tp
           << " | " << r.fp
           << " | " << r.fn
           << " | " << r.precision()
           << " | " << r.recall()
           << " | " << r.f1()
           << " | " << r.classification_accuracy()
           << " | " << std::setprecision(2) << r.runtime_ms
           << " |\n";
    }

    return os.str();
}

}  // namespace coin_washer
