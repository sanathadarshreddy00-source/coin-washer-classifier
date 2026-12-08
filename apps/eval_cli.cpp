#include "coin_washer/config.hpp"
#include "coin_washer/evaluation.hpp"
#include "coin_washer/pipeline.hpp"
#include "coin_washer/visualization.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

void print_usage(const char* exe_name) {
    std::cout << "Usage: " << exe_name
              << " --images <dir> --annotations <csv> [--splits <csv>] [--split <all|dev|test>]"
              << " [--config <yaml>] [--iou-thresh <0.5>] [--report <md_path>] [--vis-dir <dir>]"
              << " [--vis-max-dim <0>]\n";
}

cv::Mat draw_gt_overlay(const cv::Mat& vis_image,
                        const std::vector<coin_washer::GroundTruthObject>& gt) {
    cv::Mat out = vis_image.clone();
    for (const auto& obj : gt) {
        const cv::Point center(
            static_cast<int>(std::lround(obj.circle.center.x)),
            static_cast<int>(std::lround(obj.circle.center.y)));
        const int radius = std::max(1, static_cast<int>(std::lround(obj.circle.radius)));
        cv::circle(out, center, radius, cv::Scalar(40, 220, 40), 2, cv::LINE_AA);
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path images_dir;
    std::filesystem::path annotations_csv;
    std::filesystem::path splits_csv;
    std::string split_filter = "all";
    std::filesystem::path config_path;
    double iou_threshold = 0.5;
    std::filesystem::path report_path;
    std::filesystem::path vis_dir;
    int vis_max_dim = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--images" && i + 1 < argc) {
            images_dir = argv[++i];
        } else if (arg == "--annotations" && i + 1 < argc) {
            annotations_csv = argv[++i];
        } else if (arg == "--splits" && i + 1 < argc) {
            splits_csv = argv[++i];
        } else if (arg == "--split" && i + 1 < argc) {
            split_filter = argv[++i];
        } else if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else if (arg == "--iou-thresh" && i + 1 < argc) {
            iou_threshold = std::stod(argv[++i]);
        } else if (arg == "--report" && i + 1 < argc) {
            report_path = argv[++i];
        } else if (arg == "--vis-dir" && i + 1 < argc) {
            vis_dir = argv[++i];
        } else if (arg == "--vis-max-dim" && i + 1 < argc) {
            vis_max_dim = std::stoi(argv[++i]);
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (images_dir.empty() || annotations_csv.empty()) {
        std::cerr << "Error: --images and --annotations are required.\n";
        print_usage(argv[0]);
        return 1;
    }

    if (split_filter != "all" && split_filter != "dev" && split_filter != "test") {
        std::cerr << "Error: --split must be one of: all, dev, test.\n";
        return 1;
    }

    try {
        const coin_washer::PipelineConfig cfg = config_path.empty()
            ? coin_washer::PipelineConfig{}
            : coin_washer::PipelineConfig::load_yaml(config_path);
        const std::string config_label = config_path.empty() ? "defaults" : config_path.string();

        const auto annotations = coin_washer::load_annotations_csv(annotations_csv);
        std::map<std::string, std::vector<coin_washer::GroundTruthObject>> gt_by_image;
        std::set<std::string> image_names;
        for (const auto& obj : annotations) {
            gt_by_image[obj.image].push_back(obj);
            image_names.insert(obj.image);
        }

        std::map<std::string, coin_washer::SplitEntry> splits;
        if (!splits_csv.empty()) {
            splits = coin_washer::load_splits_csv(splits_csv);
            for (const auto& [name, entry] : splits) {
                if (split_filter == "all" || entry.split == split_filter) {
                    image_names.insert(name);
                }
            }
        }

        if (split_filter != "all" && splits_csv.empty()) {
            throw std::runtime_error("--splits must be provided when --split is not 'all'.");
        }

        if (!vis_dir.empty()) {
            std::filesystem::create_directories(vis_dir);
        }

        const coin_washer::CoinWasherPipeline pipeline(cfg);
        std::vector<coin_washer::ImageEvalResult> per_image;

        for (const auto& name : image_names) {
            std::string img_split;
            if (!splits.empty()) {
                const auto sp_it = splits.find(name);
                if (sp_it != splits.end()) {
                    img_split = sp_it->second.split;
                }
                if (split_filter != "all" && img_split != split_filter) {
                    continue;
                }
            }

            const std::filesystem::path img_path = images_dir / name;
            const cv::Mat img = cv::imread(img_path.string(), cv::IMREAD_COLOR);
            if (img.empty()) {
                throw std::runtime_error("Failed to read image: " + img_path.string());
            }

            const auto gt_it = gt_by_image.find(name);
            const std::vector<coin_washer::GroundTruthObject> empty_gt;
            const auto& gt = (gt_it != gt_by_image.end()) ? gt_it->second : empty_gt;

            const auto result = pipeline.run(img);
            per_image.push_back(coin_washer::evaluate_image(
                name, gt, result.detections, iou_threshold, result.runtime_ms, img_split));

            if (!vis_dir.empty()) {
                const cv::Mat pred_vis = coin_washer::draw_detections(img, result);
                cv::Mat combined = draw_gt_overlay(pred_vis, gt);
                if (vis_max_dim > 0) {
                    const int max_side = std::max(combined.rows, combined.cols);
                    if (max_side > vis_max_dim) {
                        const double scale = static_cast<double>(vis_max_dim) /
                                             static_cast<double>(max_side);
                        cv::Mat resized;
                        cv::resize(combined, resized, cv::Size(), scale, scale, cv::INTER_AREA);
                        combined = resized;
                    }
                }
                const std::filesystem::path out_path = vis_dir / name;
                if (!cv::imwrite(out_path.string(), combined)) {
                    throw std::runtime_error("Failed to write visualization: " + out_path.string());
                }
            }
        }

        const auto summary = coin_washer::aggregate_eval(per_image);
        const std::string report = coin_washer::format_eval_markdown(
            per_image, summary, split_filter, iou_threshold, config_label);

        std::cout << report;

        if (!report_path.empty()) {
            if (report_path.has_parent_path()) {
                std::filesystem::create_directories(report_path.parent_path());
            }
            std::ofstream out(report_path, std::ios::trunc);
            if (!out.is_open()) {
                throw std::runtime_error("Failed to open report file for writing: " + report_path.string());
            }
            out << report;
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
