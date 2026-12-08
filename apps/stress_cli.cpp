#include "coin_washer/config.hpp"
#include "coin_washer/evaluation.hpp"
#include "coin_washer/pipeline.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

struct PerturbationSpec {
    std::string name;
    std::string description;
};

struct PerturbedSample {
    cv::Mat image;
    std::vector<coin_washer::GroundTruthObject> gt;
};

void print_usage(const char* exe_name) {
    std::cout << "Usage: " << exe_name
              << " [--images <dir>] [--annotations <csv>] [--splits <csv>]"
              << " [--split <all|dev|test>] [--config-a <yaml>] [--config-b <yaml>]"
              << " [--iou-thresh <0.5>] [--seed <42>] [--report <md_path>]\n";
}

PerturbedSample apply_perturbation(
    const std::string& condition_name,
    const cv::Mat& src_bgr,
    const std::vector<coin_washer::GroundTruthObject>& src_gt,
    std::uint64_t image_seed) {
    PerturbedSample out;
    out.gt = src_gt;

    if (condition_name == "clean") {
        out.image = src_bgr;
    } else if (condition_name == "darken_0.6x") {
        src_bgr.convertTo(out.image, CV_8U, 0.6, 0.0);
    } else if (condition_name == "brighten_1.35x") {
        src_bgr.convertTo(out.image, CV_8U, 1.35, 0.0);
    } else if (condition_name == "low_contrast_0.5x") {
        src_bgr.convertTo(out.image, CV_8U, 0.5, 64.0);
    } else if (condition_name == "blur_sigma_2.5") {
        cv::GaussianBlur(src_bgr, out.image, cv::Size(0, 0), 2.5);
    } else if (condition_name == "blur_sigma_5.0") {
        cv::GaussianBlur(src_bgr, out.image, cv::Size(0, 0), 5.0);
    } else if (condition_name == "noise_sigma_15") {
        cv::Mat img_16s;
        src_bgr.convertTo(img_16s, CV_16SC3);
        cv::Mat noise_16s(src_bgr.size(), CV_16SC3);
        cv::RNG rng(image_seed);
        rng.fill(noise_16s, cv::RNG::NORMAL, cv::Scalar::all(0.0), cv::Scalar::all(15.0));
        cv::Mat noisy_16s;
        cv::add(img_16s, noise_16s, noisy_16s);
        noisy_16s.convertTo(out.image, CV_8U);
    } else if (condition_name == "scale_0.65x") {
        constexpr float kScale = 0.65f;
        cv::resize(src_bgr, out.image, cv::Size(), kScale, kScale, cv::INTER_AREA);
        for (auto& obj : out.gt) {
            obj.circle.center.x *= kScale;
            obj.circle.center.y *= kScale;
            obj.circle.radius *= kScale;
        }
    } else {
        throw std::runtime_error("Unknown perturbation condition: " + condition_name);
    }

    return out;
}

coin_washer::DatasetEvalSummary run_condition_on_pipeline(
    const coin_washer::CoinWasherPipeline& pipeline,
    const std::string& condition_name,
    const std::vector<std::string>& image_names,
    const std::vector<cv::Mat>& images,
    const std::vector<std::vector<coin_washer::GroundTruthObject>>& gts,
    const std::vector<std::string>& split_names,
    double iou_threshold,
    std::uint64_t seed) {
    std::vector<coin_washer::ImageEvalResult> per_image;
    per_image.reserve(image_names.size());

    for (std::size_t idx = 0; idx < image_names.size(); ++idx) {
        const PerturbedSample sample = apply_perturbation(
            condition_name, images[idx], gts[idx], seed + static_cast<std::uint64_t>(idx) * 1009ULL);
        const auto result = pipeline.run(sample.image);
        per_image.push_back(coin_washer::evaluate_image(
            image_names[idx], sample.gt, result.detections, iou_threshold,
            result.runtime_ms, split_names[idx]));
    }

    return coin_washer::aggregate_eval(per_image);
}

std::string format_fixed(double v, int precision) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << v;
    return oss.str();
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path images_dir = "data/raw";
    std::filesystem::path annotations_csv = "data/ground_truth/annotations.csv";
    std::filesystem::path splits_csv = "data/ground_truth/splits.csv";
    std::string split_filter = "test";
    std::filesystem::path config_a_path = "configs/default.yaml";
    std::filesystem::path config_b_path = "configs/contour_svm.yaml";
    double iou_threshold = 0.5;
    std::uint64_t seed = 42ULL;
    std::filesystem::path report_path;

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
        } else if (arg == "--config-a" && i + 1 < argc) {
            config_a_path = argv[++i];
        } else if (arg == "--config-b" && i + 1 < argc) {
            config_b_path = argv[++i];
        } else if (arg == "--iou-thresh" && i + 1 < argc) {
            iou_threshold = std::stod(argv[++i]);
        } else if (arg == "--seed" && i + 1 < argc) {
            seed = std::stoull(argv[++i]);
        } else if (arg == "--report" && i + 1 < argc) {
            report_path = argv[++i];
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << '\n';
            print_usage(argv[0]);
            return 1;
        }
    }

    try {
        const auto cfg_a = coin_washer::PipelineConfig::load_yaml(config_a_path);
        const auto cfg_b = coin_washer::PipelineConfig::load_yaml(config_b_path);
        const coin_washer::CoinWasherPipeline pipeline_a(cfg_a);
        const coin_washer::CoinWasherPipeline pipeline_b(cfg_b);

        const auto annotations = coin_washer::load_annotations_csv(annotations_csv);
        std::map<std::string, std::vector<coin_washer::GroundTruthObject>> gt_by_image;
        std::set<std::string> candidate_names;
        for (const auto& obj : annotations) {
            gt_by_image[obj.image].push_back(obj);
            candidate_names.insert(obj.image);
        }

        std::map<std::string, coin_washer::SplitEntry> splits;
        if (!splits_csv.empty()) {
            splits = coin_washer::load_splits_csv(splits_csv);
            for (const auto& [name, entry] : splits) {
                if (split_filter == "all" || entry.split == split_filter) {
                    candidate_names.insert(name);
                }
            }
        }
        if (split_filter != "all" && splits_csv.empty()) {
            throw std::runtime_error("--splits must be provided when --split is not 'all'.");
        }

        std::vector<std::string> image_names;
        std::vector<cv::Mat> images;
        std::vector<std::vector<coin_washer::GroundTruthObject>> gts;
        std::vector<std::string> split_names;
        std::size_t total_gt = 0;

        for (const auto& name : candidate_names) {
            std::string entry_split = "unspecified";
            if (!splits.empty()) {
                const auto it = splits.find(name);
                if (it == splits.end()) {
                    continue;
                }
                entry_split = it->second.split;
                if (split_filter != "all" && entry_split != split_filter) {
                    continue;
                }
            }

            const std::filesystem::path img_path = images_dir / name;
            const cv::Mat img = cv::imread(img_path.string(), cv::IMREAD_COLOR);
            if (img.empty()) {
                throw std::runtime_error("Failed to read image: " + img_path.string());
            }

            const auto& gt = gt_by_image[name];
            total_gt += gt.size();
            image_names.push_back(name);
            images.push_back(img);
            gts.push_back(gt);
            split_names.push_back(entry_split);
        }

        if (image_names.empty()) {
            throw std::runtime_error("No images matched split filter: " + split_filter);
        }

        const std::vector<PerturbationSpec> conditions = {
            {"clean", "Unperturbed held-out image"},
            {"darken_0.6x", "Uniform exposure drop (0.60x intensity)"},
            {"brighten_1.35x", "Over-exposure push (1.35x intensity, clamped at 255)"},
            {"low_contrast_0.5x", "Contrast compression around mid-grey (0.50x + 64)"},
            {"blur_sigma_2.5", "Moderate Gaussian defocus (sigma=2.5 px)"},
            {"blur_sigma_5.0", "Heavy Gaussian defocus (sigma=5.0 px)"},
            {"noise_sigma_15", "Additive zero-mean Gaussian sensor noise (sigma=15 DN)"},
            {"scale_0.65x", "Spatial downsampling (0.65x area interpolation + scaled GT)"},
        };

        std::ostringstream md;
        md << "# Perturbation Stress-Test Benchmark\n\n";
        md << "- **Split:** `" << split_filter << "` (" << image_names.size()
           << " images, " << total_gt << " objects)\n";
        md << "- **IoU Threshold:** " << format_fixed(iou_threshold, 3) << "\n";
        md << "- **RNG Seed:** " << seed << "\n";
        md << "- **Pipeline A:** `" << cfg_a.pipeline_mode << "` (`" << config_a_path.string() << "`)\n";
        md << "- **Pipeline B:** `" << cfg_b.pipeline_mode << "` (`" << config_b_path.string() << "`)\n\n";

        md << "## Side-by-Side Robustness Summary\n\n";
        md << "| Condition | A F1 | A Recall | A Prec | A Class Acc | A ms | B F1 | B Recall | B Prec | B Class Acc | B ms |\n";
        md << "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n";

        std::ostringstream detail;
        detail << "\n## Detailed Counts (GT = " << total_gt << " per condition)\n\n";
        detail << "| Condition | Description | A (TP/FP/FN) | B (TP/FP/FN) | A Class Correct | B Class Correct |\n";
        detail << "|---|---|---|---:|---:|---:|\n";

        for (const auto& cond : conditions) {
            const auto sum_a = run_condition_on_pipeline(
                pipeline_a, cond.name, image_names, images, gts, split_names, iou_threshold, seed);
            const auto sum_b = run_condition_on_pipeline(
                pipeline_b, cond.name, image_names, images, gts, split_names, iou_threshold, seed);

            const int a_correct = sum_a.coin_as_coin + sum_a.washer_as_washer;
            const int b_correct = sum_b.coin_as_coin + sum_b.washer_as_washer;

            md << "| `" << cond.name << "` | "
               << format_fixed(sum_a.f1(), 3) << " | "
               << format_fixed(sum_a.recall(), 3) << " | "
               << format_fixed(sum_a.precision(), 3) << " | "
               << format_fixed(sum_a.classification_accuracy(), 3) << " | "
               << format_fixed(sum_a.mean_runtime_ms(), 1) << " | "
               << format_fixed(sum_b.f1(), 3) << " | "
               << format_fixed(sum_b.recall(), 3) << " | "
               << format_fixed(sum_b.precision(), 3) << " | "
               << format_fixed(sum_b.classification_accuracy(), 3) << " | "
               << format_fixed(sum_b.mean_runtime_ms(), 1) << " |\n";

            detail << "| `" << cond.name << "` | " << cond.description << " | "
                   << sum_a.tp << "/" << sum_a.fp << "/" << sum_a.fn << " | "
                   << sum_b.tp << "/" << sum_b.fp << "/" << sum_b.fn << " | "
                   << a_correct << "/" << sum_a.tp << " | "
                   << b_correct << "/" << sum_b.tp << " |\n";
        }

        md << detail.str();
        const std::string output = md.str();
        std::cout << output;

        if (!report_path.empty()) {
            if (report_path.has_parent_path()) {
                std::filesystem::create_directories(report_path.parent_path());
            }
            std::ofstream ofs(report_path);
            if (!ofs) {
                throw std::runtime_error("Failed to open report path: " + report_path.string());
            }
            ofs << output;
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << '\n';
        return 1;
    }

    return 0;
}
