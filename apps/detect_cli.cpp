#include "coin_washer/config.hpp"
#include "coin_washer/detector.hpp"
#include "coin_washer/pipeline.hpp"
#include "coin_washer/visualization.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

void print_usage(const char* exe_name) {
    std::cout << "Usage: " << exe_name
              << " --input <image_path> [--config <yaml_path>] [--output <image_path>] [--debug-dir <dir>]\n";
}

void write_detector_debug(const cv::Mat& bgr_full,
                          const coin_washer::PipelineConfig& cfg,
                          const std::filesystem::path& debug_dir) {
    cv::Mat bgr_work;
    if (cfg.resize_scale != 1.0) {
        const int interp = (cfg.resize_scale < 1.0) ? cv::INTER_AREA : cv::INTER_LINEAR;
        cv::resize(bgr_full, bgr_work, cv::Size(), cfg.resize_scale, cfg.resize_scale, interp);
    } else {
        bgr_work = bgr_full;
    }

    cv::Mat lab_work;
    cv::Mat gray_work;
    cv::cvtColor(bgr_work, lab_work, cv::COLOR_BGR2Lab);
    cv::cvtColor(bgr_work, gray_work, cv::COLOR_BGR2GRAY);

    coin_washer::DetectorDebug dbg;
    const auto kept = (cfg.pipeline_mode == "contour_svm")
        ? coin_washer::detect_outer_circles_contour(lab_work, gray_work, cfg, &dbg)
        : coin_washer::detect_outer_circles(lab_work, gray_work, cfg, &dbg);

    std::filesystem::create_directories(debug_dir);
    if (!dbg.fg_mask.empty()) {
        cv::imwrite((debug_dir / "fg_mask.png").string(), dbg.fg_mask);
    }

    cv::Mat vis = bgr_work.clone();
    std::cout << "Debug: contours=" << dbg.num_contours
              << ", proposals=" << dbg.proposals.size()
              << ", kept=" << kept.size() << "\n";
    std::cout << std::fixed << std::setprecision(2);
    for (std::size_t i = 0; i < dbg.proposals.size(); ++i) {
        const auto& p = dbg.proposals[i];
        const cv::Point pc(static_cast<int>(std::lround(p.proposal.center.x)),
                           static_cast<int>(std::lround(p.proposal.center.y)));
        const int pr = std::max(1, static_cast<int>(std::lround(p.proposal.radius)));
        cv::circle(vis, pc, pr, cv::Scalar(255, 255, 0), 1, cv::LINE_AA);

        if (p.fitted.radius > 0.0f) {
            const cv::Point fc(static_cast<int>(std::lround(p.fitted.center.x)),
                               static_cast<int>(std::lround(p.fitted.center.y)));
            const int fr = std::max(1, static_cast<int>(std::lround(p.fitted.radius)));
            const cv::Scalar col = (p.status == "kept")
                ? cv::Scalar(0, 220, 0)
                : cv::Scalar(0, 0, 255);
            cv::circle(vis, fc, fr, col, 2, cv::LINE_AA);
            cv::putText(vis, std::to_string(i), fc, cv::FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv::LINE_AA);
        } else {
            cv::putText(vis, std::to_string(i), pc, cv::FONT_HERSHEY_SIMPLEX, 0.5,
                        cv::Scalar(255, 255, 0), 1, cv::LINE_AA);
        }

        std::cout << "  [" << i << "] prop=(" << p.proposal.center.x << "," << p.proposal.center.y
                  << ",r=" << p.proposal.radius << ") fit=(" << p.fitted.center.x << ","
                  << p.fitted.center.y << ",r=" << p.fitted.radius << ") rim=" << p.rim_points
                  << " inl=" << p.inliers << " (" << p.inlier_ratio << ") fg=" << p.body_fg_fraction
                  << " oct=" << p.covered_octants << " status=" << p.status << "\n";
    }
    cv::imwrite((debug_dir / "proposals.png").string(), vis);
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path input_path;
    std::filesystem::path config_path;
    std::filesystem::path output_path;
    std::filesystem::path debug_dir;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--input" && i + 1 < argc) {
            input_path = argv[++i];
        } else if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            output_path = argv[++i];
        } else if (arg == "--debug-dir" && i + 1 < argc) {
            debug_dir = argv[++i];
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (input_path.empty()) {
        std::cerr << "Error: --input is required.\n";
        print_usage(argv[0]);
        return 1;
    }

    try {
        const coin_washer::PipelineConfig cfg = config_path.empty()
            ? coin_washer::PipelineConfig{}
            : coin_washer::PipelineConfig::load_yaml(config_path);

        const cv::Mat image = cv::imread(input_path.string(), cv::IMREAD_COLOR);
        if (image.empty()) {
            std::cerr << "Error: Failed to read image: " << input_path << "\n";
            return 1;
        }

        const coin_washer::CoinWasherPipeline pipeline(cfg);
        const coin_washer::PipelineResult result = pipeline.run(image);

        int coins = 0;
        int washers = 0;
        int unknown = 0;
        for (const auto& det : result.detections) {
            if (det.label == coin_washer::ObjectClass::Coin) {
                ++coins;
            } else if (det.label == coin_washer::ObjectClass::Washer) {
                ++washers;
            } else {
                ++unknown;
            }
        }

        std::cout << "Image: " << input_path.string() << " (" << image.cols << "x" << image.rows << ")\n"
                  << "Detections: Coins=" << coins << ", Washers=" << washers
                  << ", Unknown=" << unknown << "\n"
                  << "Runtime: " << result.runtime_ms << " ms\n";

        if (!output_path.empty()) {
            if (output_path.has_parent_path()) {
                std::filesystem::create_directories(output_path.parent_path());
            }
            const cv::Mat vis = coin_washer::draw_detections(image, result);
            if (!cv::imwrite(output_path.string(), vis)) {
                std::cerr << "Error: Failed to write output image: " << output_path << "\n";
                return 1;
            }
        }

        if (!debug_dir.empty()) {
            write_detector_debug(image, cfg, debug_dir);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
