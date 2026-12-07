#include "coin_washer/config.hpp"
#include "coin_washer/pipeline.hpp"
#include "coin_washer/visualization.hpp"

#include <opencv2/imgcodecs.hpp>

#include <exception>
#include <filesystem>
#include <iostream>
#include <string>

namespace {

void print_usage(const char* exe_name) {
    std::cout << "Usage: " << exe_name << " --input <image_path> [--config <yaml_path>] [--output <image_path>]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path input_path;
    std::filesystem::path config_path;
    std::filesystem::path output_path;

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
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
