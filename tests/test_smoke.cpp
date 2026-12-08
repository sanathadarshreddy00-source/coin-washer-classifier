#include "coin_washer/config.hpp"
#include "coin_washer/metrics.hpp"
#include "coin_washer/pipeline.hpp"

#include <opencv2/imgcodecs.hpp>

#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

#ifndef COIN_WASHER_SOURCE_DIR
#error "COIN_WASHER_SOURCE_DIR must be defined by CMake."
#endif

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error("Test failed: " + message);
    }
}

bool approx_equal(double a, double b, double eps = 1e-6) {
    return std::abs(a - b) <= eps;
}

void test_sample_image_load() {
    const std::filesystem::path sample =
        std::filesystem::path(COIN_WASHER_SOURCE_DIR) / "data" / "samples" / "Coins_3.jpg";
    const cv::Mat img = cv::imread(sample.string(), cv::IMREAD_COLOR);
    require(!img.empty(), "Sample image Coins_3.jpg should load");
    // Raw JPEG is 4080x3060 with EXIF orientation; cv::imread applies EXIF rotation -> 3060x4080.
    require(img.cols == 3060 && img.rows == 4080, "Coins_3.jpg dimensions should be 3060x4080");
}

void test_config_yaml_round_trip() {
    const std::filesystem::path default_cfg =
        std::filesystem::path(COIN_WASHER_SOURCE_DIR) / "configs" / "default.yaml";
    const auto cfg = coin_washer::PipelineConfig::load_yaml(default_cfg);
    require(approx_equal(cfg.resize_scale, 0.5), "default resize_scale should be 0.5");
    require(approx_equal(cfg.clahe_clip_limit, 2.0), "default clahe_clip_limit should be 2.0");
    require(cfg.clahe_tile_grid_size == 8, "default clahe_tile_grid_size should be 8");

    const std::filesystem::path temp_cfg =
        std::filesystem::temp_directory_path() / "coin_washer_test_config.yaml";
    coin_washer::PipelineConfig custom;
    custom.resize_scale = 0.25;
    custom.clahe_clip_limit = 3.5;
    custom.clahe_tile_grid_size = 12;
    custom.save_yaml(temp_cfg);
    const auto reloaded = coin_washer::PipelineConfig::load_yaml(temp_cfg);
    std::filesystem::remove(temp_cfg);

    require(approx_equal(reloaded.resize_scale, 0.25), "round-trip resize_scale mismatch");
    require(approx_equal(reloaded.clahe_clip_limit, 3.5), "round-trip clahe_clip_limit mismatch");
    require(reloaded.clahe_tile_grid_size == 12, "round-trip clahe_tile_grid_size mismatch");
}

void test_circle_iou() {
    using coin_washer::Circle;
    using coin_washer::circle_iou;

    const Circle a{{100.0f, 100.0f}, 20.0f};
    const Circle b{{100.0f, 100.0f}, 20.0f};
    require(approx_equal(circle_iou(a, b), 1.0), "Identical circles must have IoU 1.0");

    const Circle far{{200.0f, 100.0f}, 20.0f};
    require(approx_equal(circle_iou(a, far), 0.0), "Disjoint circles must have IoU 0.0");

    const Circle inner{{100.0f, 100.0f}, 10.0f};
    require(approx_equal(circle_iou(a, inner), 0.25), "Concentric half-radius circle must have IoU 0.25");

    const Circle partial{{115.0f, 100.0f}, 20.0f};
    const double iou_ab = circle_iou(a, partial);
    const double iou_ba = circle_iou(partial, a);
    require(approx_equal(iou_ab, iou_ba), "Partial circle IoU must be symmetric");
    require(iou_ab > 0.0 && iou_ab < 1.0, "Partial circle IoU must lie in (0, 1)");

    const Circle zero{{100.0f, 100.0f}, 0.0f};
    require(approx_equal(circle_iou(a, zero), 0.0), "Zero-radius circle must have IoU 0.0");
}

void test_pipeline_skeleton() {
    const coin_washer::CoinWasherPipeline pipeline;
    bool threw = false;
    try {
        (void)pipeline.run(cv::Mat{});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "Empty input image must throw std::invalid_argument");

    const std::filesystem::path sample =
        std::filesystem::path(COIN_WASHER_SOURCE_DIR) / "data" / "samples" / "Coins_3.jpg";
    const cv::Mat img = cv::imread(sample.string(), cv::IMREAD_COLOR);
    const auto result = pipeline.run(img);
    require(result.runtime_ms >= 0.0, "Pipeline runtime_ms must be non-negative");
}

}  // namespace

int main() {
    try {
        test_sample_image_load();
        test_config_yaml_round_trip();
        test_circle_iou();
        test_pipeline_skeleton();
        std::cout << "All smoke tests passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
