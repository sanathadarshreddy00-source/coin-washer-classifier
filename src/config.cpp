#include "coin_washer/config.hpp"

#include <opencv2/core/persistence.hpp>

#include <stdexcept>
#include <string>

namespace coin_washer {
namespace {

void validate_config(const PipelineConfig& cfg) {
    if (cfg.resize_scale <= 0.0) {
        throw std::runtime_error("Invalid config: resize_scale must be > 0.");
    }
    if (cfg.clahe_clip_limit <= 0.0) {
        throw std::runtime_error("Invalid config: clahe_clip_limit must be > 0.");
    }
    if (cfg.clahe_tile_grid_size < 1) {
        throw std::runtime_error("Invalid config: clahe_tile_grid_size must be >= 1.");
    }
}

}  // namespace

PipelineConfig PipelineConfig::load_yaml(const std::filesystem::path& path) {
    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("Config file does not exist: " + path.string());
    }

    cv::FileStorage fs(path.string(), cv::FileStorage::READ);
    if (!fs.isOpened()) {
        throw std::runtime_error("Failed to open YAML config file: " + path.string());
    }

    PipelineConfig cfg;
    if (!fs["resize_scale"].empty()) {
        fs["resize_scale"] >> cfg.resize_scale;
    }
    if (!fs["clahe_clip_limit"].empty()) {
        fs["clahe_clip_limit"] >> cfg.clahe_clip_limit;
    }
    if (!fs["clahe_tile_grid_size"].empty()) {
        fs["clahe_tile_grid_size"] >> cfg.clahe_tile_grid_size;
    }

    validate_config(cfg);
    return cfg;
}

void PipelineConfig::save_yaml(const std::filesystem::path& path) const {
    validate_config(*this);

    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }

    cv::FileStorage fs(path.string(), cv::FileStorage::WRITE);
    if (!fs.isOpened()) {
        throw std::runtime_error("Failed to open YAML config file for writing: " + path.string());
    }

    fs << "resize_scale" << resize_scale;
    fs << "clahe_clip_limit" << clahe_clip_limit;
    fs << "clahe_tile_grid_size" << clahe_tile_grid_size;
}

}  // namespace coin_washer
