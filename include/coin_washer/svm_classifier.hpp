#pragma once

#include "coin_washer/config.hpp"
#include "coin_washer/types.hpp"

#include <opencv2/core/mat.hpp>
#include <opencv2/ml.hpp>

#include <array>
#include <filesystem>
#include <utility>
#include <vector>

namespace coin_washer {

/// Number of rotation- and scale-invariant features used by Pipeline 2 (excluding object radius).
inline constexpr int kObjectFeatureDim = 9;

/// Human-readable names corresponding to the 9 indices of extract_object_features.
const std::array<const char*, kObjectFeatureDim>& object_feature_names();

/// Extracts 9 scale- and rotation-invariant features for an object circle in working resolution.
std::array<float, kObjectFeatureDim> extract_object_features(const cv::Mat& lab_work,
                                                             const cv::Mat& gray_work,
                                                             const cv::Mat& grad_mag,
                                                             const Circle& circle,
                                                             const PipelineConfig& cfg);

/// Standardized linear SVM classifier distinguishing coins from washers.
class SvmClassifier {
public:
    /// Trains a standardized linear SVM strictly from the provided features and labels (Coin / Washer).
    static SvmClassifier train_linear(
        const std::vector<std::array<float, kObjectFeatureDim>>& features,
        const std::vector<ObjectClass>& labels,
        double c_reg = 1.0);

    /// Predicts (ObjectClass, confidence in [0.5, 1.0]) for a single 9-D feature vector.
    std::pair<ObjectClass, float> predict(const std::array<float, kObjectFeatureDim>& features) const;

    /// Returns the learned linear primal weights w (in standardized feature space).
    std::array<float, kObjectFeatureDim> linear_weights() const;

    /// Serializes feature standardization parameters and SVM model to OpenCV YAML.
    void save_yaml(const std::filesystem::path& path) const;

    /// Loads standardization parameters and SVM model from OpenCV YAML.
    static SvmClassifier load_yaml(const std::filesystem::path& path);

private:
    cv::Mat mean_;
    cv::Mat inv_std_;
    cv::Ptr<cv::ml::SVM> svm_;
};

}  // namespace coin_washer
