#include "coin_washer/config.hpp"
#include "coin_washer/detector.hpp"
#include "coin_washer/metrics.hpp"
#include "coin_washer/svm_classifier.hpp"

#include <opencv2/imgproc.hpp>

#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using coin_washer::Circle;
using coin_washer::ObjectClass;
using coin_washer::PipelineConfig;
using coin_washer::SvmClassifier;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error("Test failed: " + message);
    }
}

cv::Mat compute_grad_mag(const cv::Mat& gray) {
    cv::Mat blurred;
    cv::GaussianBlur(gray, blurred, cv::Size(0, 0), 1.0);
    cv::Mat gx;
    cv::Mat gy;
    cv::Mat mag;
    cv::Sobel(blurred, gx, CV_32F, 1, 0, 3, 1.0 / 8.0);
    cv::Sobel(blurred, gy, CV_32F, 0, 1, 3, 1.0 / 8.0);
    cv::magnitude(gx, gy, mag);
    return mag;
}

cv::Mat build_synthetic_scene(std::vector<Circle>& gt_circles) {
    // 1000x1000 uniform matte gray tabletop (175,175,175).
    cv::Mat bgr(1000, 1000, CV_8UC3, cv::Scalar(175, 175, 175));
    gt_circles.clear();

    // 1. Dark washer at (260, 260), R=65, r_hole=25
    cv::circle(bgr, cv::Point(260, 260), 65, cv::Scalar(50, 50, 50), cv::FILLED, cv::LINE_AA);
    cv::circle(bgr, cv::Point(260, 260), 25, cv::Scalar(175, 175, 175), cv::FILLED, cv::LINE_AA);
    gt_circles.push_back(Circle{{260.0f, 260.0f}, 65.0f});

    // 2. Low-contrast silver washer at (720, 260), R=75, r_hole=26, with a 15-deg specular rim break
    cv::circle(bgr, cv::Point(720, 260), 75, cv::Scalar(218, 218, 218), cv::FILLED, cv::LINE_AA);
    cv::ellipse(bgr, cv::Point(720, 260), cv::Size(75, 75), 0.0, 20.0, 35.0,
                cv::Scalar(175, 175, 175), 4, cv::LINE_AA);
    cv::circle(bgr, cv::Point(720, 260), 26, cv::Scalar(175, 175, 175), cv::FILLED, cv::LINE_AA);
    cv::circle(bgr, cv::Point(720, 260), 26, cv::Scalar(100, 100, 100), 2, cv::LINE_AA);
    gt_circles.push_back(Circle{{720.0f, 260.0f}, 75.0f});

    // 3. Copper coin at (260, 720), R=85, with embossed inner lines
    cv::circle(bgr, cv::Point(260, 720), 85, cv::Scalar(65, 105, 185), cv::FILLED, cv::LINE_AA);
    for (int r = 18; r <= 60; r += 14) {
        cv::circle(bgr, cv::Point(260, 720), r, cv::Scalar(85, 130, 215), 2, cv::LINE_AA);
    }
    gt_circles.push_back(Circle{{260.0f, 720.0f}, 85.0f});

    // 4. Bimetallic 2-Euro-like coin at (720, 720), R=95, inner gold disc r=64
    cv::circle(bgr, cv::Point(720, 720), 95, cv::Scalar(215, 215, 215), cv::FILLED, cv::LINE_AA);
    cv::circle(bgr, cv::Point(720, 720), 64, cv::Scalar(70, 165, 205), cv::FILLED, cv::LINE_AA);
    gt_circles.push_back(Circle{{720.0f, 720.0f}, 95.0f});

    return bgr;
}

void test_contour_detector_synthetic() {
    std::vector<Circle> gt;
    const cv::Mat bgr = build_synthetic_scene(gt);
    cv::Mat lab;
    cv::Mat gray;
    cv::cvtColor(bgr, lab, cv::COLOR_BGR2Lab);
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);

    PipelineConfig cfg;
    cfg.pipeline_mode = "contour_svm";
    const auto preds = coin_washer::detect_outer_circles_contour(lab, gray, cfg);

    require(preds.size() == gt.size(),
            "Synthetic contour detector should find 4/4 objects and 0 FPs, found " +
            std::to_string(preds.size()));

    for (const auto& g : gt) {
        double best_iou = 0.0;
        for (const auto& p : preds) {
            best_iou = std::max(best_iou, coin_washer::circle_iou(g, p));
        }
        require(best_iou > 0.85,
                "Expected IoU > 0.85 on synthetic contour detection, got " + std::to_string(best_iou));
    }
}

void test_feature_extraction_and_svm_round_trip() {
    std::vector<Circle> gt;
    const cv::Mat bgr = build_synthetic_scene(gt);
    cv::Mat lab;
    cv::Mat gray;
    cv::cvtColor(bgr, lab, cv::COLOR_BGR2Lab);
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    const cv::Mat grad_mag = compute_grad_mag(gray);

    PipelineConfig cfg;
    cfg.pipeline_mode = "contour_svm";

    std::vector<std::array<float, coin_washer::kObjectFeatureDim>> feats;
    std::vector<ObjectClass> labels = {
        ObjectClass::Washer,
        ObjectClass::Washer,
        ObjectClass::Coin,
        ObjectClass::Coin,
    };

    for (const auto& c : gt) {
        const auto f = coin_washer::extract_object_features(lab, gray, grad_mag, c, cfg);
        for (float v : f) {
            require(std::isfinite(v), "Extracted feature must be finite");
        }
        feats.push_back(f);
    }

    // Washers match background chroma in center (low feat[0]) and have strong coherent hole edges (feat[7]).
    require(feats[0][0] < feats[2][0] && feats[0][0] < feats[3][0],
            "Washer center should match background chroma better than coins");
    require(feats[0][7] > 0.70f && feats[1][7] > 0.70f,
            "Washers should exhibit high radial hole edge coherence");

    // Duplicate synthetic samples slightly so SVM has comfortable margin in test.
    std::vector<std::array<float, coin_washer::kObjectFeatureDim>> train_x = feats;
    std::vector<ObjectClass> train_y = labels;
    for (int copy = 0; copy < 3; ++copy) {
        for (std::size_t i = 0; i < feats.size(); ++i) {
            auto perturbed = feats[i];
            perturbed[0] += 0.1f * static_cast<float>(copy + 1);
            train_x.push_back(perturbed);
            train_y.push_back(labels[i]);
        }
    }

    const SvmClassifier clf = SvmClassifier::train_linear(train_x, train_y, 1.0);
    const std::filesystem::path tmp_yaml =
        std::filesystem::temp_directory_path() / "coin_washer_test_svm.yaml";
    clf.save_yaml(tmp_yaml);
    const SvmClassifier loaded = SvmClassifier::load_yaml(tmp_yaml);
    std::filesystem::remove(tmp_yaml);

    for (std::size_t i = 0; i < feats.size(); ++i) {
        const auto p1 = clf.predict(feats[i]);
        const auto p2 = loaded.predict(feats[i]);
        require(p1.first == labels[i], "SVM prediction mismatch on synthetic scene");
        require(p1.first == p2.first, "Loaded SVM class mismatch");
        require(std::abs(p1.second - p2.second) < 1e-5f, "Loaded SVM confidence mismatch");
    }
}

}  // namespace

int main() {
    try {
        test_contour_detector_synthetic();
        test_feature_extraction_and_svm_round_trip();
        std::cout << "All contour_svm tests passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
