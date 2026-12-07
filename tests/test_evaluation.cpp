#include "coin_washer/evaluation.hpp"

#include <cmath>
#include <filesystem>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef COIN_WASHER_SOURCE_DIR
#error "COIN_WASHER_SOURCE_DIR must be defined by CMake."
#endif

namespace {

using coin_washer::Circle;
using coin_washer::Detection;
using coin_washer::GroundTruthObject;
using coin_washer::ImageEvalResult;
using coin_washer::ObjectClass;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error("Test failed: " + message);
    }
}

bool approx_equal(double a, double b, double eps = 1e-6) {
    return std::abs(a - b) <= eps;
}

void test_splits_manifest_no_leakage() {
    const std::filesystem::path splits_path =
        std::filesystem::path(COIN_WASHER_SOURCE_DIR) / "data" / "ground_truth" / "splits.csv";
    const auto splits = coin_washer::load_splits_csv(splits_path);
    require(splits.size() == 13, "splits.csv should contain all 13 images");

    int dev_count = 0;
    int test_count = 0;
    std::set<std::string> dev_scenes;
    std::set<std::string> test_scenes;

    for (const auto& [img, entry] : splits) {
        (void)img;
        if (entry.split == "dev") {
            ++dev_count;
            dev_scenes.insert(entry.scene_id);
        } else if (entry.split == "test") {
            ++test_count;
            test_scenes.insert(entry.scene_id);
        } else {
            require(false, "Unexpected split name: " + entry.split);
        }
    }

    require(dev_count == 8, "dev split should have 8 images");
    require(test_count == 5, "test split should have 5 images");

    for (const auto& scene : dev_scenes) {
        require(test_scenes.find(scene) == test_scenes.end(),
                "Scene leakage between dev and test: " + scene);
    }
}

void test_annotations_csv_round_trip() {
    const std::filesystem::path temp_csv =
        std::filesystem::temp_directory_path() / "coin_washer_test_annotations.csv";

    const std::vector<GroundTruthObject> original = {
        {"Washers_1.jpg", ObjectClass::Washer, Circle{{300.25f, 410.50f}, 85.75f}},
        {"Coins_1.jpg", ObjectClass::Coin, Circle{{1024.50f, 812.00f}, 188.00f}},
    };

    coin_washer::save_annotations_csv(temp_csv, original);
    const auto loaded = coin_washer::load_annotations_csv(temp_csv);
    std::filesystem::remove(temp_csv);

    require(loaded.size() == 2, "Loaded annotation count mismatch");
    require(loaded[0].image == "Coins_1.jpg", "Saved CSV should be sorted by image name");
    require(loaded[0].label == ObjectClass::Coin, "First item class mismatch");
    require(approx_equal(loaded[0].circle.center.x, 1024.50, 1e-2), "cx mismatch");
    require(approx_equal(loaded[0].circle.center.y, 812.00, 1e-2), "cy mismatch");
    require(approx_equal(loaded[0].circle.radius, 188.00, 1e-2), "radius mismatch");
    require(loaded[1].image == "Washers_1.jpg", "Second item image mismatch");
    require(loaded[1].label == ObjectClass::Washer, "Second item class mismatch");
}

void test_evaluate_image_matching_and_confusion() {
    const std::vector<GroundTruthObject> gt = {
        {"img.jpg", ObjectClass::Coin, Circle{{100.0f, 100.0f}, 50.0f}},
        {"img.jpg", ObjectClass::Washer, Circle{{300.0f, 100.0f}, 40.0f}},
    };

    // Case 1: exact match
    const std::vector<Detection> exact_preds = {
        {Circle{{100.0f, 100.0f}, 50.0f}, ObjectClass::Coin, 1.0f},
        {Circle{{300.0f, 100.0f}, 40.0f}, ObjectClass::Washer, 1.0f},
    };
    const auto exact = coin_washer::evaluate_image("img.jpg", gt, exact_preds, 0.5, 10.0, "dev");
    require(exact.tp == 2 && exact.fp == 0 && exact.fn == 0, "Exact match counts failed");
    require(approx_equal(exact.precision(), 1.0), "Exact precision should be 1.0");
    require(approx_equal(exact.recall(), 1.0), "Exact recall should be 1.0");
    require(approx_equal(exact.f1(), 1.0), "Exact f1 should be 1.0");
    require(approx_equal(exact.mean_iou(), 1.0), "Exact mean_iou should be 1.0");
    require(approx_equal(exact.classification_accuracy(), 1.0), "Exact class acc should be 1.0");

    // Case 2: duplicate prediction on single GT object -> strictly 1 TP, 1 FP
    const std::vector<GroundTruthObject> single_gt = {
        {"img.jpg", ObjectClass::Coin, Circle{{100.0f, 100.0f}, 50.0f}},
    };
    const std::vector<Detection> dup_preds = {
        {Circle{{100.0f, 100.0f}, 50.0f}, ObjectClass::Coin, 1.0f},
        {Circle{{101.0f, 100.0f}, 49.0f}, ObjectClass::Coin, 0.9f},
    };
    const auto dup = coin_washer::evaluate_image("img.jpg", single_gt, dup_preds, 0.5, 5.0);
    require(dup.tp == 1 && dup.fp == 1 && dup.fn == 0, "Duplicate prediction must count as 1 TP + 1 FP");

    // Case 3: mixed FP, FN, and misclassifications (Coin->Washer, Washer->Unknown)
    const std::vector<GroundTruthObject> gt3 = {
        {"img.jpg", ObjectClass::Coin, Circle{{100.0f, 100.0f}, 50.0f}},
        {"img.jpg", ObjectClass::Washer, Circle{{300.0f, 100.0f}, 40.0f}},
        {"img.jpg", ObjectClass::Coin, Circle{{500.0f, 100.0f}, 45.0f}},
    };
    const std::vector<Detection> preds3 = {
        {Circle{{100.0f, 100.0f}, 50.0f}, ObjectClass::Washer, 0.8f},
        {Circle{{300.0f, 100.0f}, 40.0f}, ObjectClass::Unknown, 0.5f},
        {Circle{{800.0f, 800.0f}, 30.0f}, ObjectClass::Coin, 0.7f},
    };
    const auto mix = coin_washer::evaluate_image("img.jpg", gt3, preds3, 0.5, 12.0);
    require(mix.tp == 2 && mix.fp == 1 && mix.fn == 1, "Mixed TP/FP/FN failed");
    require(mix.coin_as_washer == 1 && mix.washer_as_unknown == 1, "Confusion matrix counts failed");
    require(approx_equal(mix.classification_accuracy(), 0.0), "Class accuracy should be 0.0");

    // Case 4: below IoU threshold -> 0 TP, 1 FP, 1 FN
    const std::vector<Detection> low_iou_preds = {
        {Circle{{180.0f, 100.0f}, 50.0f}, ObjectClass::Coin, 1.0f},
    };
    const auto low = coin_washer::evaluate_image("img.jpg", single_gt, low_iou_preds, 0.5, 1.0);
    require(low.tp == 0 && low.fp == 1 && low.fn == 1, "Low IoU should produce 0 TP, 1 FP, 1 FN");
}

void test_aggregate_eval() {
    ImageEvalResult a;
    a.image = "a.jpg";
    a.gt_count = 4;
    a.pred_count = 4;
    a.tp = 3;
    a.fp = 1;
    a.fn = 1;
    a.coin_as_coin = 2;
    a.washer_as_washer = 1;
    a.runtime_ms = 20.0;

    ImageEvalResult b;
    b.image = "b.jpg";
    b.gt_count = 2;
    b.pred_count = 3;
    b.tp = 2;
    b.fp = 1;
    b.fn = 0;
    b.coin_as_coin = 1;
    b.washer_as_coin = 1;
    b.runtime_ms = 40.0;

    const auto agg = coin_washer::aggregate_eval({a, b});
    require(agg.num_images == 2, "num_images mismatch");
    require(agg.tp == 5 && agg.fp == 2 && agg.fn == 1, "Aggregated TP/FP/FN mismatch");
    require(approx_equal(agg.precision(), 5.0 / 7.0), "Aggregated precision mismatch");
    require(approx_equal(agg.recall(), 5.0 / 6.0), "Aggregated recall mismatch");
    require(approx_equal(agg.classification_accuracy(), 4.0 / 5.0), "Aggregated class acc mismatch");
    require(approx_equal(agg.mean_runtime_ms(), 30.0), "Aggregated mean runtime mismatch");
}

}  // namespace

int main() {
    try {
        test_splits_manifest_no_leakage();
        test_annotations_csv_round_trip();
        test_evaluate_image_matching_and_confusion();
        test_aggregate_eval();
        std::cout << "All evaluation tests passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
