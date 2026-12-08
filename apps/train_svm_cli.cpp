#include "coin_washer/config.hpp"
#include "coin_washer/evaluation.hpp"
#include "coin_washer/svm_classifier.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <array>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace {

using coin_washer::kObjectFeatureDim;
using coin_washer::ObjectClass;
using coin_washer::SvmClassifier;

struct LabeledSample {
    std::string image;
    std::string scene_id;
    std::array<float, kObjectFeatureDim> features{};
    ObjectClass label = ObjectClass::Unknown;
};

void print_usage(const char* exe_name) {
    std::cout << "Usage: " << exe_name
              << " [--images <dir>] [--annotations <csv>] [--splits <csv>]"
              << " [--split <dev>] [--config <yaml>] [--model-out <yaml>]\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path images_dir = "data/raw";
    std::filesystem::path annotations_csv = "data/ground_truth/annotations.csv";
    std::filesystem::path splits_csv = "data/ground_truth/splits.csv";
    std::string split_name = "dev";
    std::filesystem::path config_path = "configs/contour_svm.yaml";
    std::filesystem::path model_out = "configs/svm_model.yaml";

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
            split_name = argv[++i];
        } else if (arg == "--config" && i + 1 < argc) {
            config_path = argv[++i];
        } else if (arg == "--model-out" && i + 1 < argc) {
            model_out = argv[++i];
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (split_name != "dev") {
        std::cerr << "Error: Refusing to train on split '" << split_name
                  << "'. Only --split dev is permitted to prevent test leakage.\n";
        return 1;
    }

    try {
        const auto cfg = coin_washer::PipelineConfig::load_yaml(config_path);
        const auto annotations = coin_washer::load_annotations_csv(annotations_csv);
        const auto splits = coin_washer::load_splits_csv(splits_csv);

        std::map<std::string, std::vector<coin_washer::GroundTruthObject>> gt_by_image;
        for (const auto& obj : annotations) {
            gt_by_image[obj.image].push_back(obj);
        }

        std::vector<LabeledSample> samples;
        std::set<std::string> scene_ids;

        for (const auto& [img_name, entry] : splits) {
            if (entry.split != split_name) {
                continue;
            }
            scene_ids.insert(entry.scene_id);
            const auto gt_it = gt_by_image.find(img_name);
            if (gt_it == gt_by_image.end()) {
                continue;
            }

            const std::filesystem::path img_path = images_dir / img_name;
            const cv::Mat bgr_full = cv::imread(img_path.string(), cv::IMREAD_COLOR);
            if (bgr_full.empty()) {
                throw std::runtime_error("Failed to read image: " + img_path.string());
            }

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

            cv::Mat blurred;
            cv::GaussianBlur(gray_work, blurred, cv::Size(0, 0), 1.0);
            cv::Mat gx;
            cv::Mat gy;
            cv::Mat grad_mag;
            cv::Sobel(blurred, gx, CV_32F, 1, 0, 3, 1.0 / 8.0);
            cv::Sobel(blurred, gy, CV_32F, 0, 1, 3, 1.0 / 8.0);
            cv::magnitude(gx, gy, grad_mag);

            const float scale_f = static_cast<float>(cfg.resize_scale);
            for (const auto& gt : gt_it->second) {
                if (gt.label != ObjectClass::Coin && gt.label != ObjectClass::Washer) {
                    continue;
                }
                coin_washer::Circle c_work{
                    {gt.circle.center.x * scale_f, gt.circle.center.y * scale_f},
                    gt.circle.radius * scale_f};

                LabeledSample s;
                s.image = img_name;
                s.scene_id = entry.scene_id;
                s.features = coin_washer::extract_object_features(
                    lab_work, gray_work, grad_mag, c_work, cfg);
                s.label = gt.label;
                samples.push_back(s);
            }
        }

        if (samples.empty()) {
            throw std::runtime_error("No training samples found for split '" + split_name + "'.");
        }

        // Leave-One-Scene-Out Cross-Validation across scenes in dev.
        std::cout << "=== Leave-One-Scene-Out CV (" << scene_ids.size()
                  << " scenes, " << samples.size() << " objects) ===\n\n";
        std::cout << std::fixed << std::setprecision(3);

        int loso_cc = 0;
        int loso_cw = 0;
        int loso_wc = 0;
        int loso_ww = 0;

        for (const auto& held_out_scene : scene_ids) {
            std::vector<std::array<float, kObjectFeatureDim>> train_x;
            std::vector<ObjectClass> train_y;
            std::vector<const LabeledSample*> test_items;

            for (const auto& s : samples) {
                if (s.scene_id == held_out_scene) {
                    test_items.push_back(&s);
                } else {
                    train_x.push_back(s.features);
                    train_y.push_back(s.label);
                }
            }

            const SvmClassifier fold_svm = SvmClassifier::train_linear(train_x, train_y, cfg.svm_c);
            int fold_correct = 0;
            for (const auto* item : test_items) {
                const auto [pred, conf] = fold_svm.predict(item->features);
                (void)conf;
                if (pred == item->label) {
                    ++fold_correct;
                }
                if (item->label == ObjectClass::Coin) {
                    if (pred == ObjectClass::Coin) ++loso_cc;
                    else ++loso_cw;
                } else {
                    if (pred == ObjectClass::Washer) ++loso_ww;
                    else ++loso_wc;
                }
            }
            const double fold_acc = test_items.empty()
                ? 0.0
                : static_cast<double>(fold_correct) / static_cast<double>(test_items.size());
            std::cout << "  Fold [" << held_out_scene << "]: " << fold_correct << "/"
                      << test_items.size() << " (acc=" << fold_acc << ")\n";
        }

        const int loso_total = loso_cc + loso_cw + loso_wc + loso_ww;
        const double loso_acc = (loso_total > 0)
            ? static_cast<double>(loso_cc + loso_ww) / static_cast<double>(loso_total)
            : 0.0;

        std::cout << "\nLOSO Aggregate Accuracy: " << (loso_cc + loso_ww) << "/" << loso_total
                  << " (" << loso_acc << ")\n"
                  << "LOSO Confusion Matrix: Coin->Coin=" << loso_cc
                  << ", Coin->Washer=" << loso_cw
                  << ", Washer->Coin=" << loso_wc
                  << ", Washer->Washer=" << loso_ww << "\n";

        // Train final model on all dev scenes.
        std::vector<std::array<float, kObjectFeatureDim>> all_x;
        std::vector<ObjectClass> all_y;
        all_x.reserve(samples.size());
        all_y.reserve(samples.size());
        for (const auto& s : samples) {
            all_x.push_back(s.features);
            all_y.push_back(s.label);
        }

        const SvmClassifier final_svm = SvmClassifier::train_linear(all_x, all_y, cfg.svm_c);
        final_svm.save_yaml(model_out);

        const auto weights = final_svm.linear_weights();
        const auto& names = coin_washer::object_feature_names();
        std::cout << "\nLearned Linear SVM Weights (+ favors Washer, - favors Coin):\n";
        for (int j = 0; j < kObjectFeatureDim; ++j) {
            std::cout << "  " << std::setw(28) << std::left << names[static_cast<std::size_t>(j)]
                      << ": " << std::right << std::setw(8) << weights[static_cast<std::size_t>(j)] << "\n";
        }
        std::cout << "\nSaved final SVM model to " << model_out.string() << "\n";
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
