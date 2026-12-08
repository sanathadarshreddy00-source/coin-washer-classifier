#include "coin_washer/svm_classifier.hpp"

#include "coin_washer/features.hpp"

#include <opencv2/core/persistence.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace coin_washer {
namespace {

constexpr double kPi = 3.14159265358979323846;

double median_of(std::vector<uchar>& vals) {
    if (vals.empty()) {
        return 0.0;
    }
    const std::size_t mid = vals.size() / 2;
    std::nth_element(vals.begin(), vals.begin() + static_cast<std::ptrdiff_t>(mid), vals.end());
    return static_cast<double>(vals[mid]);
}

float bilinear_sample(const cv::Mat& img, float x, float y) {
    if (x < 0.0f || y < 0.0f || x > static_cast<float>(img.cols - 1) ||
        y > static_cast<float>(img.rows - 1)) {
        return 0.0f;
    }
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const int x1 = std::min(x0 + 1, img.cols - 1);
    const int y1 = std::min(y0 + 1, img.rows - 1);
    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);

    const float v00 = img.at<float>(y0, x0);
    const float v10 = img.at<float>(y0, x1);
    const float v01 = img.at<float>(y1, x0);
    const float v11 = img.at<float>(y1, x1);

    const float v0 = v00 + fx * (v10 - v00);
    const float v1 = v01 + fx * (v11 - v01);
    return v0 + fy * (v1 - v0);
}

}  // namespace

const std::array<const char*, kObjectFeatureDim>& object_feature_names() {
    static const std::array<const char*, kObjectFeatureDim> kNames = {
        "center_bg_chroma_diff",
        "center_bg_l_diff",
        "center_ring_l_contrast",
        "center_ring_chroma_contrast",
        "ring_bg_chroma_diff",
        "center_mean_grad",
        "radial_edge_peak_strength",
        "radial_edge_coherence",
        "fft_high_low_ratio",
    };
    return kNames;
}

std::array<float, kObjectFeatureDim> extract_object_features(const cv::Mat& lab_work,
                                                             const cv::Mat& gray_work,
                                                             const cv::Mat& grad_mag,
                                                             const Circle& circle,
                                                             const PipelineConfig& cfg) {
    if (lab_work.empty() || lab_work.type() != CV_8UC3) {
        throw std::invalid_argument("extract_object_features expects a non-empty CV_8UC3 Lab image.");
    }
    if (gray_work.empty() || gray_work.type() != CV_8UC1 || gray_work.size() != lab_work.size()) {
        throw std::invalid_argument("extract_object_features expects a matching CV_8UC1 grayscale image.");
    }
    if (grad_mag.empty() || grad_mag.type() != CV_32FC1 || grad_mag.size() != lab_work.size()) {
        throw std::invalid_argument("extract_object_features expects a matching CV_32FC1 grad_mag map.");
    }

    std::array<float, kObjectFeatureDim> feat{};
    const double R = static_cast<double>(circle.radius);
    if (R < 4.0) {
        return feat;
    }

    const int pad_r = static_cast<int>(std::ceil(1.45 * R)) + 2;
    const int x0 = std::max(0, static_cast<int>(std::floor(circle.center.x)) - pad_r);
    const int y0 = std::max(0, static_cast<int>(std::floor(circle.center.y)) - pad_r);
    const int x1 = std::min(lab_work.cols, static_cast<int>(std::ceil(circle.center.x)) + pad_r + 1);
    const int y1 = std::min(lab_work.rows, static_cast<int>(std::ceil(circle.center.y)) + pad_r + 1);
    if (x1 <= x0 || y1 <= y0) {
        return feat;
    }

    const cv::Rect roi_rect(x0, y0, x1 - x0, y1 - y0);
    const cv::Mat lab_roi = lab_work(roi_rect);
    const cv::Mat gray_roi = gray_work(roi_rect);
    const cv::Mat grad_roi = grad_mag(roi_rect);
    const double local_cx = static_cast<double>(circle.center.x) - static_cast<double>(x0);
    const double local_cy = static_cast<double>(circle.center.y) - static_cast<double>(y0);

    const double center_r_sq = std::pow(0.25 * R, 2);
    const double center_grad_r_sq = std::pow(0.22 * R, 2);
    const double ring_in_sq = std::pow(0.55 * R, 2);
    const double ring_out_sq = std::pow(0.85 * R, 2);
    const double bg_in_sq = std::pow(1.15 * R, 2);
    const double bg_out_sq = std::pow(1.45 * R, 2);

    std::vector<uchar> c_l, c_a, c_b;
    std::vector<uchar> r_l, r_a, r_b;
    std::vector<uchar> b_l, b_a, b_b;
    double c_grad_sum = 0.0;
    int c_grad_count = 0;

    for (int y = 0; y < lab_roi.rows; ++y) {
        const double dy = static_cast<double>(y) - local_cy;
        const cv::Vec3b* lab_row = lab_roi.ptr<cv::Vec3b>(y);
        const float* gm_row = grad_roi.ptr<float>(y);
        for (int x = 0; x < lab_roi.cols; ++x) {
            const double dx = static_cast<double>(x) - local_cx;
            const double d2 = dx * dx + dy * dy;
            if (d2 <= center_r_sq) {
                c_l.push_back(lab_row[x][0]);
                c_a.push_back(lab_row[x][1]);
                c_b.push_back(lab_row[x][2]);
            }
            if (d2 <= center_grad_r_sq) {
                c_grad_sum += static_cast<double>(gm_row[x]);
                ++c_grad_count;
            }
            if (d2 >= ring_in_sq && d2 <= ring_out_sq) {
                r_l.push_back(lab_row[x][0]);
                r_a.push_back(lab_row[x][1]);
                r_b.push_back(lab_row[x][2]);
            } else if (d2 >= bg_in_sq && d2 <= bg_out_sq) {
                b_l.push_back(lab_row[x][0]);
                b_a.push_back(lab_row[x][1]);
                b_b.push_back(lab_row[x][2]);
            }
        }
    }

    const double l_c = median_of(c_l);
    const double a_c = median_of(c_a);
    const double b_c = median_of(c_b);
    const double l_r = median_of(r_l);
    const double a_r = median_of(r_a);
    const double b_r = median_of(r_b);
    const double l_bg = b_l.empty() ? l_r : median_of(b_l);
    const double a_bg = b_a.empty() ? a_r : median_of(b_a);
    const double b_bg = b_b.empty() ? b_r : median_of(b_b);

    feat[0] = static_cast<float>(std::hypot(a_c - a_bg, b_c - b_bg));
    feat[1] = static_cast<float>((l_bg - l_c) / 100.0);
    feat[2] = static_cast<float>(std::abs(l_r - l_c) / 100.0);
    feat[3] = static_cast<float>(std::hypot(a_r - a_c, b_r - b_c));
    feat[4] = static_cast<float>(std::hypot(a_r - a_bg, b_r - b_bg));
    feat[5] = (c_grad_count > 0)
        ? static_cast<float>(c_grad_sum / static_cast<double>(c_grad_count))
        : 0.0f;

    // Radial edge peak & angular coherence across r_frac in [0.16, 0.65].
    cv::Mat blurred_roi;
    cv::GaussianBlur(gray_roi, blurred_roi, cv::Size(0, 0), 1.0);
    cv::Mat gx_roi;
    cv::Mat gy_roi;
    cv::Sobel(blurred_roi, gx_roi, CV_32F, 1, 0, 3, 1.0 / 8.0);
    cv::Sobel(blurred_roi, gy_roi, CV_32F, 0, 1, 3, 1.0 / 8.0);

    constexpr int kAngles = 36;
    double best_mean_rad_grad = 0.0;
    double best_coherence = 0.0;
    for (int step = 0; step <= 24; ++step) {
        const double r_frac = 0.16 + 0.02 * static_cast<double>(step);
        const float r_px = static_cast<float>(r_frac * R);
        double sum_s = 0.0;
        int coherent_cnt = 0;
        for (int a = 0; a < kAngles; ++a) {
            const double th = (2.0 * kPi * static_cast<double>(a)) / static_cast<double>(kAngles);
            const float ct = static_cast<float>(std::cos(th));
            const float st = static_cast<float>(std::sin(th));
            const float px = static_cast<float>(local_cx) + r_px * ct;
            const float py = static_cast<float>(local_cy) + r_px * st;
            const float vx = bilinear_sample(gx_roi, px, py);
            const float vy = bilinear_sample(gy_roi, px, py);
            const double s = static_cast<double>(std::abs(vx * ct + vy * st));
            sum_s += s;
            if (s >= 6.0) {
                ++coherent_cnt;
            }
        }
        const double mean_s = sum_s / static_cast<double>(kAngles);
        if (mean_s > best_mean_rad_grad) {
            best_mean_rad_grad = mean_s;
            best_coherence = static_cast<double>(coherent_cnt) / static_cast<double>(kAngles);
        }
    }
    feat[6] = static_cast<float>(best_mean_rad_grad);
    feat[7] = static_cast<float>(best_coherence);

    const TextureFeatures tex = analyze_coin_texture_fft(gray_work, circle, cfg);
    feat[8] = static_cast<float>(tex.fft_high_low_ratio);

    return feat;
}

SvmClassifier SvmClassifier::train_linear(
    const std::vector<std::array<float, kObjectFeatureDim>>& features,
    const std::vector<ObjectClass>& labels,
    double c_reg) {
    if (features.empty() || features.size() != labels.size()) {
        throw std::invalid_argument("train_linear requires non-empty matching features and labels.");
    }
    if (c_reg <= 0.0) {
        throw std::invalid_argument("train_linear requires c_reg > 0.");
    }

    const int n = static_cast<int>(features.size());
    cv::Mat X(n, kObjectFeatureDim, CV_32F);
    cv::Mat y(n, 1, CV_32S);
    int coin_cnt = 0;
    int washer_cnt = 0;

    for (int i = 0; i < n; ++i) {
        const auto& f = features[static_cast<std::size_t>(i)];
        float* row = X.ptr<float>(i);
        for (int j = 0; j < kObjectFeatureDim; ++j) {
            row[j] = f[static_cast<std::size_t>(j)];
        }
        if (labels[static_cast<std::size_t>(i)] == ObjectClass::Washer) {
            y.at<int>(i, 0) = 1;
            ++washer_cnt;
        } else if (labels[static_cast<std::size_t>(i)] == ObjectClass::Coin) {
            y.at<int>(i, 0) = -1;
            ++coin_cnt;
        } else {
            throw std::invalid_argument("train_linear only supports Coin and Washer labels.");
        }
    }

    if (coin_cnt == 0 || washer_cnt == 0) {
        throw std::invalid_argument("train_linear requires at least one Coin and one Washer sample.");
    }

    SvmClassifier out;
    out.mean_ = cv::Mat::zeros(1, kObjectFeatureDim, CV_32F);
    out.inv_std_ = cv::Mat::ones(1, kObjectFeatureDim, CV_32F);

    for (int j = 0; j < kObjectFeatureDim; ++j) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            sum += static_cast<double>(X.at<float>(i, j));
        }
        const double mean = sum / static_cast<double>(n);
        double sq_sum = 0.0;
        for (int i = 0; i < n; ++i) {
            const double d = static_cast<double>(X.at<float>(i, j)) - mean;
            sq_sum += d * d;
        }
        const double std_dev = std::sqrt(sq_sum / static_cast<double>(n));
        const double inv_s = 1.0 / std::max(std_dev, 1e-6);

        out.mean_.at<float>(0, j) = static_cast<float>(mean);
        out.inv_std_.at<float>(0, j) = static_cast<float>(inv_s);

        for (int i = 0; i < n; ++i) {
            X.at<float>(i, j) = static_cast<float>((static_cast<double>(X.at<float>(i, j)) - mean) * inv_s);
        }
    }

    out.svm_ = cv::ml::SVM::create();
    out.svm_->setType(cv::ml::SVM::C_SVC);
    out.svm_->setKernel(cv::ml::SVM::LINEAR);
    out.svm_->setC(c_reg);
    out.svm_->setTermCriteria(
        cv::TermCriteria(cv::TermCriteria::MAX_ITER + cv::TermCriteria::EPS, 10000, 1e-6));

    if (!out.svm_->train(X, cv::ml::ROW_SAMPLE, y)) {
        throw std::runtime_error("cv::ml::SVM::train failed.");
    }
    return out;
}

std::pair<ObjectClass, float> SvmClassifier::predict(
    const std::array<float, kObjectFeatureDim>& features) const {
    if (svm_.empty() || !svm_->isTrained() || mean_.cols != kObjectFeatureDim ||
        inv_std_.cols != kObjectFeatureDim) {
        throw std::runtime_error("SvmClassifier is not initialized or trained.");
    }

    cv::Mat sample(1, kObjectFeatureDim, CV_32F);
    float* dst = sample.ptr<float>(0);
    const float* m = mean_.ptr<float>(0);
    const float* s = inv_std_.ptr<float>(0);
    for (int j = 0; j < kObjectFeatureDim; ++j) {
        dst[j] = (features[static_cast<std::size_t>(j)] - m[j]) * s[j];
    }

    const float cls = svm_->predict(sample);
    const float margin = svm_->predict(sample, cv::noArray(), cv::ml::StatModel::RAW_OUTPUT);
    const ObjectClass label = (cls > 0.0f) ? ObjectClass::Washer : ObjectClass::Coin;
    const double conf = 1.0 / (1.0 + std::exp(-std::abs(static_cast<double>(margin))));
    return {label, static_cast<float>(conf)};
}

std::array<float, kObjectFeatureDim> SvmClassifier::linear_weights() const {
    std::array<float, kObjectFeatureDim> w{};
    if (svm_.empty() || !svm_->isTrained()) {
        return w;
    }
    const cv::Mat sv = svm_->getSupportVectors();
    cv::Mat alpha;
    cv::Mat svidx;
    (void)svm_->getDecisionFunction(0, alpha, svidx);
    if (sv.empty() || alpha.empty()) {
        return w;
    }

    cv::Mat alpha_f;
    alpha.convertTo(alpha_f, CV_32F);
    for (int i = 0; i < sv.rows; ++i) {
        const float a = alpha_f.at<float>(0, i);
        const float* sv_row = sv.ptr<float>(i);
        for (int j = 0; j < std::min(sv.cols, kObjectFeatureDim); ++j) {
            w[static_cast<std::size_t>(j)] += a * sv_row[j];
        }
    }

    // Ensure sign aligns with +1 (Washer): evaluate w along its own direction.
    cv::Mat w_mat(1, kObjectFeatureDim, CV_32F, w.data());
    if (svm_->predict(w_mat) < 0.0f) {
        for (float& v : w) {
            v = -v;
        }
    }
    return w;
}

void SvmClassifier::save_yaml(const std::filesystem::path& path) const {
    if (svm_.empty() || !svm_->isTrained()) {
        throw std::runtime_error("Cannot save an untrained SvmClassifier.");
    }
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }

    cv::FileStorage fs(path.string(), cv::FileStorage::WRITE);
    if (!fs.isOpened()) {
        throw std::runtime_error("Failed to open SVM YAML path for writing: " + path.string());
    }

    fs << "feature_mean" << mean_;
    fs << "feature_inv_std" << inv_std_;
    fs << "svm" << "{";
    svm_->write(fs);
    fs << "}";
}

SvmClassifier SvmClassifier::load_yaml(const std::filesystem::path& path) {
    if (!std::filesystem::exists(path)) {
        throw std::runtime_error("SVM model file does not exist: " + path.string());
    }

    cv::FileStorage fs(path.string(), cv::FileStorage::READ);
    if (!fs.isOpened()) {
        throw std::runtime_error("Failed to open SVM model file: " + path.string());
    }

    SvmClassifier out;
    fs["feature_mean"] >> out.mean_;
    fs["feature_inv_std"] >> out.inv_std_;
    const cv::FileNode svm_node = fs["svm"];
    if (out.mean_.cols != kObjectFeatureDim || out.inv_std_.cols != kObjectFeatureDim || svm_node.empty()) {
        throw std::runtime_error("Invalid SVM model YAML structure in: " + path.string());
    }

    out.svm_ = cv::ml::SVM::create();
    out.svm_->read(svm_node);
    if (!out.svm_->isTrained()) {
        throw std::runtime_error("Loaded SVM model is not trained: " + path.string());
    }
    return out;
}

}  // namespace coin_washer
