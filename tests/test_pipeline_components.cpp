#include "coin_washer/circle_fit.hpp"
#include "coin_washer/config.hpp"
#include "coin_washer/features.hpp"

#include <opencv2/imgproc.hpp>

#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

void require(bool condition, const std::string& message) {
    if (!condition) {
        throw std::runtime_error("Test failed: " + message);
    }
}

bool approx_equal(double a, double b, double eps = 1e-4) {
    return std::abs(a - b) <= eps;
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

void test_circumcircle_3pts() {
    const auto c = coin_washer::circumcircle_3pts({150.0f, 100.0f}, {100.0f, 150.0f}, {50.0f, 100.0f});
    require(c.has_value(), "Valid 3-point circle should return a value");
    require(approx_equal(c->center.x, 100.0, 1e-3), "Circumcircle cx mismatch");
    require(approx_equal(c->center.y, 100.0, 1e-3), "Circumcircle cy mismatch");
    require(approx_equal(c->radius, 50.0, 1e-3), "Circumcircle radius mismatch");

    const auto col = coin_washer::circumcircle_3pts({0.0f, 0.0f}, {10.0f, 10.0f}, {20.0f, 20.0f});
    require(!col.has_value(), "Collinear points must return std::nullopt");
}

void test_fit_circle_kasa() {
    std::vector<cv::Point2f> pts;
    std::mt19937 rng(123);
    std::normal_distribution<float> noise(0.0f, 0.3f);
    for (int i = 0; i < 60; ++i) {
        const double th = 2.0 * kPi * static_cast<double>(i) / 60.0;
        pts.emplace_back(static_cast<float>(210.0 + 75.0 * std::cos(th)) + noise(rng),
                         static_cast<float>(165.0 + 75.0 * std::sin(th)) + noise(rng));
    }

    const auto res = coin_washer::fit_circle_kasa(pts);
    require(res.valid, "Kasa fit should succeed on noisy circle");
    require(approx_equal(res.circle.center.x, 210.0, 0.5), "Kasa cx mismatch");
    require(approx_equal(res.circle.center.y, 165.0, 0.5), "Kasa cy mismatch");
    require(approx_equal(res.circle.radius, 75.0, 0.5), "Kasa radius mismatch");
}

void test_fit_circle_ransac_with_shadow_outliers() {
    std::vector<cv::Point2f> pts;
    const int n = 72;
    for (int i = 0; i < n; ++i) {
        const double th = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(n);
        // 30% arc shifted +25 px radially outward to simulate a cast shadow lobe.
        const double r = (i < 22) ? (80.0 + 25.0) : 80.0;
        pts.emplace_back(static_cast<float>(300.0 + r * std::cos(th)),
                         static_cast<float>(250.0 + r * std::sin(th)));
    }

    const auto r1 = coin_washer::fit_circle_ransac(pts, 2.5, 250, 42);
    const auto r2 = coin_washer::fit_circle_ransac(pts, 2.5, 250, 42);
    require(r1.valid, "RANSAC fit should succeed with 30% shadow outliers");
    require(approx_equal(r1.circle.center.x, 300.0, 1.5), "RANSAC cx mismatch");
    require(approx_equal(r1.circle.center.y, 250.0, 1.5), "RANSAC cy mismatch");
    require(approx_equal(r1.circle.radius, 80.0, 1.5), "RANSAC radius mismatch");
    require(r1.inlier_count >= 50, "RANSAC should recover true arc inliers");
    require(r1.circle.center == r2.circle.center && r1.circle.radius == r2.circle.radius,
            "RANSAC must be deterministic for identical seeds");
}

void test_analyze_washer_hole_synthetic() {
    const coin_washer::PipelineConfig cfg;
    const coin_washer::Circle obj{{160.0f, 160.0f}, 80.0f};

    // 1. Synthetic washer: matte gray tabletop (175,175,175), silver ring (230,230,230), tabletop hole r=28.
    cv::Mat washer_bgr(320, 320, CV_8UC3, cv::Scalar(175, 175, 175));
    cv::circle(washer_bgr, cv::Point(160, 160), 80, cv::Scalar(230, 230, 230), cv::FILLED, cv::LINE_AA);
    cv::circle(washer_bgr, cv::Point(160, 160), 28, cv::Scalar(175, 175, 175), cv::FILLED, cv::LINE_AA);
    cv::Mat washer_lab;
    cv::Mat washer_gray;
    cv::cvtColor(washer_bgr, washer_lab, cv::COLOR_BGR2Lab);
    cv::cvtColor(washer_bgr, washer_gray, cv::COLOR_BGR2GRAY);
    const auto hole_w = coin_washer::analyze_washer_hole(
        washer_lab, washer_gray, compute_grad_mag(washer_gray), obj, cfg);
    require(hole_w.has_hole, "Synthetic washer must detect a centered hole");

    // 2. Synthetic bimetallic 2-Euro-like coin: silver outer rim + yellow/gold inner core.
    cv::Mat coin2e_bgr(320, 320, CV_8UC3, cv::Scalar(175, 175, 175));
    cv::circle(coin2e_bgr, cv::Point(160, 160), 80, cv::Scalar(215, 215, 215), cv::FILLED, cv::LINE_AA);
    cv::circle(coin2e_bgr, cv::Point(160, 160), 54, cv::Scalar(70, 165, 200), cv::FILLED, cv::LINE_AA);
    cv::Mat coin2e_lab;
    cv::Mat coin2e_gray;
    cv::cvtColor(coin2e_bgr, coin2e_lab, cv::COLOR_BGR2Lab);
    cv::cvtColor(coin2e_bgr, coin2e_gray, cv::COLOR_BGR2GRAY);
    const auto hole_2e = coin_washer::analyze_washer_hole(
        coin2e_lab, coin2e_gray, compute_grad_mag(coin2e_gray), obj, cfg);
    require(!hole_2e.has_hole, "Bimetallic 2-Euro-like coin must NOT be flagged as washer");

    // 3. Synthetic 1-Euro-like coin: gold outer ring + embossed silver core matching tabletop brightness.
    cv::Mat coin1e_bgr(320, 320, CV_8UC3, cv::Scalar(175, 175, 175));
    cv::circle(coin1e_bgr, cv::Point(160, 160), 80, cv::Scalar(75, 160, 195), cv::FILLED, cv::LINE_AA);
    cv::circle(coin1e_bgr, cv::Point(160, 160), 54, cv::Scalar(175, 175, 175), cv::FILLED, cv::LINE_AA);
    for (int r = 10; r <= 44; r += 8) {
        cv::circle(coin1e_bgr, cv::Point(160, 160), r, cv::Scalar(90, 90, 90), 2, cv::LINE_AA);
    }
    cv::Mat coin1e_lab;
    cv::Mat coin1e_gray;
    cv::cvtColor(coin1e_bgr, coin1e_lab, cv::COLOR_BGR2Lab);
    cv::cvtColor(coin1e_bgr, coin1e_gray, cv::COLOR_BGR2GRAY);
    const auto hole_1e = coin_washer::analyze_washer_hole(
        coin1e_lab, coin1e_gray, compute_grad_mag(coin1e_gray), obj, cfg);
    require(!hole_1e.has_hole, "Embossed 1-Euro-like silver core must NOT be flagged as washer");

    // 4. Low-contrast silver washer: metal (185,185,185) near tabletop (175,175,175), shadowed inner rim at r=28.
    cv::Mat silver_bgr(320, 320, CV_8UC3, cv::Scalar(175, 175, 175));
    cv::circle(silver_bgr, cv::Point(160, 160), 80, cv::Scalar(185, 185, 185), cv::FILLED, cv::LINE_AA);
    cv::circle(silver_bgr, cv::Point(160, 160), 28, cv::Scalar(175, 175, 175), cv::FILLED, cv::LINE_AA);
    cv::circle(silver_bgr, cv::Point(160, 160), 28, cv::Scalar(95, 95, 95), 2, cv::LINE_AA);
    cv::Mat silver_lab;
    cv::Mat silver_gray;
    cv::cvtColor(silver_bgr, silver_lab, cv::COLOR_BGR2Lab);
    cv::cvtColor(silver_bgr, silver_gray, cv::COLOR_BGR2GRAY);
    const auto hole_silver = coin_washer::analyze_washer_hole(
        silver_lab, silver_gray, compute_grad_mag(silver_gray), obj, cfg);
    require(hole_silver.has_hole, "Low-contrast silver washer must detect a centered hole");

    // 5. Thin-ring small dark washer: R=44, r_hole=27 (ratio=0.614), shadowed hole (115,115,115) vs tabletop (175,175,175).
    const coin_washer::Circle small_obj{{160.0f, 160.0f}, 44.0f};
    cv::Mat thin_bgr(320, 320, CV_8UC3, cv::Scalar(175, 175, 175));
    cv::circle(thin_bgr, cv::Point(160, 160), 44, cv::Scalar(50, 50, 50), cv::FILLED, cv::LINE_AA);
    cv::circle(thin_bgr, cv::Point(160, 160), 27, cv::Scalar(115, 115, 115), cv::FILLED, cv::LINE_AA);
    cv::Mat thin_lab;
    cv::Mat thin_gray;
    cv::cvtColor(thin_bgr, thin_lab, cv::COLOR_BGR2Lab);
    cv::cvtColor(thin_bgr, thin_gray, cv::COLOR_BGR2GRAY);
    const auto hole_thin = coin_washer::analyze_washer_hole(
        thin_lab, thin_gray, compute_grad_mag(thin_gray), small_obj, cfg);
    require(hole_thin.has_hole, "Thin-ring small dark washer must detect a centered hole");
}

void test_analyze_coin_texture_fft_synthetic() {
    const coin_washer::PipelineConfig cfg;
    const coin_washer::Circle obj{{128.0f, 128.0f}, 80.0f};

    // Blank smooth disc: constant 180 on 0 background -> mean subtraction + Hann window prevents step ringing.
    cv::Mat blank_gray(256, 256, CV_8UC1, cv::Scalar(0));
    cv::circle(blank_gray, cv::Point(128, 128), 80, cv::Scalar(180), cv::FILLED);
    const auto tex_blank = coin_washer::analyze_coin_texture_fft(blank_gray, obj, cfg);
    require(tex_blank.fft_high_low_ratio < 0.02,
            "Blank smooth disc must have negligible high-to-low FFT ratio");

    // Embossed textured disc: high-frequency relief pattern inside interior.
    cv::Mat tex_gray = blank_gray.clone();
    for (int y = 60; y <= 196; y += 6) {
        for (int x = 60; x <= 196; x += 6) {
            if (std::hypot(x - 128, y - 128) <= 65.0) {
                const int val = ((x / 6 + y / 6) % 2 == 0) ? 225 : 135;
                cv::circle(tex_gray, cv::Point(x, y), 2, cv::Scalar(val), cv::FILLED);
            }
        }
    }
    const auto tex_coin = coin_washer::analyze_coin_texture_fft(tex_gray, obj, cfg);
    require(tex_coin.fft_high_low_ratio > 0.20,
            "Textured coin disc should have strong high-to-low FFT ratio");
    require(tex_coin.fft_high_low_ratio > 10.0 * std::max(tex_blank.fft_high_low_ratio, 1e-4),
            "Textured coin FFT ratio should be >10x higher than blank smooth disc");
}

}  // namespace

int main() {
    try {
        test_circumcircle_3pts();
        test_fit_circle_kasa();
        test_fit_circle_ransac_with_shadow_outliers();
        test_analyze_washer_hole_synthetic();
        test_analyze_coin_texture_fft_synthetic();
        std::cout << "All pipeline component tests passed.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
