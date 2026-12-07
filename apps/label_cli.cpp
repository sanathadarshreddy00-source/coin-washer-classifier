#include "coin_washer/evaluation.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace {

using coin_washer::GroundTruthObject;
using coin_washer::ObjectClass;

constexpr const char* kWindowName = "Coin & Washer Labeler";

void print_usage(const char* exe_name) {
    std::cout << "Usage: " << exe_name
              << " [--images <dir>] [--output <csv>] [--max-height <px>] [--verify-dir <dir>]\n"
              << "Defaults:\n"
              << "  --images     data/raw\n"
              << "  --output     data/ground_truth/annotations.csv\n"
              << "  --max-height 900\n"
              << "Controls:\n"
              << "  Left-click   1st click = center, 2nd click = outer rim\n"
              << "  Right-click  Cancel pending center, or delete nearest circle\n"
              << "  c / w        Switch active class to Coin / Washer\n"
              << "  z            Undo last annotation on current image\n"
              << "  n / Enter    Save and go to next image\n"
              << "  p            Save and go to previous image\n"
              << "  q / Esc      Cancel pending center (if active) or save and quit\n";
}

bool is_image_file(const std::filesystem::path& path) {
    if (!std::filesystem::is_regular_file(path)) {
        return false;
    }
    std::string ext = path.extension().string();
    for (char& ch : ext) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png";
}

std::vector<std::filesystem::path> collect_images(const std::filesystem::path& dir) {
    if (!std::filesystem::exists(dir) || !std::filesystem::is_directory(dir)) {
        throw std::runtime_error("Images directory does not exist: " + dir.string());
    }
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (is_image_file(entry.path())) {
            files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end(), [](const auto& a, const auto& b) {
        return a.filename().string() < b.filename().string();
    });
    return files;
}

std::vector<GroundTruthObject> flatten_annotations(
    const std::map<std::string, std::vector<GroundTruthObject>>& by_image) {
    std::vector<GroundTruthObject> all;
    for (const auto& [name, vec] : by_image) {
        (void)name;
        all.insert(all.end(), vec.begin(), vec.end());
    }
    return all;
}

cv::Scalar class_color(ObjectClass label) {
    if (label == ObjectClass::Coin) {
        return cv::Scalar(0, 200, 255);
    }
    if (label == ObjectClass::Washer) {
        return cv::Scalar(255, 110, 20);
    }
    return cv::Scalar(180, 180, 180);
}

void draw_annotations_on_image(cv::Mat& canvas,
                               const std::vector<GroundTruthObject>& items,
                               double scale,
                               int thickness) {
    for (std::size_t i = 0; i < items.size(); ++i) {
        const auto& item = items[i];
        const cv::Point center(
            static_cast<int>(std::lround(item.circle.center.x * scale)),
            static_cast<int>(std::lround(item.circle.center.y * scale)));
        const int radius = std::max(1, static_cast<int>(std::lround(item.circle.radius * scale)));
        const cv::Scalar color = class_color(item.label);

        cv::circle(canvas, center, radius, color, thickness, cv::LINE_AA);
        cv::drawMarker(canvas, center, color, cv::MARKER_CROSS, 10, std::max(1, thickness - 1), cv::LINE_AA);

        const std::string tag = (item.label == ObjectClass::Coin ? "C" : "W") + std::to_string(i + 1);
        cv::putText(canvas, tag, center + cv::Point(6, -6), cv::FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv::LINE_AA);
    }
}

struct LabelerState {
    std::string image_name;
    double scale = 1.0;
    int banner_height = 56;
    ObjectClass active_class = ObjectClass::Coin;
    std::optional<cv::Point2f> pending_center_full;
    cv::Point2f cursor_full{0.0f, 0.0f};
    std::vector<GroundTruthObject>* current_list = nullptr;
    bool dirty = true;
};

void on_mouse(int event, int x, int y, int /*flags*/, void* userdata) {
    auto* state = static_cast<LabelerState*>(userdata);
    if (!state || !state->current_list) {
        return;
    }

    const int img_y = y - state->banner_height;
    if (img_y < 0) {
        return;
    }

    const cv::Point2f pt_full(
        static_cast<float>(x / state->scale),
        static_cast<float>(img_y / state->scale));

    if (event == cv::EVENT_MOUSEMOVE) {
        state->cursor_full = pt_full;
        if (state->pending_center_full.has_value()) {
            state->dirty = true;
        }
        return;
    }

    if (event == cv::EVENT_LBUTTONDOWN) {
        state->cursor_full = pt_full;
        if (!state->pending_center_full.has_value()) {
            state->pending_center_full = pt_full;
        } else {
            const float dx = pt_full.x - state->pending_center_full->x;
            const float dy = pt_full.y - state->pending_center_full->y;
            const float radius = std::hypot(dx, dy);
            if (radius >= 5.0f) {
                GroundTruthObject obj;
                obj.image = state->image_name;
                obj.label = state->active_class;
                obj.circle = coin_washer::Circle{*state->pending_center_full, radius};
                state->current_list->push_back(obj);
            }
            state->pending_center_full.reset();
        }
        state->dirty = true;
        return;
    }

    if (event == cv::EVENT_RBUTTONDOWN) {
        if (state->pending_center_full.has_value()) {
            state->pending_center_full.reset();
            state->dirty = true;
            return;
        }
        auto& list = *state->current_list;
        double best_dist = std::numeric_limits<double>::max();
        std::size_t best_idx = list.size();
        for (std::size_t i = 0; i < list.size(); ++i) {
            const double d = std::hypot(
                static_cast<double>(pt_full.x - list[i].circle.center.x),
                static_cast<double>(pt_full.y - list[i].circle.center.y));
            const double hit_radius = std::max(static_cast<double>(list[i].circle.radius), 30.0);
            if (d <= hit_radius && d < best_dist) {
                best_dist = d;
                best_idx = i;
            }
        }
        if (best_idx < list.size()) {
            list.erase(list.begin() + static_cast<std::ptrdiff_t>(best_idx));
            state->dirty = true;
        }
    }
}

cv::Mat render_frame(const cv::Mat& scaled_img, const LabelerState& state,
                     std::size_t img_idx, std::size_t total_imgs) {
    cv::Mat frame(scaled_img.rows + state.banner_height, scaled_img.cols, CV_8UC3, cv::Scalar(24, 24, 24));
    scaled_img.copyTo(frame(cv::Rect(0, state.banner_height, scaled_img.cols, scaled_img.rows)));

    cv::Mat img_roi = frame(cv::Rect(0, state.banner_height, scaled_img.cols, scaled_img.rows));
    if (state.current_list) {
        draw_annotations_on_image(img_roi, *state.current_list, state.scale, 2);
    }

    if (state.pending_center_full.has_value()) {
        const cv::Point c(
            static_cast<int>(std::lround(state.pending_center_full->x * state.scale)),
            static_cast<int>(std::lround(state.pending_center_full->y * state.scale)));
        const int r = static_cast<int>(std::lround(
            std::hypot(state.cursor_full.x - state.pending_center_full->x,
                       state.cursor_full.y - state.pending_center_full->y) * state.scale));
        const cv::Scalar col = class_color(state.active_class);
        cv::drawMarker(img_roi, c, col, cv::MARKER_CROSS, 14, 2, cv::LINE_AA);
        if (r > 1) {
            cv::circle(img_roi, c, r, col, 1, cv::LINE_AA);
        }
    }

    int coins = 0;
    int washers = 0;
    if (state.current_list) {
        for (const auto& obj : *state.current_list) {
            if (obj.label == ObjectClass::Coin) {
                ++coins;
            } else if (obj.label == ObjectClass::Washer) {
                ++washers;
            }
        }
    }

    const std::string line1 =
        "[" + std::to_string(img_idx + 1) + "/" + std::to_string(total_imgs) + "] " +
        state.image_name + " | Active: " +
        (state.active_class == ObjectClass::Coin ? "COIN" : "WASHER") +
        " | Count: " + std::to_string(coins + washers) +
        " (" + std::to_string(coins) + "C, " + std::to_string(washers) + "W)";
    const std::string line2 =
        "LClick: center->rim | RClick: cancel/del | [c]oin [w]asher [z]undo [n/Enter]next [p]rev [q]save+quit";

    cv::putText(frame, line1, cv::Point(12, 22), cv::FONT_HERSHEY_SIMPLEX, 0.58,
                class_color(state.active_class), 1, cv::LINE_AA);
    cv::putText(frame, line2, cv::Point(12, 44), cv::FONT_HERSHEY_SIMPLEX, 0.46,
                cv::Scalar(210, 210, 210), 1, cv::LINE_AA);
    return frame;
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path images_dir = "data/raw";
    std::filesystem::path output_csv = "data/ground_truth/annotations.csv";
    std::filesystem::path verify_dir;
    int max_height = 900;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--images" && i + 1 < argc) {
            images_dir = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            output_csv = argv[++i];
        } else if (arg == "--max-height" && i + 1 < argc) {
            max_height = std::stoi(argv[++i]);
        } else if (arg == "--verify-dir" && i + 1 < argc) {
            verify_dir = argv[++i];
        } else {
            std::cerr << "Unknown or incomplete argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (max_height < 200) {
        std::cerr << "Error: --max-height must be >= 200.\n";
        return 1;
    }

    try {
        const auto image_paths = collect_images(images_dir);
        if (image_paths.empty()) {
            std::cerr << "Error: No images found in " << images_dir << "\n";
            return 1;
        }

        std::map<std::string, std::vector<GroundTruthObject>> annotations_by_image;
        if (std::filesystem::exists(output_csv)) {
            for (const auto& obj : coin_washer::load_annotations_csv(output_csv)) {
                annotations_by_image[obj.image].push_back(obj);
            }
        }

        if (!verify_dir.empty()) {
            std::filesystem::create_directories(verify_dir);
            for (const auto& path : image_paths) {
                const cv::Mat img = cv::imread(path.string(), cv::IMREAD_COLOR);
                if (img.empty()) {
                    throw std::runtime_error("Failed to load image: " + path.string());
                }
                cv::Mat canvas = img.clone();
                const std::string name = path.filename().string();
                const auto it = annotations_by_image.find(name);
                if (it != annotations_by_image.end()) {
                    draw_annotations_on_image(canvas, it->second, 1.0, 4);
                }
                const std::filesystem::path out_file = verify_dir / name;
                if (!cv::imwrite(out_file.string(), canvas)) {
                    throw std::runtime_error("Failed to write verification image: " + out_file.string());
                }
            }
            std::cout << "Wrote " << image_paths.size() << " verification overlays to "
                      << verify_dir.string() << "\n";
            return 0;
        }

        cv::namedWindow(kWindowName, cv::WINDOW_AUTOSIZE);
        LabelerState state;
        cv::setMouseCallback(kWindowName, on_mouse, &state);

        std::size_t idx = 0;
        bool running = true;
        while (running) {
            const auto& img_path = image_paths[idx];
            const cv::Mat full_img = cv::imread(img_path.string(), cv::IMREAD_COLOR);
            if (full_img.empty()) {
                throw std::runtime_error("Failed to read image: " + img_path.string());
            }

            state.image_name = img_path.filename().string();
            state.scale = std::min(1.0, static_cast<double>(max_height) / static_cast<double>(full_img.rows));
            state.pending_center_full.reset();
            state.current_list = &annotations_by_image[state.image_name];
            state.dirty = true;

            cv::Mat scaled_img;
            if (state.scale < 1.0) {
                cv::resize(full_img, scaled_img, cv::Size(), state.scale, state.scale, cv::INTER_AREA);
            } else {
                scaled_img = full_img;
            }

            bool switch_image = false;
            while (!switch_image && running) {
                if (state.dirty) {
                    const cv::Mat frame = render_frame(scaled_img, state, idx, image_paths.size());
                    cv::imshow(kWindowName, frame);
                    state.dirty = false;
                }

                const int key = cv::waitKey(20);
                if (cv::getWindowProperty(kWindowName, cv::WND_PROP_VISIBLE) < 1.0) {
                    running = false;
                    break;
                }
                if (key < 0) {
                    continue;
                }

                const int low_key = key & 0xFF;
                if (low_key == 'c' || low_key == 'C') {
                    state.active_class = ObjectClass::Coin;
                    state.dirty = true;
                } else if (low_key == 'w' || low_key == 'W') {
                    state.active_class = ObjectClass::Washer;
                    state.dirty = true;
                } else if (low_key == 'z' || low_key == 'Z') {
                    if (state.pending_center_full.has_value()) {
                        state.pending_center_full.reset();
                    } else if (!state.current_list->empty()) {
                        state.current_list->pop_back();
                    }
                    state.dirty = true;
                } else if (low_key == 'n' || low_key == 'N' || low_key == 13 || low_key == 32) {
                    coin_washer::save_annotations_csv(output_csv, flatten_annotations(annotations_by_image));
                    if (idx + 1 < image_paths.size()) {
                        ++idx;
                    } else {
                        std::cout << "Reached last image. Saved annotations to " << output_csv << "\n";
                    }
                    switch_image = true;
                } else if (low_key == 'p' || low_key == 'P') {
                    coin_washer::save_annotations_csv(output_csv, flatten_annotations(annotations_by_image));
                    if (idx > 0) {
                        --idx;
                    }
                    switch_image = true;
                } else if (low_key == 27) {
                    if (state.pending_center_full.has_value()) {
                        state.pending_center_full.reset();
                        state.dirty = true;
                    } else {
                        running = false;
                    }
                } else if (low_key == 'q' || low_key == 'Q') {
                    running = false;
                }
            }
        }

        cv::destroyAllWindows();
        const auto all = flatten_annotations(annotations_by_image);
        coin_washer::save_annotations_csv(output_csv, all);
        std::cout << "Saved " << all.size() << " annotations to " << output_csv.string() << "\n";
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
