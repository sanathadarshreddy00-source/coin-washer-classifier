# Coin and Washer Classification (C++ / OpenCV Rebuild)

Rebuilding an earlier MATLAB Digital Signal Processing project into a structured C++17 / OpenCV computer vision repository with quantitative evaluation.

## Repository Layout

- `apps/` — CLI executables (`coin_washer_cli`, `coin_washer_label_cli`, `coin_washer_eval_cli`).
- `configs/` — YAML configuration files (`configs/default.yaml`).
- `data/ground_truth/` — Scene-grouped `dev`/`test` split manifest (`splits.csv`) and ground-truth annotations.
- `data/samples/` — Sample test images tracked in Git (`Coins_3.jpg`, `Coin_Washer_2.jpg`, `Washers_1.jpg`).
- `data/raw/` — Full local dataset (13 `4080x3060` images, gitignored).
- `include/coin_washer/` — Public library headers (`types.hpp`, `config.hpp`, `circle_fit.hpp`, `detector.hpp`, `features.hpp`, `pipeline.hpp`, `visualization.hpp`, `metrics.hpp`, `evaluation.hpp`).
- `src/` — Core library implementation (`coin_washer_lib`).
- `tests/` — Unit and smoke tests (`coin_washer_tests`, `coin_washer_eval_tests`, `coin_washer_component_tests`).
- `legacy/matlab/` — Archived MATLAB prototype scripts, original README, and baseline output screenshots (`legacy/matlab/results/`).

## Build & Test

Requirements:
- CMake >= 3.21, Ninja, and a C++17 compiler (tested with MSVC 2022)
- OpenCV 4.x (e.g., `OpenCV_DIR` pointing to the OpenCV `build/` directory, or configured via `CMakeUserPresets.json`)

```powershell
# Configure (pass -DOpenCV_DIR=<path-to-opencv-build> or use a local preset in CMakeUserPresets.json)
cmake --preset release -DOpenCV_DIR=third_party/opencv/build

# Build
cmake --build --preset release

# Run tests
ctest --preset release --output-on-failure
```

## CLI Usage

```powershell
# Single-image inference
build/release/coin_washer_cli --input data/samples/Coins_3.jpg --config configs/default.yaml

# Interactive 2-click ground-truth labeling
build/release/coin_washer_label_cli --images data/raw --output data/ground_truth/annotations.csv

# Batch evaluation across a split
build/release/coin_washer_eval_cli --images data/raw --annotations data/ground_truth/annotations.csv --splits data/ground_truth/splits.csv --split dev --config configs/default.yaml
```

Optional `--output <path>` on `coin_washer_cli` and `--report <md>` / `--vis-dir <dir>` on `coin_washer_eval_cli` save visualization overlays and markdown reports.

## Status

- **Step 1 (Complete):** Repository structure cleaned up, Git history hoisted to the root, raw dataset deduplicated, and MATLAB baseline archived under `legacy/matlab/`.
- **Step 2 (Complete):** C++17 CMake project scaffolded with OpenCV 4.11.0, YAML config support, analytical circle-IoU metric, visualization utility, CLI skeleton, and CTest smoke tests.
- **Step 3 (Complete):** Scene-grouped `dev`/`test` split manifest, 143 verified ground-truth annotations across all 13 images, interactive 2-click labeler (`coin_washer_label_cli`), batch evaluator (`coin_washer_eval_cli`), and evaluation unit tests.
- **Step 4 (Complete):** Pipeline 1 (`hybrid_fft`) implemented, unit-tested, and verified on the `dev` split (`90/90` TP, `1.000` F1, `1.000` class accuracy, `0.944` mean IoU); `test` split held out.
- **Next:** Design and implement Pipeline 2 (alternate method), then compare both pipelines on held-out `test` and perturbation stress tests.
