# Coin and Washer Classification (C++ / OpenCV Rebuild)

Rebuilding an earlier MATLAB Digital Signal Processing project into a structured C++17 / OpenCV computer vision repository with quantitative evaluation.

## Repository Layout

- `apps/` — CLI executables (`coin_washer_cli`).
- `configs/` — YAML configuration files (`configs/default.yaml`).
- `data/samples/` — Sample test images tracked in Git (`Coins_3.jpg`, `Coin_Washer_2.jpg`, `Washers_1.jpg`).
- `data/raw/` — Full local dataset (13 `4080x3060` images, gitignored).
- `include/coin_washer/` — Public library headers (`types.hpp`, `config.hpp`, `pipeline.hpp`, `visualization.hpp`, `metrics.hpp`).
- `src/` — Core library implementation (`coin_washer_lib`).
- `tests/` — Unit and smoke tests (`coin_washer_tests`).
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
build/release/coin_washer_cli --input data/samples/Coins_3.jpg --config configs/default.yaml
```

Optional `--output <path>` writes a visualization image with detected overlays.

## Status

- **Step 1 (Complete):** Repository structure cleaned up, Git history hoisted to the root, raw dataset deduplicated, and MATLAB baseline archived under `legacy/matlab/`.
- **Step 2 (Complete):** C++17 CMake project scaffolded with OpenCV 4.11.0, YAML config support, analytical circle-IoU metric, visualization utility, CLI skeleton, and CTest smoke tests.
- **Next:** Ground-truth annotation and quantitative evaluation harness, followed by the detection and classification pipeline implementation.
