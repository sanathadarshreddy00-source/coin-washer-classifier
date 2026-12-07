# Coin and Washer Classification (C++ / OpenCV Rebuild)

Rebuilding an earlier MATLAB Digital Signal Processing project into a structured C++ / OpenCV computer vision repository with quantitative evaluation.

## Repository Layout

- `data/samples/` — Sample test images tracked in Git (`Coins_3.jpg`, `Coin_Washer_2.jpg`, `Washers_1.jpg`).
- `data/raw/` — Full local dataset (13 `4080x3060` images, gitignored).
- `legacy/matlab/` — Archived MATLAB prototype scripts, original README, and baseline output screenshots (`legacy/matlab/results/`).

## Status

- **Step 1 (Complete):** Repository structure cleaned up, Git history hoisted to the root, raw dataset deduplicated, and MATLAB baseline archived under `legacy/matlab/`.
- **Next:** Set up the C++ / OpenCV build environment, scaffold the CMake project at the repository root, create ground-truth annotations, and rebuild the detection and classification pipeline with proper evaluation.
