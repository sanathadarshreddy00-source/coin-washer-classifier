# Coin & Washer Detection and Classification (C++17 / OpenCV)

C++17 / OpenCV 4.11 rebuild and quantitative benchmark of an academic MATLAB DSP coin-and-washer classification prototype. Two distinct pipelines are implemented cleanly side-by-side and evaluated on a scene-grouped dataset split (`dev`: 8 images / 90 objects; held-out `test`: 5 images / 53 objects) plus an 8-condition deterministic perturbation stress suite.

> **Repository note:** The original MATLAB prototype and sample images remain untouched in [`legacy/matlab/`](legacy/matlab/) for reference. Because `dev`/`test` raw images and local OpenCV binaries are gitignored, tracked reproduction visuals are provided in [`docs/results/`](docs/results/) and sample test images in [`data/samples/`](data/samples/).

---

## 1. Pipelines Implemented

| Component | Pipeline A: `hybrid_fft` ([`configs/default.yaml`](configs/default.yaml)) | Pipeline B: `contour_svm` ([`configs/contour_svm.yaml`](configs/contour_svm.yaml)) |
|---|---|---|
| **Circle Proposal** | Multi-pass `HOUGH_GRADIENT_ALT` with scale-relative radius bounds (`[0.020, 0.110] * min(W, H)`) | 3-channel CIE Lab Canny (`L*`: 25/75, `a*, b*`: 12/36) + `3x3` close + `findContours(RETR_EXTERNAL)` |
| **Geometry Refinement & Validation** | 72-ray CIE Lab directional gradient RANSAC circle fit + local-annulus `[1.15R, 1.45R]` Lab foreground check | RANSAC circle fit against `5x5` dilated `edge_support_map` + hull fill / edge-support gates + shared local-annulus Lab check |
| **Classification Stage** | Two-stage cascade: radial-gradient inner-hole RANSAC + local-bg Lab hole test, then radial Hann-windowed 2D `cv::dft` | 9-D rotation/scale-invariant feature vector (Lab center/ring/bg contrasts, interior gradient, radial edge peak & coherence, FFT high/low ratio) + standardized linear `cv::ml::SVM` trained only on `dev` |

Key bug fixes over the legacy MATLAB script:
- Replaced hardcoded pixel radius bounds (`[48, 120]` / `[150, 265]`) with image-scale-relative bounds.
- Replaced binary Canny + Hough inner-ring lock (which misfired on bi-metallic 2-euro coins) with local-annulus CIE Lab verification and radial gradient peak consistency.
- Replaced unwindowed zero-padded rectangular FFT patches with circular mean-subtracted radial Hann-windowed 2D DFTs to eliminate disc-boundary step spectral leakage.

---

## 2. Dataset & Ground-Truth Protocol

- **13 raw images** (`3060x4080` portrait after EXIF orientation), **143 manually labeled circular objects** (`data/ground_truth/annotations.csv`).
- **Scene-grouped split** (`data/ground_truth/splits.csv`, zero scene leakage between camera bursts):
  - **`dev` (8 images, 90 objects):** 36 Coins, 54 Washers across 4 physical scenes (`scene_A`, `scene_C`, `scene_E`, `scene_G`).
  - **`test` (5 images, 53 objects):** 28 Coins, 25 Washers across 3 physical scenes (`scene_B`, `scene_D`, `scene_F`), held out untouched until both pipelines and [`configs/svm_model.yaml`](configs/svm_model.yaml) were frozen and committed.
- **4-scene Leave-One-Scene-Out CV (`dev` only, `coin_washer_train_svm_cli`):** linear SVM achieved **88/90 (0.978)** classification accuracy (`scene_A`: 20/20, `scene_C`: 26/26, `scene_E`: 18/20, `scene_G`: 24/24) before refitting on all 90 `dev` objects.

---

## 3. Quantitative Evaluation (`dev` & Held-Out `test`)

Evaluated strictly at IoU >= 0.500 using 1-to-1 greedy circle matching (`coin_washer_eval_cli`). No thresholds or weights were adjusted after evaluating `test`.

| Split | Pipeline | GT | Pred | TP / FP / FN | Precision | Recall | F1 | Mean IoU | Center Err (px) | Radius Rel Err (%) | Matched Class Acc | Mean Runtime (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev` | `hybrid_fft` | 90 | 90 | 90 / 0 / 0 | 1.000 | 1.000 | 1.000 | 0.944 | 5.83 | 1.74 | 1.000 (90/90) | 346.99 |
| `dev` | `contour_svm` | 90 | 90 | 90 / 0 / 0 | 1.000 | 1.000 | 1.000 | 0.944 | 5.63 | 1.90 | 1.000 (90/90) | 132.85 |
| `test` | `hybrid_fft` | 53 | 53 | 53 / 0 / 0 | 1.000 | 1.000 | 1.000 | 0.945 | 5.85 | 1.58 | 1.000 (53/53) | 368.04 |
| `test` | `contour_svm` | 53 | 47 | 47 / 0 / 6 | 1.000 | 0.887 | 0.940 | 0.944 | 5.26 | 1.99 | 1.000 (47/47) | 145.13 |

All 6 false negatives for `contour_svm` on `test` occurred in `Washers_3.jpg` (7/13 washers detected; `Coins_3`, `Coins_4`, `Coin_Washer_3`, `Coin_Washer_4` were 100%). Tightly clustered or low-contrast silver washers cause `RETR_EXTERNAL` Canny contours to break or merge into multi-object components that fail single-circle RANSAC gating, whereas `HOUGH_GRADIENT_ALT` votes per edge pixel independently.

### Visual Comparison on Held-Out `test`

Blue outlines mark predicted circles; green outlines mark ground-truth annotations. Notice all 16/16 detections succeed on mixed `Coin_Washer_3.jpg` for both pipelines, while 6 clustered/low-contrast washers are missed by `contour_svm` in `Washers_3.jpg`.

| `hybrid_fft` (`Coin_Washer_3.jpg`: 16/16 TP) | `contour_svm` (`Coin_Washer_3.jpg`: 16/16 TP) |
|---|---|
| ![hybrid_fft Coin_Washer_3](docs/results/hybrid_fft/Coin_Washer_3.jpg) | ![contour_svm Coin_Washer_3](docs/results/contour_svm/Coin_Washer_3.jpg) |

| `hybrid_fft` (`Washers_3.jpg`: 13/13 TP) | `contour_svm` (`Washers_3.jpg`: 7/13 TP, 6 FN) |
|---|---|
| ![hybrid_fft Washers_3](docs/results/hybrid_fft/Washers_3.jpg) | ![contour_svm Washers_3](docs/results/contour_svm/Washers_3.jpg) |

---

## 4. Perturbation Stress Benchmark (Held-Out `test`, 53 Objects, Seed 42)

Measured with `coin_washer_stress_cli --split test` across 8 deterministic image degradations:

| Condition | Description | `hybrid_fft` F1 (TP/FP/FN) | `hybrid_fft` Class Acc | `hybrid_fft` ms | `contour_svm` F1 (TP/FP/FN) | `contour_svm` Class Acc | `contour_svm` ms |
|---|---|---:|---:|---:|---:|---:|---:|
| `clean` | Unperturbed held-out image | 1.000 (53/0/0) | 1.000 (53/53) | 354.1 | 0.940 (47/0/6) | 1.000 (47/47) | 103.0 |
| `darken_0.6x` | Uniform exposure drop (`0.60x`) | 0.961 (49/0/4) | 0.939 (46/49) | 278.3 | 0.940 (47/0/6) | 1.000 (47/47) | 92.5 |
| `brighten_1.35x` | Over-exposure (`1.35x`, clamped 255) | 1.000 (53/0/0) | 1.000 (53/53) | 376.9 | 0.950 (48/0/5) | 1.000 (48/48) | 89.5 |
| `low_contrast_0.5x` | Contrast compression (`0.50x + 64`) | 0.907 (44/0/9) | 0.909 (40/44) | 265.2 | 0.884 (42/0/11) | 0.976 (41/42) | 91.7 |
| `blur_sigma_2.5` | Gaussian defocus (`sigma = 2.5 px`) | 0.931 (47/1/6) | 0.404 (19/47) | 279.5 | 0.962 (50/1/3) | 0.920 (46/50) | 111.1 |
| `blur_sigma_5.0` | Heavy Gaussian defocus (`sigma = 5.0 px`) | 0.884 (42/0/11) | 0.286 (12/42) | 236.0 | 0.800 (36/1/17) | 0.972 (35/36) | 90.0 |
| `noise_sigma_15` | Additive Gaussian noise (`sigma = 15 DN`) | 1.000 (53/0/0) | 1.000 (53/53) | 893.3 | 0.950 (48/0/5) | 1.000 (48/48) | 100.2 |
| `scale_0.65x` | Spatial downsampling (`0.65x` + scaled GT) | 1.000 (53/0/0) | 0.981 (52/53) | 142.6 | 0.962 (50/1/3) | 1.000 (50/50) | 47.6 |

### Key Takeaways & Limitations
- **Complementary failure modes:** `hybrid_fft` maintains higher detection recall on clean, noisy, and downscaled scenes (`1.000` F1), but suffers severe runtime inflation under Gaussian noise (`893.3 ms`) and catastrophic classification collapse under defocus (`0.404` -> `0.286` accuracy) as blur suppresses both inner-rim gradients and high-frequency surface texture. Conversely, `contour_svm` runs ~2.5x-3.4x faster on clean images (and ~8.9x faster under noise) and retains `0.920-0.972` classification accuracy under heavy defocus by combining Lab color/luminance contrasts with radial-edge and FFT features, at the cost of fragile `RETR_EXTERNAL` contours on clustered or low-contrast silver washers.
- **Dataset limitations:** All 13 photos (143 objects) were captured indoors against a matte grey backdrop with minimal object overlap. Neither pipeline is calibrated for heavily cluttered backgrounds, severe occlusion, or arbitrary non-metallic discs without re-training or background modeling.

---

## 5. Repository Structure

```text
├── apps/
│   ├── detect_cli.cpp          # Run either pipeline on single images or directories
│   ├── label_cli.cpp           # Interactive OpenCV GT annotation tool
│   ├── eval_cli.cpp            # Quantitative IoU-matched dataset evaluator + Markdown reports
│   ├── train_svm_cli.cpp       # Dev-only LOSO CV trainer for configs/svm_model.yaml
│   └── stress_cli.cpp          # 8-condition deterministic perturbation benchmark CLI
├── configs/                    # Pipeline YAMLs (default.yaml, contour_svm.yaml, svm_model.yaml)
├── data/
│   ├── ground_truth/           # Tracked annotations.csv and scene-grouped splits.csv
│   └── samples/                # Tracked sample photos for quick local smoke tests
├── docs/results/               # Tracked low-footprint test visual comparisons
├── include/coin_washer/        # Public C++17 headers (config, detector, svm_classifier, pipeline, evaluation, metrics, visualization)
├── src/                        # Library implementations
├── tests/                      # Unit/component tests (smoke, evaluation, component, contour_svm)
└── legacy/matlab/              # Archived original MATLAB scripts & outputs
```

---

## 6. Build, Test, and Usage (Windows MSVC + CMake Presets)

Ensure OpenCV 4.x is discoverable via `OpenCV_DIR` (configured in `CMakeUserPresets.json` for `local-release`) and initialize MSVC x64 build tools (`vcvars64.bat`):

```powershell
# Configure, build, and run all 4 unit/component tests
cmake --preset local-release
cmake --build --preset local-release
ctest --preset local-release --output-on-failure

# Run detection on a sample image
.\build\release\coin_washer_cli.exe --input data\samples\Coin_Washer_3.jpg --config configs\default.yaml --output results\out.jpg
.\build\release\coin_washer_cli.exe --input data\samples\Coin_Washer_3.jpg --config configs\contour_svm.yaml --output results\out_svm.jpg

# Re-train SVM strictly on the dev split (4-scene LOSO CV + full dev refit)
.\build\release\coin_washer_train_svm_cli.exe --images data\raw --annotations data\ground_truth\annotations.csv --splits data\ground_truth\splits.csv --split dev --config configs\contour_svm.yaml --output-model configs\svm_model.yaml

# Evaluate on held-out test split (requires data/raw)
.\build\release\coin_washer_eval_cli.exe --images data\raw --annotations data\ground_truth\annotations.csv --splits data\ground_truth\splits.csv --split test --config configs\default.yaml --report results\test_hybrid_fft.md
.\build\release\coin_washer_eval_cli.exe --images data\raw --annotations data\ground_truth\annotations.csv --splits data\ground_truth\splits.csv --split test --config configs\contour_svm.yaml --report results\test_contour_svm.md

# Run 8-condition perturbation stress benchmark on held-out test split
.\build\release\coin_washer_stress_cli.exe --split test --report results\stress_test_benchmark.md
```
