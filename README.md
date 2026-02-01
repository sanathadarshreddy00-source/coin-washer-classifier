# Coin and Washer Classification System

Automatic classification system to distinguish between coins and washers using computer vision techniques. Implements a two-stage classification pipeline using geometric and texture analysis.

## 📋 Project Overview

This system uses:
- **Stage 1 (Geometric):** Detects washers by identifying inner circular holes
- **Stage 2 (FFT Texture):** Classifies remaining objects as coins based on high-frequency texture content

### Key Features
- Automatic circle detection using Hough Transform
- CLAHE preprocessing for contrast enhancement
- Nested circle removal algorithm
- FFT-based frequency domain texture analysis
- Visual detection results with color-coded overlays

## 🛠️ Technologies

- **MATLAB** (primary implementation)
  - Image Processing Toolbox
  - Computer Vision Toolbox
- **Python** (in development)
  - OpenCV
  - NumPy
  - SciPy
  - Matplotlib

## 📁 File Structure

```
├── classify_coins_washers.m    # Main MATLAB classification script
├── classify_coins_washers.py   # Python implementation (in progress)
├── detect_coins.m              # Coin detection utilities
├── detect_washers.m            # Washer detection utilities
├── Conversion_P.m              # Preprocessing utilities
└── README.md                   # This file
```

## 🚀 Quick Start

### MATLAB Version

1. **Requirements:**
   - MATLAB R2020a or newer
   - Image Processing Toolbox
   - Computer Vision Toolbox

2. **Run the classifier:**
   ```matlab
   % Open MATLAB and run
   classify_coins_washers
   ```

3. **Change input image:**
   - Edit line 14 in `classify_coins_washers.m`:
   ```matlab
   imgPath = 'your_image.jpg';  % Change to your image
   ```

### Python Version (In Development)

1. **Install dependencies:**
   ```bash
   pip install opencv-python numpy scipy matplotlib
   ```

2. **Run:**
   ```bash
   python classify_coins_washers.py
   ```

## 📊 How It Works

### Pipeline

```
Input Image
    ↓
Preprocessing (CLAHE + Canny Edge Detection)
    ↓
Circle Detection (Hough Transform)
    ↓
Remove Nested Circles
    ↓
STAGE 1: Washer Detection
│        └─ Search for inner circular holes
│           └─ Validate: centeredness & size ratio
    ↓
STAGE 2: Coin Classification (FFT)
│        └─ Extract ROI (80% of radius)
│        └─ 2D FFT → Power Spectrum
│        └─ Calculate high/low frequency ratio
│        └─ Threshold: ratio > 0.159 = Coin
    ↓
Output: Labeled Image with Detections
```

### Detection Parameters

**Hough Circle Transform:**
- Radius range: 48-149 pixels
- Sensitivity: 0.93
- Edge threshold: 0.17

**Washer Validation:**
- Inner hole radius: 15-45 pixels
- Center tolerance: <10% offset
- Size ratio: hole > 30% of outer radius

**Coin Classification:**
- High/Low frequency threshold: 0.159
- ROI: 80% of detected circle radius

## 📈 Example Results

**Input:** Mixed coins and washers on flat surface  
**Output:** 
- Yellow overlay = Detected coins
- Blue circles = Detected washers
- Detection count displayed on image

## ⚙️ Configuration

### Adjust Detection Sensitivity

In `classify_coins_washers.m`, modify:

```matlab
% Circle detection (line ~25)
[centers, radii] = imfindcircles(BW, [48 149], 'Sensitivity', 0.93, ...);

% Washer hole detection (line ~52)
minR = 15;  % Adjust minimum hole size
maxR = 45;  % Adjust maximum hole size

% Coin FFT threshold (line ~104)
threshold = 0.159;  % Lower = more coins detected
```

## 🐛 Troubleshooting

**No circles detected:**
- Increase Hough sensitivity (line ~25)
- Check image contrast (use CLAHE or adjust parameters)
- Verify circle size range matches your objects

**Wrong classifications:**
- Adjust FFT threshold (line ~104)
- Modify washer validation parameters (lines 52-60)
- Check image resolution (resize factor on line 12)

**Performance issues:**
- Reduce image size (change resize factor line 12)
- Narrow circle radius range
- Use smaller ROI percentage for FFT

## 👤 Author

Sanath Adarsh Reddy  

## 🙏 Acknowledgments

- MATLAB Image Processing examples
- Digital Signal Processing course materials
