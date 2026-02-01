%% DETECT_COINS - Coin detection using traditional image processing
% This program detects coins by analyzing texture/writings on the surface
% Pipeline: Contrast Enhancement -> LoG Sharpening -> Sobel Edge Detection -> 
%           Otsu Binarization -> Hough Circle Transform -> Texture Analysis

close all; clear; clc;

%% Step 1: Load and Convert Image
fprintf('=== COIN DETECTION PROGRAM ===\n\n');

% Load image
imgPath = 'Coin_Washer_3.jpg';
I_original = imread(imgPath);
% Resize image to 50% for better detection (like professor's code)
I_original = imresize(I_original, 0.5);
fprintf('Loaded: %s (resized to 50%%)\n', imgPath);
fprintf('Image size: %d x %d x %d\n', size(I_original, 1), size(I_original, 2), size(I_original, 3));

% Convert to grayscale
if ndims(I_original) == 3
    I_gray = rgb2gray(I_original);
else
    I_gray = I_original;
end
fprintf('Converted to grayscale\n');

%% Step 2: Contrast Enhancement
I_contrast = adapthisteq(I_gray, 'ClipLimit', 0.02, 'Distribution', 'rayleigh');

%% Step 3: LoG (Laplacian of Gaussian) Sharpening
% Create LoG mask/kernel
sigma = 2;
LoG_mask = fspecial('log', [9 9], sigma);

% Apply LoG filter using convolution with the mask
LoG_response = imfilter(double(I_contrast), LoG_mask, 'replicate');

% Sharpen by subtracting LoG response (since LoG is a second derivative)
I_sharpened = I_contrast - uint8(LoG_response * 0.5);

%% Step 5: Canny Edge Detection
% Use Canny edge detection on the smoothed contrast-enhanced image
thresh = [0.05 0.2];
sigma = 1.5;
[BW, ~] = edge(I_contrast, 'canny', thresh, sigma);

%% Step 5: Visualization of Processing Pipeline
figure('Name', 'Image Processing Pipeline', 'Position', [100 100 1200 600]);

subplot(2,2,1); imshow(I_original); title('Original');
subplot(2,2,2); imshow(I_contrast); title('Contrast Enhanced');
subplot(2,2,3); imshow(I_sharpened); title('Sharpened (for detection)');
subplot(2,2,4); imshow(~BW); title('Canny Edges');

%% Step 6: Circle Detection - Single Wide Range Approach
[h, w] = size(I_sharpened);

% Use ONE wide radius range - focus on OUTER circles only (not washer holes)
% Increased minRadius to avoid detecting washer holes as separate circles
minRadius = 50;   % Skip small inner holes, detect only outer boundaries
maxRadius = 200;   % Largest expected coin

fprintf('Detecting circles with radius: %d-%d pixels\n', minRadius, maxRadius);

% Single detection with high sensitivity
[centers, radii, metric] = imfindcircles(BW, [minRadius maxRadius], ...
    'Sensitivity', 0.95, 'ObjectPolarity', 'bright', 'EdgeThreshold', 0.1);

% Assign coin types based on detected radius for coloring
coin_types = ones(size(centers, 1), 1);
if ~isempty(radii)
    coin_types(radii >= 50) = 1;  % Blue - Large
    coin_types(radii >= 42 & radii < 50) = 2;  % Red - Medium-large
    coin_types(radii >= 35 & radii < 42) = 3;  % Green - Medium
    coin_types(radii < 35) = 4;  % Yellow - Small
end

% Very aggressive overlap removal
if ~isempty(centers) && length(centers) > 1
    % Sort by metric strength (strongest first)
    [metric, sortIdx] = sort(metric, 'descend');
    centers = centers(sortIdx, :);
    radii = radii(sortIdx);
    coin_types = coin_types(sortIdx);
    
    % Remove overlaps - coins cannot be closer than their diameters
    keep = true(size(centers, 1), 1);
    for i = 1:size(centers, 1)-1
        if keep(i)
            for j = i+1:size(centers, 1)
                if keep(j)
                    dist = sqrt(sum((centers(i,:) - centers(j,:)).^2));
                    % Very strict: remove if distance < sum of radii (any overlap at all)
                    if dist < (radii(i) + radii(j))
                        keep(j) = false;
                    end
                end
            end
        end
    end
    
    centers = centers(keep, :);
    radii = radii(keep);
    metric = metric(keep);
    coin_types = coin_types(keep);
end

numCircles = length(radii);

%% Step 7: Two-Stage Classification: Washers First, Then Texture-Based Coin Detection
fprintf('\n=== STAGE 1: WASHER DETECTION (Inner Circle Method) ===\n');

% Arrays to track washers and potential coins
washerIndices = [];  % Indices of circles identified as washers

for i = 1:numCircles
    center = centers(i, :);
    radius = radii(i);
    
    % Create circular mask for this object
    [h, w] = size(I_gray);
    [X, Y] = meshgrid(1:w, 1:h);
    circleMask = sqrt((X - center(1)).^2 + (Y - center(2)).^2) <= radius;
    
    % Extract edge pixels within this circle only
    regionBW = BW & circleMask;
    
    % Search for inner circle (washer hole) within this region
    minRadiusInner = round(radius * 0.3);  % Hole at least 30% of outer radius
    maxRadiusInner = round(radius * 0.6);  % But not more than 60%
    
    % Detect inner circles with high sensitivity
    [centersInner, radiiInner, ~] = imfindcircles(regionBW, [minRadiusInner maxRadiusInner], ...
        'Sensitivity', 0.92, 'ObjectPolarity', 'bright', 'EdgeThreshold', 0.12);
    
    % Validate if detected inner circle is a genuine washer hole
    hasHole = false;
    
    if ~isempty(centersInner)
        % Check each detected inner circle
        for j = 1:size(centersInner, 1)
            % Distance between outer and inner circle centers
            dist = sqrt(sum((center - centersInner(j, :)).^2));
            
            % VALIDATION CRITERIA (from classify_coins_washers.m):
            % 1. Centers almost perfectly aligned (< 9% of radius)
            % 2. Hole reasonably sized (> 25% of outer radius)
            if dist < radius * 0.09 && radiiInner(j) > radius * 0.25
                hasHole = true;
                fprintf('  Circle %d: WASHER (inner hole detected, radius=%.1f)\n', i, radiiInner(j));
                break;
            end
        end
    end
    
    if hasHole
        washerIndices = [washerIndices; i];
    end
end

fprintf('Stage 1 Complete: %d washers detected\n', length(washerIndices));

%% Step 8: GLCM Texture Analysis on Non-Washer Objects Only
fprintf('\n=== STAGE 2: TEXTURE-BASED COIN DETECTION (GLCM) ===\n');

verified_coins = [];
coin_diameters = [];

for i = 1:numCircles
    % Skip if already identified as washer in Stage 1
    if ismember(i, washerIndices)
        fprintf('  Circle %d: Skipped (washer from Stage 1)\n', i);
        continue;
    end
    
    center = centers(i, :);
    radius = radii(i);
    
    % Create masks: inner region (80% radius) and center region (30% radius)
    [h, w] = size(I_gray);
    [X, Y] = meshgrid(1:w, 1:h);
    innerMask = sqrt((X - center(1)).^2 + (Y - center(2)).^2) <= (radius * 0.8);
    centerMask = sqrt((X - center(1)).^2 + (Y - center(2)).^2) <= (radius * 0.3);
    
    % Extract ROI for analysis
    props = regionprops(innerMask, 'BoundingBox');
    if isempty(props)
        continue;
    end
    
    bb = round(props(1).BoundingBox);
    bb(bb < 1) = 1;
    x1 = bb(1); y1 = bb(2); bbw = bb(3); bbh = bb(4);
    roi = I_sharpened(y1:min(y1+bbh-1,h), x1:min(x1+bbw-1,w));
    roiMask = innerMask(y1:min(y1+bbh-1,h), x1:min(x1+bbw-1,w));
    
    % Apply mask to ROI
    maskedROI = roi;
    maskedROI(~roiMask) = 0;
    
    %% TECHNIQUE 1: GLCM (Gray-Level Co-occurrence Matrix)
    % Analyzes spatial pixel relationships - most discriminative for texture
    try
        % Use 8 gray levels for speed and robustness
        NumLevels = 8;
        % Compute GLCM at multiple offsets (0°, 45°, 90°, 135°)
        offsets = [0 1; -1 1; -1 0; -1 -1];
        glcm = graycomatrix(maskedROI, 'NumLevels', NumLevels, 'Offset', offsets, 'Symmetric', true);
        
        % Extract GLCM properties
        stats = graycoprops(glcm, {'Contrast', 'Correlation', 'Energy', 'Homogeneity'});
        
        % Average across all orientations
        glcmContrast = mean(stats.Contrast);         % High for coins (varied texture)
        glcmCorrelation = mean(stats.Correlation);   % Pattern correlation
        glcmEnergy = mean(stats.Energy);             % Low for coins (non-uniform)
        glcmHomogeneity = mean(stats.Homogeneity);   % Low for coins (heterogeneous)
    catch
        glcmContrast = 0;
        glcmCorrelation = 0;
        glcmEnergy = 1;
        glcmHomogeneity = 1;
    end
    
    %% TECHNIQUE 2: Enhanced Hole Detection with Texture Validation
    % Condition 1: No hole in center (washer detection)
    % Condition 2: Texture must be present in center (not just plain)
    
    if sum(centerMask(:)) > 0 && sum(innerMask(:) & ~centerMask(:)) > 0
        % Check center darkness (hole detection)
        centerIntensity = mean(double(I_gray(centerMask)));
        outerRing = innerMask & ~centerMask;
        outerIntensity = mean(double(I_gray(outerRing)));
        intensityRatio = centerIntensity / (outerIntensity + 1);
        hasHole = (intensityRatio < 0.65);  % Center significantly darker = hole
        
        % Check center texture presence (coins have texture everywhere)
        centerPixels = I_sharpened(centerMask);
        centerStd = std(double(centerPixels));
        centerEntropy = entropy(centerPixels);
        hasTexture = (centerStd > 5) && (centerEntropy > 3.0);  % Texture in center
    else
        hasHole = false;
        hasTexture = true;
        intensityRatio = 1;
        centerStd = 0;
        centerEntropy = 0;
    end
    
    %% GLCM-Based Decision System
    % Use GLCM features as primary discriminators
    
    % GLCM Texture Score (normalized)
    % Coins: High contrast, Low energy, Low homogeneity
    glcmScore = 0;
    glcmScore = glcmScore + min(glcmContrast / 2.0, 1) * 3.0;     % Weight: 3.0 (most important)
    glcmScore = glcmScore + (1 - min(glcmEnergy, 1)) * 2.5;       % Weight: 2.5 (inverse)
    glcmScore = glcmScore + (1 - min(glcmHomogeneity, 1)) * 2.0; % Weight: 2.0 (inverse)
    glcmScore = glcmScore / 7.5;  % Normalize to [0,1]
    
    %% Multi-Criteria Decision
    % Criterion 1: Strong GLCM texture signature
    criterion1 = glcmScore > 0.25;
    
    % Criterion 2: High GLCM contrast (textured surface)
    criterion2 = glcmContrast > 0.3;
    
    % Criterion 3: Low GLCM energy (non-uniform texture)
    criterion3 = glcmEnergy < 0.5;
    
    % Final Decision Logic:
    % COIN if: Strong GLCM texture score OR High contrast with low energy
    isCoin = criterion1 || (criterion2 && criterion3);
    
    if isCoin
        verified_coins = [verified_coins; i];
        coin_diameters = [coin_diameters; 2 * radius];
        fprintf('  Circle %d: COIN | GLCM[score=%.3f contrast=%.2f energy=%.3f]\n', ...
                i, glcmScore, glcmContrast, glcmEnergy);
    else
        fprintf('  Circle %d: REJECTED | GLCM[score=%.3f contrast=%.2f]\n', ...
                i, glcmScore, glcmContrast);
    end
end

numVerifiedCoins = length(verified_coins);

fprintf('\n=== FINAL RESULTS ===\n');
fprintf('Washers detected (Stage 1): %d\n', length(washerIndices));
fprintf('Coins detected (Stage 2): %d\n', numVerifiedCoins);
fprintf('Total classified: %d out of %d circles\n', numVerifiedCoins + length(washerIndices), numCircles);

%% Step 8: Final Visualization
figure('Name', 'Coin Detection Results', 'Position', [200 100 1400 500]);

subplot(1,3,1); imshow(I_original); title('Original');
subplot(1,3,2); imshow(~BW); title('Canny Edges');
subplot(1,3,3); imshow(I_original); 
title(sprintf('Detected: %d Coins', numVerifiedCoins));
hold on;

if numVerifiedCoins > 0
    % Color-code circles by size range
    colors = {'b', 'r', 'g', 'y'};
    for i = 1:numVerifiedCoins
        coinIdx = verified_coins(i);
        coinType = coin_types(coinIdx);
        viscircles(centers(coinIdx,:), radii(coinIdx), 'Color', colors{coinType}, 'LineWidth', 2);
    end
end
hold off;
