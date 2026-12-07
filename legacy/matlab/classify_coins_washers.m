%% CLASSIFY_COINS_WASHERS - Automatic Coin and Washer Classification
% 
% DESCRIPTION:
%   Two-stage classification using geometric (washer holes) and texture (FFT) analysis
%
% PIPELINE:
%   1. Preprocessing: Contrast Limited Adaptive Histogram Equilisation + Canny Edge Detection
%   2. Circle Detection: Hough Transform (outer circles only)
%   3. Remove Nested Circles
%   4. STAGE 1: Washer Detection (geometric - inner circle)
%   5. STAGE 2: Coin Detection (FFT frequency domain texture analysis)
%   Washers_1.jpg, Coins_1.jpg, Coin_Washer_1.jpg

close all; clear; clc;

%% Step 1: Load and Preprocess
fprintf('=== COIN & WASHER CLASSIFICATION ===\n\n');

imgPath = 'Coins_2.jpg';
%imgPath = 'Washers_3.jpg';
%imgPath = 'Coin_Washer_4.jpg';
I_original = imread(imgPath);
I_original = imresize(I_original, 0.5);
fprintf('Loaded: %s\n', imgPath);

I_gray = rgb2gray(I_original);
I_contrast = adapthisteq(I_gray, 'ClipLimit', 0.02, 'Distribution', 'rayleigh');
[BW, ~] = edge(I_contrast, 'canny', [0.05 0.2], 1.5);

%% Step 2: Detect All Outer Circles
fprintf('\nDetecting circles...\n');
[centers, radii, ~] = imfindcircles(BW, [48 149], 'Sensitivity', 0.93, ...
    'ObjectPolarity', 'bright', 'EdgeThreshold', 0.17);
fprintf('Found %d circles\n', length(radii));

%% Step 3: Remove Nested/Overlapping Circles
if length(radii) > 1
    [radii, sortIdx] = sort(radii, 'descend');
    centers = centers(sortIdx, :);
    keep = true(length(radii), 1);
    
    for i = 1:length(radii)-1
        if keep(i)
            for j = i+1:length(radii)
                if keep(j)
                    dist = norm(centers(i,:) - centers(j,:));
                    % Remove if nested or very close
                    if (dist + radii(j) < radii(i)) || (dist < radii(i) * 0.9)
                        keep(j) = false;
                    end
                end
            end
        end
    end
    
    centers = centers(keep, :);
    radii = radii(keep);
    fprintf('After removing nested: %d circles\n', length(radii));
end

%% Step 4: STAGE 1 - Detect Washers (Geometric)
fprintf('\n=== STAGE 1: WASHER DETECTION ===\n');
washerIndices = zeros(length(radii), 1); % Preallocate for speed
washerCount = 0;
[h, w] = size(I_gray);

for i = 1:length(radii)
    center = centers(i, :);
    radius = radii(i);
    
    % Create mask for this circle
    [X, Y] = meshgrid(1:w, 1:h);
    mask = sqrt((X - center(1)).^2 + (Y - center(2)).^2) <= radius;
    regionBW = BW & mask;
    
    % Search for inner circle (hole) using fixed pixel size
    minR = 15; % minimum expected washer hole radius in pixels
    maxR = 45; % maximum expected washer hole radius in pixels
    [centersInner, radiiInner, ~] = imfindcircles(regionBW, [minR maxR], ...
        'Sensitivity', 0.91, 'ObjectPolarity', 'bright', 'EdgeThreshold', 0.15);
    
    % Validate hole: stricter centeredness (<7% offset) and size (>30%)
    if ~isempty(centersInner)
        for j = 1:length(radiiInner)
            dist = norm(center - centersInner(j,:));
            if dist < radius * 0.1 && radiiInner(j) > radius * 0.3
                washerCount = washerCount + 1;
                washerIndices(washerCount) = i;
                fprintf('  Circle %d: WASHER (hole r=%.1f)\n', i, radiiInner(j));
                break;
            end
        end
    end
end

% Trim washerIndices to actual count
washerIndices = washerIndices(1:washerCount);
fprintf('Washers detected: %d\n', length(washerIndices));

%% Step 5: STAGE 2 - Detect Coins (FFT Texture)
fprintf('\n=== STAGE 2: COIN DETECTION (FFT) ===\n');
coinIndices = zeros(length(radii), 1); % Preallocate for speed
coinCount = 0;

for i = 1:length(radii)
    % Skip washers
    if ismember(i, washerIndices)
        continue;
    end
    center = centers(i, :);
    radius = radii(i);
    % Create mask (80% of radius)
    [X, Y] = meshgrid(1:w, 1:h);
    mask = sqrt((X - center(1)).^2 + (Y - center(2)).^2) <= (radius * 0.8);
    % Extract ROI
    props = regionprops(mask, 'BoundingBox');
    if isempty(props), continue; end
    bb = round(props(1).BoundingBox);
    bb(bb < 1) = 1;
    x1 = bb(1); y1 = bb(2); bw = bb(3); bh = bb(4);
    roi = I_contrast(y1:min(y1+bh-1,h), x1:min(x1+bw-1,w));
    roiMask = mask(y1:min(y1+bh-1,h), x1:min(x1+bw-1,w));
    roi(~roiMask) = 0;
    
    % FFT Analysis (Frequency Domain)
    try
        % Compute 2D FFT and power spectrum
        fftImg = fft2(double(roi));
        powerSpectrum = abs(fftshift(fftImg)).^2;
        
        % Define frequency regions
        [roiRows, roiCols] = size(powerSpectrum);
        centerY = roiRows / 2;
        centerX = roiCols / 2;
        [X, Y] = meshgrid(1:roiCols, 1:roiRows);
        distances = sqrt((X - centerX).^2 + (Y - centerY).^2);
        maxDist = min(roiRows, roiCols) / 2;
        
        % Exclude DC component (center) which dominates energy
        dcMask = distances < (maxDist * 0.1);
        powerSpectrum(dcMask) = 0;
        
        % Define low and high frequency regions
        lowFreqMask = distances < (maxDist * 0.4);
        highFreqMask = distances > (maxDist * 0.5);
        
        % Calculate energy in each region
        lowFreqEnergy = sum(powerSpectrum(lowFreqMask));
        highFreqEnergy = sum(powerSpectrum(highFreqMask));
        
        % Ratio: coins have MORE high-freq, smooth surfaces have MORE low-freq
        if lowFreqEnergy > 0
            highToLowRatio = highFreqEnergy / lowFreqEnergy;
        else
            highToLowRatio = 0;
        end
        
        % Decision: Coins have higher high-to-low frequency ratio
        threshold = 0.159; % Adjust based on testing
        isCoin = highToLowRatio > threshold;
        
        if isCoin
            coinCount = coinCount + 1;
            coinIndices(coinCount) = i;
            fprintf('  Circle %d: COIN (H/L ratio=%.3f)\n', i, highToLowRatio);
        else
            fprintf('  Circle %d: REJECTED (H/L ratio=%.3f, low texture)\n', i, highToLowRatio);
        end
    catch
        fprintf('  Circle %d: FFT FAILED\n', i);
    end
end


% Trim coinIndices to actual count
coinIndices = coinIndices(1:coinCount);
fprintf('\n=== RESULTS ===\n');
fprintf('Coins: %d | Washers: %d\n', length(coinIndices), length(washerIndices));

%% Step 6: Visualization (Separate Figures)

% -------- Figure 1: Original Image --------
figure('Name', 'Original Image', 'Position', [100 100 900 700]);
imshow(I_original);
title('Original Image');

% -------- Figure 2: Canny Edges --------
figure('Name', 'Canny Edges', 'Position', [120 120 900 700]);
imshow(~BW);
title('Canny Edge Map');

% -------- Figure 3: Detection Result --------
figure('Name', 'Detection Result', 'Position', [140 140 900 700]);
imshow(I_original);
title(sprintf('Detected: %d Coins, %d Washers', ...
    length(coinIndices), length(washerIndices)));
hold on;

% Draw coins (Yellow filled)
for i = 1:length(coinIndices)
    idx = coinIndices(i);
    theta = linspace(0, 2*pi, 100);
    x = centers(idx,1) + radii(idx) * cos(theta);
    y = centers(idx,2) + radii(idx) * sin(theta);
    fill(x, y, [1 0.8 0], ...
        'FaceAlpha', 0.3, ...
        'EdgeColor', [1 0.7 0.2], ...
        'LineWidth', 2.5);
end

% Draw washers (Blue outer circle)
for i = 1:length(washerIndices)
    idx = washerIndices(i);
    viscircles(centers(idx,:), radii(idx), ...
        'Color', 'b', 'LineWidth', 1.5);
end

hold off;