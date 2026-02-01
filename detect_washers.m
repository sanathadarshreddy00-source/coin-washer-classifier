%% DETECT_WASHERS - Accurate Washer Detection Using Region-Based Analysis
% 
% DESCRIPTION:
%   Detects washers in an image using traditional image processing.
%   Washers are ring-shaped objects with a centered hole, distinct from
%   solid coins.
%
% PIPELINE:
%   1. Contrast Enhancement (Adaptive Histogram Equalization)
%   2. Edge Detection (Canny)
%   3. Outer Circle Detection (Hough Transform)
%   4. Region-based Inner Circle Detection
%   5. Strict Validation with centering criteria
%
% KEY FEATURE:
%   Uses region-specific analysis - each outer circle is analyzed
%   individually for the presence of a well-centered hole, ensuring
%   only genuine washers are detected.

close all; clear; clc;

%% Step 1: Load and Convert Image
fprintf('=== WASHER DETECTION PROGRAM ===\n\n');

% Load image
imgPath = 'Coin_Washer_3.jpg';  % Change to your washer image filename
I_original = imread(imgPath);

% Resize image to 50% for better detection performance
I_original = imresize(I_original, 0.5);
fprintf('Loaded: %s (resized to 50%%)\n', imgPath);
fprintf('Image size: %d x %d x %d\n', size(I_original, 1), size(I_original, 2), size(I_original, 3));

% Convert to grayscale if needed
if ndims(I_original) == 3
    I_gray = rgb2gray(I_original);
else
    I_gray = I_original;
end
fprintf('Converted to grayscale\n');

%% Step 2: Contrast Enhancement
% Apply Adaptive Histogram Equalization to enhance edge visibility
I_contrast = adapthisteq(I_gray, 'ClipLimit', 0.02, 'Distribution', 'rayleigh');

%% Step 3: Canny Edge Detection
% Detect edges in the contrast-enhanced image
thresh = [0.05 0.2];  % Low and high thresholds for hysteresis
sigma = 1.5;          % Gaussian filter standard deviation
[BW, ~] = edge(I_contrast, 'canny', thresh, sigma);

%% Step 4: Detect All Outer Circles (Potential Washers)
fprintf('\nDetecting outer circular objects...\n');
% Set radius range for outer circles (adjust based on your image scale)
minRadiusOuter = 55;   % Minimum outer radius in pixels
maxRadiusOuter = 150;  % Maximum outer radius in pixels

% Hough Circle Transform to detect all circular objects
[centersOuter, radiiOuter, metricOuter] = imfindcircles(BW, [minRadiusOuter maxRadiusOuter], ...
    'Sensitivity', 0.93, 'ObjectPolarity', 'bright', 'EdgeThreshold', 0.15);

fprintf('Found %d outer circles\n', length(radiiOuter));

%% Step 5: Validate Each Circle as a Washer
% APPROACH: For each detected outer circle, create a region mask and
% search for inner circles ONLY within that region. This prevents false
% matches and ensures accurate detection.
fprintf('\nValidating washers with strict centering criteria...\n');

% Storage array: [outerIndex, innerCenterX, innerCenterY, innerRadius]
washers = [];

if ~isempty(centersOuter)
    for i = 1:size(centersOuter, 1)
        outerCenter = centersOuter(i, :);
        outerRadius = radiiOuter(i);
        
        % Create a circular mask for this specific object
        [h, w] = size(I_gray);
        [X, Y] = meshgrid(1:w, 1:h);
        % Calculate distance from every pixel to the circle center
        circleMask = sqrt((X - outerCenter(1)).^2 + (Y - outerCenter(2)).^2) <= outerRadius;
        
        % Extract only the edge pixels inside this circle
        regionBW = BW & circleMask;
        
        % Search for inner circle (washer hole) within this region only
        minRadiusInner = round(outerRadius * 0.2);  % Hole should be at least 20% of outer radius
        maxRadiusInner = round(outerRadius * 0.75); % But not more than 75% of outer radius
        
        % Detect inner circles with high sensitivity
        [centersInner, radiiInner, ~] = imfindcircles(regionBW, [minRadiusInner maxRadiusInner], ...
            'Sensitivity', 0.92, 'ObjectPolarity', 'bright', 'EdgeThreshold', 0.12);
        
        % Validate if detected inner circle is a genuine washer hole
        hasHole = false;
        innerIdx = -1;
        
        if ~isempty(centersInner)
            % Check each detected inner circle
            for j = 1:size(centersInner, 1)
                % Calculate distance between outer and inner circle centers
                dist = sqrt(sum((outerCenter - centersInner(j, :)).^2));
                
                % VALIDATION CRITERIA:
                % 1. Centers must be almost perfectly aligned (< 10% of radius)
                %    This ensures only genuine washers with centered holes are detected
                % 2. Hole must be reasonably sized (> 25% of outer radius)
                if dist < outerRadius * 0.1 && radiiInner(j) > outerRadius * 0.25
                    hasHole = true;
                    innerIdx = j;
                    break;  % Take the first valid hole found
                end
            end
        end
        
        % Add to washers list if valid hole was found
        if hasHole && innerIdx > 0
            washers = [washers; i, centersInner(innerIdx, :), radiiInner(innerIdx)]; %#ok<AGROW>
        end
    end
end

numWashers = size(washers, 1);
fprintf('\n=== DETECTED %d WASHERS ===\n', numWashers);

%% Step 6: Visualization
figure('Name', 'Washer Detection Results', 'Position', [100 100 1400 500]);

% Display original image
subplot(1,3,1); imshow(I_original); title('Original Image');

% Display edge detection result
subplot(1,3,2); imshow(~BW); title('Canny Edges');

% Display detection results
subplot(1,3,3); imshow(I_original); 
title(sprintf('Detected: %d Washers', numWashers));
hold on;

% Visualize detected washers with blue outer circle and red inner hole
if numWashers > 0
    for i = 1:numWashers
        outerIdx = washers(i, 1);
        innerCenter = washers(i, 2:3);
        innerRadius = washers(i, 4);
        
        % Draw blue circle for outer boundary
        viscircles(centersOuter(outerIdx,:), radiiOuter(outerIdx), ...
            'Color', 'b', 'LineWidth', 2);
        
        % Draw red circle for inner hole
        viscircles(innerCenter, innerRadius, ...
            'Color', 'r', 'LineWidth', 2);
        
        % Mark center with green plus sign
        plot(centersOuter(outerIdx,1), centersOuter(outerIdx,2), ...
            'g+', 'MarkerSize', 10, 'LineWidth', 2);
    end
end
hold off;

fprintf('\n=== Program Complete ===\n');
