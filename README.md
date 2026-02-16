# Thermal Animal Boundary Detection

A computer vision solution for detecting and extracting exact boundaries of animals in thermal infrared images using classical OpenCV techniques (no machine learning or deep learning).

## Overview

This project implements advanced image processing algorithms to:
- Detect animals in thermal camera images
- Extract precise boundaries including thin features (tails, ears, extremities)
- Separate multiple touching objects (humans and animals)
- Classify detected objects based on shape features

## Features

### Core Capabilities
- **Adaptive Thresholding**: Hybrid Otsu + percentile-based thresholding for varying contrast conditions
- **Watershed Segmentation**: Separates touching/overlapping warm objects
- **Halo Effect Compensation**: Captures cooler thermal gradient edges
- **Morphological Tuning**: Preserves thin features while removing noise
- **Multi-class Classification**: Distinguishes animals, humans, and static objects

### Technical Highlights
- ✅ No machine learning required
- ✅ Handles low-contrast thermal images
- ✅ ROI masking to remove UI elements
- ✅ Shape-based classification using solidity and aspect ratio metrics
- ✅ Batch processing support

## Requirements

```bash
pip install -r requirements.txt
```

**Dependencies:**
- Python 3.7+
- OpenCV (opencv-python >= 4.5.0)
- NumPy (>= 1.19.0)

## Installation

```bash
# Clone or download the project
cd thermal-animal-detection

# Install dependencies
pip install opencv-python numpy
```

## Usage

### Single Image Processing

```python
from dog_detection import segment_thermal_animal

# Process a single thermal image
segment_thermal_animal('input/thermal_image.jpg', 'output/result.jpg')
```

### Batch Processing

```python
from dog_detection import process_dataset

# Process all images in a folder
process_dataset('input_folder/', 'output_folder/')
```

### Directory Structure

```
project/
├── dog_detection.py          # Main detection script
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── input/                    # Place your thermal images here
└── output/                   # Processed results will be saved here
```

## Algorithm Pipeline

### 1. Preprocessing & Adaptive Thresholding
- Convert to grayscale
- Gaussian blur (5×5 kernel) to reduce noise
- **Otsu's automatic thresholding**
- **Fallback**: Percentile-based threshold if Otsu detects <5% of image

### 2. ROI Masking
- Removes thermal camera UI elements:
  - Left scale bar (15% of width)
  - Bottom-right logo (15% height × 25% width)

### 3. Morphological Operations
- **Closing**: Fills internal cold patches in warm bodies (2 iterations)
- **Opening**: Removes small noise while preserving thin features (1 iteration)

### 4. Watershed Segmentation
- Distance transform to find object centers
- Marker-based watershed algorithm
- Separates touching humans and animals

### 5. Halo Effect Fix
- Dilates final mask with 5×5 kernel
- Captures cooler thermal edges (tails, ears, extremities)

### 6. Classification & Boundary Extraction
- **Shape Features**:
  - Solidity = Area / Convex Hull Area
  - Aspect Ratio = Width / Height
  - Hu Moments (7 invariant features)

- **Classification Rules**:
  - `aspect_ratio < 0.5` → Human (Tall) - Red
  - `solidity > 0.92` → Static Object - Cyan
  - `0.5 ≤ aspect_ratio ≤ 2.0` → Animal - Green
  - `else` → Background/Road - Orange

### 7. Boundary Refinement
- Contour approximation (ε = 0.005 × perimeter)
- Smooths pixel jaggedness while maintaining shape accuracy

## Parameters

Key parameters can be adjusted in `dog_detection.py`:

```python
# Thresholding
percentile_threshold = 75  # Line 27

# ROI Masking
left_margin = 0.15   # 15% of width (Line 33)
bottom_margin = 0.15 # 15% of height (Line 34)
right_margin = 0.25  # 25% of width (Line 34)

# Morphological kernels
kernel_size = (3, 3)       # Lines 41
refine_kernel = (5, 5)     # Line 76

# Watershed sensitivity
distance_threshold = 0.3   # Line 54 (0.3 × max distance)

# Area filters
min_area = 0.01  # 1% of total image area (Line 87)
max_area = 0.50  # 50% of total image area (Line 87)

# Classification thresholds
human_aspect_ratio = 0.5   # Line 114
object_solidity = 0.92     # Line 117
animal_aspect_min = 0.5    # Line 120
animal_aspect_max = 2.0    # Line 120

# Contour smoothing
epsilon_factor = 0.005     # Line 130
```

## Output

Each processed image includes:
- **Green contours**: Animals
- **Red contours**: Humans (tall objects)
- **Cyan contours**: Static objects
- **Orange contours**: Background/road
- **Bounding boxes**: Around each detected object
- **Labels**: Classification + solidity metric

Example output label: `Animal (Sol:0.72)`


## Example Results

### Input
Thermal image with dog and person (warm signatures on cool background)

### Output
- Precise boundaries around dog body including tail
- Separate detection for person
- Solidity metrics displayed for each object


## Technical Details

### Why Watershed?
- Superior to simple erosion/dilation for separating touching objects
- Creates precise boundaries at object interfaces
- Marker-based approach prevents over-segmentation

### Why Hybrid Thresholding?
- Otsu fails on low-contrast thermal images
- Percentile-based fallback ensures detection in challenging conditions
- Adaptive approach handles varying thermal signatures

### Why Morphological Close→Open?
- **Close first**: Fills internal holes from cold fur patches
- **Open second**: Removes external noise
- Preserves thin features better than Open→Close sequence

