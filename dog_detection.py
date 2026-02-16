import cv2
import numpy as np
import os

def segment_thermal_animal(image_path, output_path='output_advanced.jpg'):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image at {image_path}")
        return

    height, width, _ = img.shape
    total_area = height * width

    # --- 1. PREPROCESSING & ADAPTIVE THRESHOLDING ---
    # Convert to Grayscale for Edge/Threshold logic (Intensity based)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Use Otsu's Thresholding to find the optimal separation between
    # cold background and warm foreground automatically.
    # Note: Thermal images are often inverted (Hot=Bright), so we use standard Binary.
    ret, otsu_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Hybrid Fallback: If Otsu is too conservative (detects < 5% of image),
    # use percentile-based thresholding for low-contrast images
    if np.sum(otsu_mask > 0) < (total_area * 0.05):
        threshold_val = np.percentile(blurred, 75)  # Use 75th percentile
        _, otsu_mask = cv2.threshold(blurred, threshold_val, 255, cv2.THRESH_BINARY)

    # --- 2. ROI MASKING (Remove UI Elements) ---
    # We still need this hard constraint because UI elements are "hot" (bright white text)
    roi_mask = np.ones((height, width), dtype=np.uint8) * 255
    roi_mask[:, :int(width * 0.15)] = 0  # Left Scale Bar
    roi_mask[height - int(height * 0.15):, width - int(width * 0.25):] = 0  # Logo
    masked_otsu = cv2.bitwise_and(otsu_mask, otsu_mask, mask=roi_mask)

    # --- 3. SEPARATION (WATERSHED ALGORITHM) ---
    # This is superior to simple erosion for separating touching objects (Human vs Dog).

    # A. Morphological operations to preserve thin features (tails, ears)
    kernel = np.ones((3, 3), np.uint8)
    # First: Close to fill internal holes (cold patches in warm body)
    closing = cv2.morphologyEx(masked_otsu, cv2.MORPH_CLOSE, kernel, iterations=2)
    # Then: Open to remove small noise while preserving thin features
    opening = cv2.morphologyEx(closing, cv2.MORPH_OPEN, kernel, iterations=1)

    # B. Sure Background area (Dilate)
    sure_bg = cv2.dilate(opening, kernel, iterations=3)

    # C. Sure Foreground area (Distance Transform)
    # Finds the "peaks" of the heat blobs (centers of objects)
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    # Reduced threshold from 0.5 to 0.3 for better sensitivity to smaller/distant objects
    _, sure_fg = cv2.threshold(dist_transform, 0.3 * dist_transform.max(), 255, 0)

    # D. Unknown Region (Border between objects)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    # E. Marker Labelling
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1  # Add 1 to background so it's not 0
    markers[unknown == 255] = 0  # Mark the unknown region as 0

    # F. Apply Watershed
    # This "floods" the image from the markers. The "dams" built at meeting points
    # become the boundaries between the human and the dog.
    markers = cv2.watershed(img, markers)

    # Create the final mask from Watershed boundaries (markers > 1 are objects)
    final_mask = np.zeros((height, width), dtype=np.uint8)
    final_mask[markers > 1] = 255

    # Halo Effect Fix: Dilate to capture cooler edges (tails, ears, extremities)
    # Thermal gradients cause edges to be cooler than core, so expand boundaries slightly
    kernel_refine = np.ones((5, 5), np.uint8)
    final_mask = cv2.dilate(final_mask, kernel_refine, iterations=1)

    # --- 4. ADVANCED CLASSIFICATION (HU MOMENTS & SOLIDITY) ---
    contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    result = img.copy()

    for cnt in contours:
        area = cv2.contourArea(cnt)
        # Reduced minimum from 0.02 to 0.01 to catch smaller/distant animals
        if area < (total_area * 0.01) or area > (total_area * 0.50):
            continue

        # Feature 1: Solidity (Organic vs Geometric)
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = float(area) / hull_area if hull_area > 0 else 0

        # Feature 2: Aspect Ratio
        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = float(w) / h

        # Feature 3: Hu Moments (Shape Invariance)
        # Calculates 7 invariant features. The 1st moment (phi1) relates to moment of inertia.
        moments = cv2.moments(cnt)
        hu = cv2.HuMoments(moments)
        # Log scale to make them readable
        # hu_log = -1 * np.sign(hu) * np.log10(np.abs(hu))

        # --- LOGIC ---
        color = (255, 0, 0)  # Blue (Unknown)
        label = "Object"

        # Logic A: High Solidity (Compact Block) -> Likely UI artifact or Box
        # Logic B: Low Aspect Ratio (Tall) -> Human
        # Logic C: "Organic" Solidity (0.7-0.9) + Wide -> Animal

        if aspect_ratio < 0.5:
            label = "Human (Tall)"
            color = (0, 0, 255)
        elif solidity > 0.92:
            label = "Static Object"
            color = (255, 255, 0)  # Cyan
        elif 0.5 < aspect_ratio < 2.0:
            label = "Animal"
            color = (0, 255, 0)
        else:
            label = "Background/Road"
            color = (0, 165, 255)  # Orange

        # --- 5. EXACT BOUNDARY REFINEMENT ---
        # Instead of just drawing the raw contour, we can approximate it slightly
        # to smooth out pixel jaggedness while keeping the shape.
        epsilon = 0.005 * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, epsilon, True)

        cv2.drawContours(result, [approx], -1, color, 2)
        cv2.rectangle(result, (x, y), (x + w, y + h), color, 1)
        cv2.putText(result, f"{label} (Sol:{solidity:.2f})", (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    cv2.imwrite(output_path, result)
    print(f"Advanced segmentation saved to {output_path}")



# Example usage:
# segment_thermal_animal('input/sample_image.jpg', 'output/result.jpg')

def process_dataset(input_folder, output_folder):
    # Create output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Get all jpg/png images
    files = [f for f in os.listdir(input_folder) if f.endswith(('.jpg', '.png'))]

    print(f"Found {len(files)} images. Starting batch process...")

    for filename in files:
        in_path = os.path.join(input_folder, filename)
        out_path = os.path.join(output_folder, "processed_" + filename)

        try:
            # Run your existing function
            segment_thermal_animal(in_path, out_path)
        except Exception as e:
            print(f"Failed on {filename}: {e}")

    print("Batch processing complete.")


# Example batch processing usage:
process_dataset('input/', 'output/')

