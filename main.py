# ==========================================================
# CGIP PROJECT: DOCUMENT IMAGE ENHANCEMENT
# ==========================================================

import cv2
import numpy as np
import matplotlib.pyplot as plt
import time
import os

# ==========================================================
# PERFORMANCE METRICS
# ==========================================================

def mse(original, processed):
    return np.mean((original - processed) ** 2)

def psnr(original, processed):
    mse_value = mse(original, processed)
    if mse_value == 0:
        return 100
    return 20 * np.log10(255.0 / np.sqrt(mse_value))

# ==========================================================
# PROCESSING FUNCTION
# ==========================================================

def process_document(image_path, test_name):

    print("\n=================================================")
    print("Processing:", test_name)
    print("=================================================")

    image = cv2.imread(image_path)

    if image is None:
        print("❌ Error: Could not load", image_path)
        return None

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # -------------------------
    # Gaussian Filter
    # -------------------------
    start = time.time()
    gaussian = cv2.GaussianBlur(gray, (5,5), 0)
    gaussian_time = time.time() - start

    # -------------------------
    # Median Filter
    # -------------------------
    start = time.time()
    median = cv2.medianBlur(gray, 5)
    median_time = time.time() - start

    # -------------------------
    # Histogram Equalization
    # -------------------------
    equalized = cv2.equalizeHist(gray)

    # -------------------------
    # Adaptive Threshold
    # -------------------------
    adaptive = cv2.adaptiveThreshold(
        equalized,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    # -------------------------
    # PERFORMANCE ANALYSIS
    # -------------------------
    gaussian_psnr = psnr(gray, gaussian)
    median_psnr = psnr(gray, median)

    gaussian_mse = mse(gray, gaussian)
    median_mse = mse(gray, median)

    print("\n--- Performance Results ---")
    print("Gaussian Time :", gaussian_time)
    print("Median Time   :", median_time)

    print("Gaussian PSNR :", gaussian_psnr)
    print("Median PSNR   :", median_psnr)

    print("Gaussian MSE  :", gaussian_mse)
    print("Median MSE    :", median_mse)

    # -------------------------
    # VISUALIZATION
    # -------------------------
    plt.figure(figsize=(12,8))

    plt.subplot(2,3,1)
    plt.title("Original")
    plt.imshow(gray, cmap='gray')

    plt.subplot(2,3,2)
    plt.title("Gaussian")
    plt.imshow(gaussian, cmap='gray')

    plt.subplot(2,3,3)
    plt.title("Median")
    plt.imshow(median, cmap='gray')

    plt.subplot(2,3,4)
    plt.title("Histogram Equalized")
    plt.imshow(equalized, cmap='gray')

    plt.subplot(2,3,5)
    plt.title("Adaptive Threshold")
    plt.imshow(adaptive, cmap='gray')

    plt.tight_layout()
    plt.show()

    return {
        "gaussian_time": gaussian_time,
        "median_time": median_time,
        "gaussian_psnr": gaussian_psnr,
        "median_psnr": median_psnr
    }

# ==========================================================
# RUN ALL TEST CASES
# ==========================================================

test_images = {
    "Test 1 - Noisy Image"        : "test1_noisy.jpg",
    "Test 2 - Low Contrast"       : "test2_lowcontrast.jpg",
    "Test 3 - Shadow Lighting"    : "test3_shadow.jpg",
    "Test 4 - Reflection/Glare"   : "test4_reflection.jpg"
}

results = []

for name, path in test_images.items():
    if os.path.exists(path):
        result = process_document(path, name)
        if result:
            results.append(result)
    else:
        print(f"⚠ File not found: {path}")

# ==========================================================
# GRAPH COMPARISON (ALL TEST CASES)
# ==========================================================

if len(results) > 0:

    gaussian_times = [r["gaussian_time"] for r in results]
    median_times = [r["median_time"] for r in results]

    gaussian_psnr = [r["gaussian_psnr"] for r in results]
    median_psnr = [r["median_psnr"] for r in results]

    x = np.arange(len(results))

    plt.figure(figsize=(10,5))

    # Time comparison
    plt.subplot(1,2,1)
    plt.bar(x - 0.2, gaussian_times, 0.4, label="Gaussian")
    plt.bar(x + 0.2, median_times, 0.4, label="Median")
    plt.title("Processing Time Comparison")
    plt.legend()

    # PSNR comparison
    plt.subplot(1,2,2)
    plt.bar(x - 0.2, gaussian_psnr, 0.4, label="Gaussian")
    plt.bar(x + 0.2, median_psnr, 0.4, label="Median")
    plt.title("PSNR Comparison")
    plt.legend()

    plt.tight_layout()
    plt.show()

print("\n✅ PROJECT EXECUTION COMPLETED")