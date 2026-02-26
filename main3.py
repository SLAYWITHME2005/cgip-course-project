# ==========================================================
# CGIP PROJECT: DOCUMENT IMAGE RECTIFICATION & ENHANCEMENT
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
    m = mse(original, processed)
    if m == 0:
        return 100
    return 20 * np.log10(255.0 / np.sqrt(m))

# ==========================================================
# PERSPECTIVE TRANSFORM (RECTIFICATION)
# ==========================================================

def four_point_transform(image, pts):
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]

    (tl, tr, br, bl) = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = int(max(widthA, widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = int(max(heightA, heightB))

    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))

    return warped

# ==========================================================
# DOCUMENT PROCESSING FUNCTION
# ==========================================================

def process_document(image_path, test_name):

    print("\n=================================================")
    print("Processing:", test_name)
    print("=================================================")

    image = cv2.imread(image_path)

    if image is None:
        print("❌ Could not load image")
        return None

    # -------------------------------
    # STEP 1: DOCUMENT DETECTION
    # -------------------------------
    gray0 = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray0, (5,5), 0)
    edges = cv2.Canny(blur, 75, 200)

    contours, _ = cv2.findContours(
        edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )

    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    doc_cnt = None
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            doc_cnt = approx
            break

    if doc_cnt is None:
        print("⚠ Document contour not found")
        return None

    # -------------------------------
    # STEP 2: RECTIFICATION
    # -------------------------------
    rectified = four_point_transform(image, doc_cnt.reshape(4,2))
    gray = cv2.cvtColor(rectified, cv2.COLOR_BGR2GRAY)

    # -------------------------------
    # STEP 3: FILTER COMPARISON
    # -------------------------------
    start = time.time()
    gaussian = cv2.GaussianBlur(gray, (5,5), 0)
    gaussian_time = time.time() - start

    start = time.time()
    median = cv2.medianBlur(gray, 5)
    median_time = time.time() - start

    # -------------------------------
    # STEP 4: CONTRAST ENHANCEMENT
    # -------------------------------
    equalized = cv2.equalizeHist(median)

    # -------------------------------
    # STEP 5: ADAPTIVE THRESHOLD
    # -------------------------------
    binary = cv2.adaptiveThreshold(
        equalized,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21,
        10
    )

    # -------------------------------
    # STEP 6: MORPHOLOGY CLEANUP
    # -------------------------------
    kernel = np.ones((3,3), np.uint8)
    final = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    # -------------------------------
    # PERFORMANCE METRICS
    # -------------------------------
    gaussian_psnr = psnr(gray, gaussian)
    median_psnr = psnr(gray, median)

    gaussian_mse = mse(gray, gaussian)
    median_mse = mse(gray, median)

    print("\n--- Performance Metrics ---")
    print("Gaussian Time :", gaussian_time)
    print("Median Time   :", median_time)
    print("Gaussian PSNR :", gaussian_psnr)
    print("Median PSNR   :", median_psnr)
    print("Gaussian MSE  :", gaussian_mse)
    print("Median MSE    :", median_mse)

    # -------------------------------
    # VISUALIZATION
    # -------------------------------
    plt.figure(figsize=(14,8))

    plt.subplot(2,3,1)
    plt.title("Original")
    plt.imshow(gray0, cmap='gray')
    plt.axis('off')

    plt.subplot(2,3,2)
    plt.title("Edges")
    plt.imshow(edges, cmap='gray')
    plt.axis('off')

    plt.subplot(2,3,3)
    plt.title("Rectified Document")
    plt.imshow(gray, cmap='gray')
    plt.axis('off')

    plt.subplot(2,3,4)
    plt.title("Gaussian Filter")
    plt.imshow(gaussian, cmap='gray')
    plt.axis('off')

    plt.subplot(2,3,5)
    plt.title("Median + Equalized")
    plt.imshow(equalized, cmap='gray')
    plt.axis('off')

    plt.subplot(2,3,6)
    plt.title("FINAL SCANNED OUTPUT")
    plt.imshow(final, cmap='gray')
    plt.axis('off')

    plt.tight_layout()
    plt.show()

    return {
        "gaussian_time": gaussian_time,
        "median_time": median_time,
        "gaussian_psnr": gaussian_psnr,
        "median_psnr": median_psnr
    }

# ==========================================================
# RUN TEST CASES
# ==========================================================

test_images = {
    "Test 1 - Noisy Image"      : "test1_noisy.jpg",
    "Test 2 - Low Contrast"    : "test2_lowcontrast.jpg",
    "Test 3 - Shadow Lighting" : "test3_shadow.jpg",
    "Test 4 - Reflection"      : "test4_reflection.jpg"
}

results = []

for name, path in test_images.items():
    if os.path.exists(path):
        r = process_document(path, name)
        if r:
            results.append(r)
    else:
        print("⚠ File not found:", path)

print("\n✅ DOCUMENT RECTIFICATION & ENHANCEMENT COMPLETED")