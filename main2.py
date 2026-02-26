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
    if mse_value == 0: return 100
    return 20 * np.log10(255.0 / np.sqrt(mse_value))

# ==========================================================
# UPDATED PROCESSING FUNCTION
# ==========================================================
def process_document(image_path, test_name):
    print(f"\n{'='*50}\nProcessing: {test_name}\n{'='*50}")

    image = cv2.imread(image_path)
    if image is None:
        print("❌ Error: Could not load", image_path)
        return None

    # 1️⃣ Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 2️⃣ Gaussian vs Median (Timing)
    start = time.time()
    gaussian = cv2.GaussianBlur(gray, (5,5), 0)
    gaussian_time = time.time() - start

    start = time.time()
    # Using a 7x7 Median Blur for heavy noise (pepper noise)
    median = cv2.medianBlur(gray, 7) 
    median_time = time.time() - start

    # 3️⃣ UNIVERSAL RECTIFICATION LOGIC (Shadows/Reflections/Contrast)
    # We estimate the background lighting to "cancel out" noise and shadows
    kernel = np.ones((21,21), np.uint8)
    # Dilation removes text, leaving only the "dirty" background map
    bg_map = cv2.dilate(median, kernel)
    bg_map = cv2.GaussianBlur(bg_map, (21,21), 0)

    # Division normalizes the light (Turns gray background to pure white)
    normalized = cv2.divide(median, bg_map, scale=255)

    # 4️⃣ Adaptive Threshold (Final Clean Binarization)
    # High 'C' value (20) forces the background to remain white
    final_output = cv2.adaptiveThreshold(
        normalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 31, 20
    )

    # 5️⃣ Final Morphological Clean
    clean_kernel = np.ones((2,2), np.uint8)
    final_output = cv2.morphologyEx(final_output, cv2.MORPH_OPEN, clean_kernel)

    # Metrics
    g_psnr, m_psnr = psnr(gray, gaussian), psnr(gray, median)
    print(f"Median Time: {median_time:.4f}s | Median PSNR: {m_psnr:.2f}")

    # Visualization
    plt.figure(figsize=(15, 10))
    titles = ["Original", "Denoised (Median)", "Background Map", "Final Rectified"]
    imgs = [gray, median, bg_map, final_output]
    
    for i in range(4):
        plt.subplot(1, 4, i+1)
        plt.title(titles[i])
        plt.imshow(imgs[i], cmap='gray')
        plt.axis('off')
    plt.tight_layout()
    plt.show()

    return {"gaussian_time": gaussian_time, "median_time": median_time,
            "gaussian_psnr": g_psnr, "median_psnr": m_psnr}

# ==========================================================
# RUN TEST CASES
# ==========================================================
test_images = {
    "Test 1 - Noisy Image": "test1_noisy.jpg",
    "Test 2 - Low Contrast": "test2_lowcontrast.jpg",
    "Test 3 - Shadow Lighting": "test3_shadow.jpg",
    "Test 4 - Reflection": "test4_reflection.jpg"
}

results = []
for name, path in test_images.items():
    if os.path.exists(path):
        res = process_document(path, name)
        if res: results.append(res)

print("\n✅ PROJECT EXECUTION COMPLETED")