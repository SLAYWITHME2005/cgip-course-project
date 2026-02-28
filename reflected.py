import cv2
import numpy as np
import matplotlib.pyplot as plt


def remove_reflection_and_enhance(input_path, output_path):
    # 1. Load image
    img = cv2.imread(input_path)
    if img is None:
        raise ValueError("Image not found")

    # 2. Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 3. Strong median blur to estimate reflection
    reflection = cv2.medianBlur(gray, 31)

    # 4. Subtract reflection
    no_reflect = cv2.subtract(gray, reflection)

    # 5. Normalize intensity
    norm = cv2.normalize(no_reflect, None, 0, 255, cv2.NORM_MINMAX)

    # 6. Contrast enhancement (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(norm)

    # 7. Adaptive threshold (better than OTSU here)
    thresh = cv2.adaptiveThreshold(
        enhanced, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31, 10
    )

    # 8. Morphological opening to remove inverted ghost text
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

    # 9. Invert to get dark text on light background
    final_gray = cv2.bitwise_not(clean)

    # 10. Convert to BGR
    final = cv2.cvtColor(final_gray, cv2.COLOR_GRAY2BGR)

    # 11. Light slide background tint
    bg = np.full(final.shape, (210, 235, 235), dtype=np.uint8)
    final = cv2.addWeighted(final, 0.88, bg, 0.12, 0)

    # Save
    cv2.imwrite(output_path, final)
    return final


# ---------------- RUN ----------------
input_img = "test3_reflec.jpg"
output_img = "pro_graded_output.jpg"

result = remove_reflection_and_enhance(input_img, output_img)

plt.figure(figsize=(10, 6))
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title("Final Clean Output")
plt.axis("off")
plt.show()