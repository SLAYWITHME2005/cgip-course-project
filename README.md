# 🎨 Computer Graphics & Image Processing (CGIP) Algorithms

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-5C3EE8.svg?logo=opencv&logoColor=white)](https://opencv.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Array%20Ops-013243.svg?logo=numpy&logoColor=white)](https://numpy.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A practical computer vision and image processing toolkit developed for the **Computer Graphics & Image Processing (CGIP)** curriculum. Implements robust mathematical techniques for **color grading**, **contrast stretching**, **shadow removal**, **illumination normalization**, and **reflection cancellation**.

---

## 🛠️ Modules & Algorithms

### 1. 🌈 Pro Color Grading & Contrast Stretching (`lowcontrast1.py`)
- **Black/White Point Clipping:** Uses 2nd and 98th percentile intensity detection to push faded grays to true dynamic ranges without clipping highlight details.
- **Adaptive Equalization (CLAHE):** Contrast Limited Adaptive Histogram Equalization applied across LAB color space channels to boost local contrast while preventing noise overamplification.
- **Sigmoid S-Curve Grading:** Applies an S-curve contrast transfer function to add depth and punch to low-contrast scenes.

### 2. ☀️ Universal Illumination & Shadow Normalizer (`shadow.py`)
- **Morphological Background Estimation:** Dilates image channels with a structuring element combined with large-kernel median filtering to compute ambient illumination maps.
- **Illumination Flattening:** Subtracts background maps to eliminate non-uniform lighting gradients, glares, and harsh shadow casts across document pages.
- **Adaptive Gaussian Thresholding:** Isolates high-frequency signal details from unevenly illuminated backgrounds.

### 3. 🪞 Reflection & Glare Removal (`reflected.py`)
- **Diffuse-Specular Decomposition:** Estimates high-frequency reflection layers using spatial median filtering.
- **Layer Subtraction:** Subtracts the specular reflection field to recover underlying text and textures.
- **Min-Max Dynamic Scaling:** Normalizes dynamic range back to $[0, 255]$ with CLAHE refinement.

---

## 📂 Repository Structure

```plaintext
cgip-course-project/
├── lowcontrast1.py          # Pro color grading & percentile contrast stretching
├── shadow.py                # Illumination flattening & shadow normalization
├── reflected.py             # Reflection estimation & glare cancellation
├── test1_lowcontrast.jpg    # Sample degraded input (low contrast)
├── test2_shadow.jpg         # Sample degraded input (harsh shadows)
├── test3_noisy.jpg          # Sample degraded input (sensor noise)
├── pro_graded_output.jpg    # Enhanced result output
├── perfect_illuminated.jpg  # Cleaned output result
├── .gitignore               # Clean git filter
└── README.md                # Technical documentation
```

---

## ⚡ Quickstart

```bash
# Clone the repository
git clone https://github.com/SLAYWITHME2005/cgip-course-project.git
cd cgip-course-project

# Install dependencies
pip install opencv-python numpy matplotlib

# Run Pro Color Grading
python lowcontrast1.py

# Run Illumination & Shadow Normalization
python shadow.py

# Run Reflection Removal
python reflected.py
```

---

## 👩‍💻 Author
- **Gayathri Rajeev** ([@SLAYWITHME2005](https://github.com/SLAYWITHME2005))
