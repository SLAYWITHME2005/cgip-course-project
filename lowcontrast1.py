import cv2
import numpy as np

def pro_color_grading(image_path):
    # 1. Load Image
    img = cv2.imread(image_path)
    if img is None:
        print("Image not found!")
        return

    # --- STEP 1: REMOVE THE FADE (Black/White Point Clipping) ---
    # We find the 2nd and 98th percentile to stretch the contrast to the max
    in_min = np.percentile(img, 2)
    in_max = np.percentile(img, 98)
    # This formula pushes the 'grey-blacks' to 'true black'
    img_stretched = np.clip((img - in_min) * (255.0 / (in_max - in_min)), 0, 255).astype(np.uint8)

    # --- STEP 2: BOOST COLOR VIBRANCE ---
    # Convert to HSV (Hue, Saturation, Value) to pop the colors
    hsv = cv2.cvtColor(img_stretched, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    # Increase Saturation by 20%
    s = cv2.add(s, 30) 
    hsv_enhanced = cv2.merge((h, s, v))
    img_colored = cv2.cvtColor(hsv_enhanced, cv2.COLOR_HSV2BGR)

    # --- STEP 3: HIGH-PASS SHARPENING ---
    # This makes edges "bite" and removes the softness
    gaussian = cv2.GaussianBlur(img_colored, (0, 0), 3)
    # Weighted sum: (Original * 2) - (Blurred * 1) = Sharpened
    final_output = cv2.addWeighted(img_colored, 2.0, gaussian, -1.0, 0)

    # --- DISPLAY & SAVE ---
    # Create a divider line between before and after
    h, w, _ = img.shape
    divider = np.zeros((h, 10, 3), np.uint8)
    divider[:] = (255, 255, 255) # White line
    
    comparison = np.hstack((img, divider, final_output))
    
    cv2.imshow('LEFT: Faded Original | RIGHT: Sharpened & Graded', comparison)
    cv2.imwrite('pro_graded_output.jpg', final_output)
    
    print("Process complete. 'pro_graded_output.jpg' created.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Run the code
pro_color_grading('test1_lowcontrast.jpg')