import cv2
import numpy as np

def universal_normalizer(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return print(f"Error: {image_path} not found.")

    # 1. REMOVE UNEVEN LIGHTING (Universal Fix)
    # We estimate the background to 'flat' the illumination
    # Works for both bright glares and dark shadows
    dilated = cv2.dilate(img, np.ones((7,7), np.uint8))
    bg_map = cv2.medianBlur(dilated, 51)
    diff = cv2.absdiff(img, bg_map)
    # This 'normalizes' the base so lighting is equal across the page
    img_flat = 255 - diff

    # 2. TARGET THE 'SECOND PIC' LOOK (Deep Blacks)
    # Convert to Grayscale for the cleanest text extraction
    gray = cv2.cvtColor(img_flat, cv2.COLOR_BGR2GRAY)
    
    # Adaptive thresholding kills the ghost text and reflections
    # '25, 15' is the sweet spot for removing bleed-through
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                 cv2.THRESH_BINARY, 25, 15)

    # 3. RE-APPLY COLOR GRADE (Keeping the header brown/red)
    # We use the mask to keep ONLY the text and make everything else pure black
    # This creates that 'Dark Mode' high-contrast look
    clean_text = cv2.bitwise_and(img, img, mask=cv2.bitwise_not(mask))
    
    # 4. FINAL BOOST
    # Brightens the text slightly while keeping background at zero
    final_output = cv2.convertScaleAbs(clean_text, alpha=1.5, beta=0)

    # Save and display
    cv2.imwrite('universal_output.jpg', final_output)
    cv2.imshow('Universal Result', final_output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Test it on any of your files
universal_normalizer('test3_reflec.jpg')