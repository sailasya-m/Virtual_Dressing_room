import cv2
import numpy as np
import os

CLOTH_DIR = os.path.join("static", "clothes")

# List of files to process (generated from 'flat lay' prompts)
# We need to remove the white background if the generation didn't give transparency.
# MediaPipe/OpenCV can do simple thresholding.

def make_transparent(filename):
    path = os.path.join(CLOTH_DIR, filename)
    if not os.path.exists(path):
        return
        
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return

    # If already 4 channels, assume it's good (our generator usually does RGBA)
    if img.shape[2] == 4:
        print(f"{filename} already RGBA")
        # Ensure alpha isn't full (some generators make it opaque)
        # Check corner pixel. If opaque white, remove it.
        top_left = img[0,0]
        if top_left[3] == 255 and top_left[0] > 240 and top_left[1] > 240 and top_left[2] > 240:
            print(f"Removing white background from {filename}")
            # Simple threshold to remove white
            gray = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
            _, mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
            b, g, r, a = cv2.split(img)
            img = cv2.merge([b, g, r, mask])
            cv2.imwrite(path, img)
        return

    # If 3 channels, define white as transparent
    print(f"Converting {filename} to RGBA...")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Threshold white (background) as transparent
    # Assumption: Flat lay on white background
    _, mask = cv2.threshold(gray, 230, 255, cv2.THRESH_BINARY_INV)
    
    b, g, r = cv2.split(img)
    rgba = cv2.merge([b, g, r, mask])
    cv2.imwrite(path, rgba)

# Process the new realistic clothes
make_transparent("real_boho_dress.png")
make_transparent("real_leather_jacket.png") # Will exist in a moment
