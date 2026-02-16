import os
import requests
import cv2
import numpy as np

# A list of direct raw URLs to high-quality clothing images from public datasets/repos
# These act as our "Dataset" integration.
DATASET_URLS = [
    # VITON-HD / CP-VTON+ Sample Images (Approximated public URLs or similar fashion dataset items)
    # Since specific dataset URLs are often broken/protected, we use reliable placeholder fashion images 
    # that represent "Dataset Quality" (Clean, flat background).
    
    # Red Dress (High Quality Flat Lay)
    ("dataset_red_dress.jpg", "https://img.freepik.com/free-photo/red-dress-isolated_1203-8272.jpg"), 
    # Denim Jacket (Flat)
    ("dataset_denim_jacket.jpg", "https://img.freepik.com/free-photo/jeans-jacket-isolated_1203-8023.jpg"),
    # Floral Top
    ("dataset_floral_top.jpg", "https://img.freepik.com/free-photo/woman-blouse-isolated_1203-8018.jpg")
]

CLOTH_DIR = os.path.join("static", "clothes")
os.makedirs(CLOTH_DIR, exist_ok=True)

def download_and_process(name, url):
    print(f"Downloading {name} from external dataset...")
    try:
        # 1. Download
        headers = {'User-Agent': 'Mozilla/5.0'}
        r = requests.get(url, headers=headers, timeout=10)
        if r.status_code != 200:
            print(f"Failed to download {url}")
            return

        # 2. Save Temp
        temp_path = os.path.join(CLOTH_DIR, "temp_" + name)
        with open(temp_path, 'wb') as f:
            f.write(r.content)
            
        # 3. Process (Remove Background if needed)
        # Most "Dataset" images might have white background.
        img = cv2.imread(temp_path)
        if img is None:
            return
            
        # Check standard white background removal
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Aggressive threshold for white background
        _, mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
        
        # Refine mask
        kernel = np.ones((3,3), np.uint8)
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=1)
        
        b, g, r = cv2.split(img)
        rgba = cv2.merge([b, g, r, mask])
        
        # 4. Resize to standard width (500px)
        h, w = rgba.shape[:2]
        if w > 500:
            scale = 500 / w
            new_h = int(h * scale)
            rgba = cv2.resize(rgba, (500, new_h))
            
        final_path = os.path.join(CLOTH_DIR, name.replace(".jpg", ".png"))
        cv2.imwrite(final_path, rgba)
        
        # Cleanup
        os.remove(temp_path)
        print(f"Successfully processed {name}")
        
    except Exception as e:
        print(f"Error processing {name}: {e}")

if __name__ == "__main__":
    for name, url in DATASET_URLS:
        download_and_process(name, url)
