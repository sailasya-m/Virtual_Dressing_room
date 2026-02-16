import cv2
import numpy as np
import os

CLOTH_DIR = os.path.join("static", "clothes")
os.makedirs(CLOTH_DIR, exist_ok=True)

def create_dress(color, name, style="simple"):
    # Create a 600x800 Transparent Image (Tall for dresses)
    h, w = 800, 600
    img = np.zeros((h, w, 4), dtype=np.uint8)
    
    # Define points based on style
    if style == "simple":
        # A simple A-line dress
        pts = np.array([
            [200, 50],   # Left Neck
            [400, 50],   # Right Neck
            [450, 150],  # Right Shoulder/Sleeve
            [420, 250],  # Right Waist (inward)
            [550, 750],  # Right Bottom Hem (flared)
            [50, 750],   # Left Bottom Hem (flared)
            [180, 250],  # Left Waist (inward)
            [150, 150]   # Left Shoulder/Sleeve
        ], np.int32)
    elif style == "gown":
        # A wider ballgown style
        pts = np.array([
            [200, 80],   # L Shoulder
            [400, 80],   # R Shoulder
            [420, 200],  # R Armpit
            [420, 280],  # R Waist
            [580, 780],  # R Bottom Wide
            [20, 780],   # L Bottom Wide
            [180, 280],  # L Waist
            [180, 200]   # L Armpit
        ], np.int32)
    else: # Short Frock
        pts = np.array([
            [220, 60],
            [380, 60],
            [420, 180],
            [400, 300], # R Waist
            [500, 500], # R Bottom
            [100, 500], # L Bottom
            [200, 300], # L Waist
            [180, 180]
        ], np.int32)

    pts = pts.reshape((-1, 1, 2))
    
    # Fill with color
    b, g, r = color
    cv2.fillPoly(img, [pts], (b, g, r, 200)) # Slightly transparent 200/255
    
    # Add some "Texture" (Simple pattern)
    # Polka dots
    if "dot" in name:
        for _ in range(30):
            cx = np.random.randint(50, 550)
            cy = np.random.randint(100, 700)
            if cv2.pointPolygonTest(pts, (cx, cy), False) >= 0:
                cv2.circle(img, (cx, cy), 10, (255, 255, 255, 180), -1)
                
    cv2.imwrite(os.path.join(CLOTH_DIR, name), img)
    print(f"Created {name}")

# Generate a Wardrobe
create_dress((100, 100, 255), "red_gown.png", "gown")       # Red
create_dress((255, 150, 150), "blue_frock.png", "short")    # Light Blue
create_dress((150, 255, 150), "green_dress.png", "simple")  # Light Green
create_dress((50, 50, 50), "black_gown.png", "gown")        # Dark / Black
create_dress((203, 192, 255), "pink_dots.png", "simple")    # Pinkish
create_dress((0, 215, 255), "gold_frock.png", "short")      # Gold/Yellow
create_dress((255, 255, 255), "white_gown.png", "gown")
