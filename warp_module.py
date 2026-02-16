import numpy as np
import cv2

class ClothWarper:
    def __init__(self):
        pass

    def warp_cloth(self, cloth_img, pose_landmarks, frame_shape):
        """
        Warp cloth to fit body landmarks.
        """
        h, w = frame_shape[:2]
        
        # SMART ANCHORING: Find geometric center of the actual cloth pixels
        # 1. Extract Alpha Channel
        if cloth_img.shape[2] < 4:
            # Should have been fixed by app.py, but safety first
            alpha = np.ones(cloth_img.shape[:2], dtype=np.uint8) * 255
        else:
            alpha = cloth_img[:, :, 3]

        # 2. Find Bounding Box of non-transparent area
        coords = cv2.findNonZero(alpha)
        if coords is None:
             # Fallback to full image
            print("WARP DEBUG: No non-zero alpha pixels found!")
            x, y, cw, ch = 0, 0, cloth_img.shape[1], cloth_img.shape[0]
            w_box, h_box = cw, ch
        else:
            x, y, w_box, h_box = cv2.boundingRect(coords)
            print(f"WARP DEBUG: Bounding Box: x={x}, y={y}, w={w_box}, h={h_box}")
            
            # Use these as our "Cloth Dimensions"
            
            # Helper to find first/last non-zero pixel in a row (alpha channel)
            def get_row_width(row_idx):
                if row_idx < 0 or row_idx >= h:
                    return x + w_box * 0.15, x + w_box * 0.85 # Fallback
                
                # Safety check for indices
                row_y = int(np.clip(row_idx, 0, alpha.shape[0]-1))
                row = alpha[row_y, x:x+w_box]
                non_zero = np.where(row > 10)[0] # Threshold for partial transparency
                if len(non_zero) > 0:
                     return x + non_zero[0], x + non_zero[-1]
                return x + w_box * 0.15, x + w_box * 0.85 # Fallback
            
            # DETERMINE CLOTH TYPE
            # Aspect Ratio of the bounding box
            aspect_ratio = h_box / w_box
            print(f"WARP DEBUG: Aspect Ratio: {aspect_ratio}")
            
            if aspect_ratio > 1.3:
                 # Likely a DRESS or Full Body Outfit
                 # Shoulders are at top
                 # Hips are ... in the middle!
                 print("WARP DEBUG: Detected DRESS/FULL BODY")
                 line_shoulder = y + h_box * 0.12
                 line_hip = y + h_box * 0.45 # Approximating waist/hips
                 
            else:
                 # Likely a TOP/SHIRT
                 print("WARP DEBUG: Detected TOP/SHIRT")
                 line_shoulder = y + h_box * 0.12
                 line_hip = y + h_box * 0.85
                 
            # Scan for actual width at these lines
            s_left, s_right = get_row_width(line_shoulder)
            h_left, h_right = get_row_width(line_hip)
            
            src_left_shoulder = [s_left, line_shoulder]
            src_right_shoulder = [s_right, line_shoulder]
            src_left_hip = [h_left, line_hip]
            src_right_hip = [h_right, line_hip]

        src_pts = np.float32([
            src_left_shoulder,
            src_right_shoulder,
            src_left_hip,
            src_right_hip
        ])
        print(f"WARP DEBUG: Src Pts: {src_pts}")
        
        # Helper to find (x,y) by ID
        def get_pt(id):
            for lm in pose_landmarks:
                if lm[0] == id:
                    return np.array([lm[1], lm[2]], dtype=np.float32)
            return None

        p11 = get_pt(11) # Left Shoulder
        p12 = get_pt(12) # Right Shoulder
        p23 = get_pt(23) # Left Hip
        p24 = get_pt(24) # Right Hip

        if p11 is None or p12 is None:
            return None
            
        # Robustness: If hips are missing (common in webcam), estimate them!
        # Estimate torso length based on shoulder width
        shoulder_width = np.linalg.norm(p12 - p11)
        estimated_torso_height = shoulder_width * 1.5
        
        # Unit vector pointing down (roughly (0,1) but can use shoulder slope)
        # For simplicity, assume vertical if shoulders are mostly horizontal, 
        # or just use perpendicular to shoulders.
        
        # Simple vertical estimation relative to shoulder center
        # (Works well enough for mirrors)
        if p23 is None:
            p23 = p11 + np.array([0, estimated_torso_height], dtype=np.float32)
            # Adjust x slightly inwards for waist? T-shirts are usually boxy.
            
        if p24 is None:
            p24 = p12 + np.array([0, estimated_torso_height], dtype=np.float32)

        # Destination Points (Body Landmarks)
        # We want to APPLY some 'loosening' or padding so the shirt isn't skin-tight.
        
        # Recalculate widths with (possibly estimated) hips
        shoulder_width = np.linalg.norm(p12 - p11)
        hip_width = np.linalg.norm(p24 - p23)
        
        # Expand vector function
        def expand(pt, center, scale=1.3):
             # Also shift UP slightly (y-offset) to make neck alignment better
             new_pt = center + (pt - center) * scale
             # Shift up logic:
             # We want to map the CLOTH NECK to the BODY NECK.
             # The cloth neck (src_shoulder line) is at 12% of the box.
             # p11/p12 are the body shoulders.
             # Usually we want the cloth to sit slightly ABOVE the detected shoulder points.
             new_pt[1] -= 30 
             return new_pt

        # Find center of torso
        torso_center = (p11 + p12 + p23 + p24) / 4.0
        
        # Expand the destination points (1.3x width/height for loose fit)
        # This solves "too small" issues.
        scale_factor = 1.6 # Increased from 1.3 for better coverage
        
        p11_new = expand(p11, torso_center, scale_factor)
        p12_new = expand(p12, torso_center, scale_factor)
        # Hips might not need shifting up as much, but let's keep uniform transform for now
        # to avoid shearing.
        p23_new = expand(p23, torso_center, scale_factor)
        p24_new = expand(p24, torso_center, scale_factor)

        dst_pts = np.float32([p11_new, p12_new, p23_new, p24_new])
        
        # Calculate Perspective Transform
        try:
            matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
            warped = cv2.warpPerspective(cloth_img, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))
            return warped
        except Exception as e:
            print(f"Warp Error: {e}")
            return None

    def overlay_cloth(self, background_img, warped_cloth):
        if warped_cloth is None:
            return background_img

        # Optimizing overlay
        # Normalize alpha to 0-1
        alpha = warped_cloth[:, :, 3] / 255.0
        src_rgb = warped_cloth[:, :, :3]
        
        # Only compute where alpha > 0 (Optimization)
        # But numpy vectorization is fast enough for 640x480
        
        # Create inverse alpha
        inv_alpha = 1.0 - alpha
        
        for c in range(3):
            background_img[:, :, c] = (alpha * src_rgb[:, :, c] + inv_alpha * background_img[:, :, c])
            
        return background_img
