import cv2
import mediapipe as mp
import numpy as np

class Segmentor:
    def __init__(self, threshold=0.5):
        """
        Initialize MediaPipe Selfie Segmentation.
        Much faster than Mask R-CNN (Real-time).
        """
        self.mp_selfie_segmentation = mp.solutions.selfie_segmentation
        self.segmentation = self.mp_selfie_segmentation.SelfieSegmentation(model_selection=1) # 1 = landscape/slower-but-better, 0 = general/fast
        self.threshold = threshold

    def get_segmentation(self, img):
        """
        Apply Selfie Segmentation.
        Returns binary mask.
        """
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = self.segmentation.process(img_rgb)
        
        if results.segmentation_mask is not None:
            # MediaPipe returns float mask [0, 1]
            mask = results.segmentation_mask > self.threshold
            return mask
        return None

    def remove_background(self, img, mask):
        """
        Apply mask.
        """
        if mask is None:
            return img
        
        # Create a 3-channel mask
        mask_3ch = np.stack((mask,) * 3, axis=-1)
        
        # Apply mask: keep foreground, blur/darken background
        # Or return just the foreground on black/gray
        bg_color = (30, 30, 30) # Dark gray
        
        # Create background image
        bg_image = np.zeros(img.shape, dtype=np.uint8)
        bg_image[:] = bg_color
        
        foreground = np.where(mask_3ch, img, bg_image)
        return foreground
