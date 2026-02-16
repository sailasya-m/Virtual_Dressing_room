import cv2
import mediapipe as mp
import numpy as np

class PoseEstimator:
    def __init__(self, mode=False, complexity=1, smooth=True, 
                 enable_segmentation=True, # ENABLE segmentation here for speed
                 min_detection_confidence=0.5, min_tracking_confidence=0.5):
        """
        Initialize MediaPipe Pose with Integrated Segmentation.
        """
        self.mode = mode
        self.complexity = complexity # 0=Lite, 1=Full, 2=Heavy. Use 1 for balance, 0 for speed.
        self.smooth = smooth
        self.enable_segmentation = enable_segmentation
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=self.mode,
            model_complexity=self.complexity,
            smooth_landmarks=self.smooth,
            enable_segmentation=self.enable_segmentation, # KEY CHANGE
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

    def find_pose(self, img, draw=True):
        """
        Detect pose and return segmentation mask.
        """
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.pose.process(img_rgb)
        
        mask = None
        if self.results.segmentation_mask is not None:
            # Convert float mask to binary
            mask = self.results.segmentation_mask > 0.5

        if self.results.pose_landmarks:
            if draw:
                self.mp_drawing.draw_landmarks(
                    img,
                    self.results.pose_landmarks,
                    self.mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
                )
        return img, self.results.pose_landmarks, mask

    def get_position(self, img):
        """
        Get list of landmarks with pixel coordinates.
        """
        lm_list = []
        if self.results.pose_landmarks:
            h, w, c = img.shape
            for id, lm in enumerate(self.results.pose_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append([id, cx, cy])
        return lm_list

    def get_arm_mask(self, img, lm_list):
        """
        Create a binary mask of the user's arms to overlay on top of clothes.
        """
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        
        if not lm_list:
            return mask

        # Helper to get pt
        def get_pt(idx):
            for lm in lm_list:
                if lm[0] == idx:
                    return (lm[1], lm[2])
            return None

        # Right Arm (12->14->16)
        p12 = get_pt(12) # Shoulder
        p14 = get_pt(14) # Elbow
        p16 = get_pt(16) # Wrist
        
        # Left Arm (11->13->15)
        p11 = get_pt(11)
        p13 = get_pt(13)
        p15 = get_pt(15)

        # Draw thick lines to approximate arms
        # Thickness depends on distance to camera, roughly estimated from shoulder width
        thickness = 20
        if p11 and p12:
            width = np.linalg.norm(np.array(p11) - np.array(p12))
            thickness = int(width * 0.15) # Heuristic

        color = 255
        
        if p12 and p14:
            cv2.line(mask, p12, p14, color, thickness)
        if p14 and p16:
            cv2.line(mask, p14, p16, color, int(thickness*0.8)) # Taper slightly
            
        if p11 and p13:
            cv2.line(mask, p11, p13, color, thickness)
        if p13 and p15:
            cv2.line(mask, p13, p15, color, int(thickness*0.8))
            
        # Dilation to smoothen holes
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=2)
        
        # Blur feathering
        mask = cv2.GaussianBlur(mask, (15, 15), 0)
        
        return mask
