import cv2
import time
import argparse
from pose_estimator import PoseEstimator
from segmentor import Segmentor

def main():
    parser = argparse.ArgumentParser(description="AI-Powered Virtual Dressing Room")
    parser.add_argument("--skip-seg", action="store_true", help="Skip segmentation for faster performance")
    parser.add_argument("--source", default="0", help="Camera source (default: 0) or video file path")
    args = parser.parse_args()

    # Initialize Modules
    print("Initializing Pose Estimator...")
    pose_detector = PoseEstimator()
    
    segmentor = None
    if not args.skip_seg:
        print("Initializing Background Segmentor (Mask R-CNN)...")
        print("NOTE: This may be slow on CPU. use --skip-seg to disable.")
        segmentor = Segmentor()

    # Initialize Video Capture
    source = args.source
    if source.isdigit():
        source = int(source)
    
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        print(f"Error: Could not open video source {source}")
        return

    print("Starting Main Loop. Press 'q' to exit.")
    
    pTime = 0
    
    while True:
        success, img = cap.read()
        if not success:
            print("Failed to read frame or end of video.")
            break

        # 1. Pose Estimation
        img, landmarks = pose_detector.find_pose(img)
        
        # 2. Segmentation
        if segmentor:
            # Resize for speed optimization in segmentation if needed, 
            # but for now running on full frame (or slightly resized)
            # Mask R-CNN is heavy. Let's effectively use it.
            
            # Optimization: Downscale image for segmentation inference
            small_img = cv2.resize(img, (0,0), fx=0.5, fy=0.5)
            mask_small = segmentor.get_segmentation(small_img)
            
            if mask_small is not None:
                # Upscale mask back to original size
                mask = cv2.resize(mask_small.astype('float32'), (img.shape[1], img.shape[0]))
                mask = mask > 0.5
                
                # Apply background removal
                img = segmentor.remove_background(img, mask)

        # Calculate FPS
        cTime = time.time()
        fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
        pTime = cTime

        cv2.putText(img, f'FPS: {int(fps)}', (10, 70), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 0), 3)

        # Display
        cv2.imshow("Virtual Dressing Room - Pose & Seg", img)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
