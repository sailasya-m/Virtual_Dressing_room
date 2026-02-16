from flask import Flask, render_template, Response, request, jsonify
import cv2
import time
import os
import numpy as np

# Import our modules
from pose_estimator import PoseEstimator
# Try importing segmentor, handle failure gracefully if file missing (though we verified it exists)
try:
    from segmentor import Segmentor
except ImportError:
    Segmentor = None
from warp_module import ClothWarper

app = Flask(__name__)

# Global Variables
camera = cv2.VideoCapture(0)
pose_detector = PoseEstimator()
# Initialize Segmentor (Might be slow on CPU, but requested)
# We can make it optional via a flag or try-catch if it fails, but sticking to plan.
try:
    segmentor = Segmentor()
    print("Segmentor loaded.")
except Exception as e:
    print(f"Warning: Segmentor failed to load: {e}")
    segmentor = None

warper = ClothWarper()

current_cloth = None # Helper to store the currently selected cloth image

# Load available clothes
CLOTH_DIR = os.path.join("static", "clothes")
os.makedirs(CLOTH_DIR, exist_ok=True)

def get_cloth_image(cloth_name):
    path = os.path.join(CLOTH_DIR, cloth_name)
    if os.path.exists(path):
        return cv2.imread(path, cv2.IMREAD_UNCHANGED)
    return None

def generate_frames():
    global current_cloth
    
    while True:
        success, frame = camera.read()
        if not success:
            break
            
        # 0. Mirror the frame
        frame = cv2.flip(frame, 1)

        try:
            # 1. Pose Estimation & Segmentation (Unified Pass)
            # Now returns mask as 3rd value
            frame, landmarks, mask = pose_detector.find_pose(frame, draw=True)
            
            # 2. Cloth Warping
            if current_cloth is not None:
                if landmarks:
                    lm_list = pose_detector.get_position(frame)
                    if lm_list:
                        print(f"DEBUG: Landmarks detected. Warping cloth...") # DEBUG
                        warped_cloth = warper.warp_cloth(current_cloth, lm_list, frame.shape)
                        if warped_cloth is not None:
                            print(f"DEBUG: Warp success. Overlaying...") # DEBUG
                            # 2a. Overlay Cloth
                            frame_with_cloth = warper.overlay_cloth(frame.copy(), warped_cloth)
                            frame = frame_with_cloth
                        else:
                            print("DEBUG: Warp returned None")
                            
                        # DEBUG VISUALIZATION (Enabled for troubleshooting)
                        for id in [11, 12, 23, 24]:
                            lm = next((x for x in lm_list if x[0] == id), None)
                            if lm:
                                cv2.circle(frame, (lm[1], lm[2]), 8, (0, 255, 255), -1) 
                    else:
                        print("DEBUG: landmarks detected but get_position returned empty")
                else:
                    # print("DEBUG: No landmarks detected") 
                    pass
            else:
                # print("DEBUG: No cloth selected")
                pass

            # 3. Apply Background Effect using the mask from Pose
            if mask is not None:
                # Create a blurred version
                blurred = cv2.GaussianBlur(frame, (21, 21), 0)
                
                # Combine
                mask_3ch = np.stack((mask,) * 3, axis=-1)
                # Ensure mask matches frame type (uint8 vs bool/float)
                frame = np.where(mask_3ch, frame, blurred)
                
        except Exception as e:
            print(f"Error in processing: {e}")
            import traceback
            traceback.print_exc()
            # Continue stream even if processing fails
            pass

        # Encode
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    # List available clothes
    clothes = [f for f in os.listdir(CLOTH_DIR) if f.endswith('.png') or f.endswith('.jpg')]
    return render_template('index.html', clothes=clothes)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/upload_cloth', methods=['POST'])
def upload_cloth():
    if 'file' not in request.files:
        return jsonify({'status': 'error', 'message': 'No file part'})
    file = request.files['file']
    if file.filename == '':
        return jsonify({'status': 'error', 'message': 'No selected file'})
    
    if file:
        filename = file.filename
        path = os.path.join(CLOTH_DIR, filename)
        file.save(path)
        
        # Select it immediately
        global current_cloth
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        
        if img is not None:
             # AUTO-REMOVE BACKGROUND (AI Powered - rembg)
            try:
                from rembg import remove
                if len(img.shape) == 2:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                elif img.shape[2] == 3:
                     img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                else:
                     img_rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
                     
                output = remove(img_rgb)
                img = cv2.cvtColor(output, cv2.COLOR_RGBA2BGRA)
                
            except ImportError:
                print("rembg not installed.")
            except Exception as e:
                print(f"rembg failed: {e}")
                pass

            # Optimization: Resize heavy images
            max_width = 500
            if img.shape[1] > max_width:
                scale = max_width / img.shape[1]
                new_h = int(img.shape[0] * scale)
                img = cv2.resize(img, (max_width, new_h))
            current_cloth = img
            
        return jsonify({'status': 'success', 'cloth': filename})

@app.route('/select_cloth', methods=['POST'])
def select_cloth():
    global current_cloth
    data = request.json
    cloth_name = data.get('cloth_name')
    print(f"Selected cloth: {cloth_name}")
    
    if cloth_name == "none":
        current_cloth = None
        return jsonify({"status": "success", "message": "Cleared cloth"})
    else:
        path = os.path.join(CLOTH_DIR, cloth_name)
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is not None:
            # AUTO-REMOVE BACKGROUND (AI Powered - rembg)
            try:
                from rembg import remove, new_session
                print("DEBUG: Importing rembg...")
                
                # Check if likely opaque (alpha is all 255)
                # or if it has a checkerboard (hard to detect simply, so just run rembg on everything)
                # But running rembg is expensive (~0.5s), so maybe skip if already transparent?
                # Actually, the user's "transparent" images are FAKE transparent (checkerboard pixels).
                # So we simply run rembg on ALL selected images to be safe.
                
                # Convert cv2 image (BGR) to bytes for rembg, or just pass numpy array?
                # rembg accepts numpy array (RGB)
                if len(img.shape) == 2:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                elif img.shape[2] == 3:
                     img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                else:
                     img_rgb = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
                     
                # Run AI Removal
                # This returns BGRA numpy array
                print("DEBUG: Running rembg with u2netp...")
                session = new_session("u2netp")
                output = remove(img_rgb, session=session)
                print("DEBUG: rembg complete.")
                
                # Check output
                print(f"rembg output shape: {output.shape}, min: {np.min(output)}, max: {np.max(output)}")
                
                # Convert back to BGR for OpenCV if needed, but we keep BGRA
                img = cv2.cvtColor(output, cv2.COLOR_RGBA2BGRA)
                
            except ImportError:
                print("rembg not installed. Falling back to simple threshold.")
            except Exception as e:
                print(f"rembg failed: {e}")
                pass

            # Optimization: Resize heavy images
            max_width = 500
            if img.shape[1] > max_width:
                scale = max_width / img.shape[1]
                new_h = int(img.shape[0] * scale)
                img = cv2.resize(img, (max_width, new_h))
            
            # DEBUG: Save the processed cloth to disk to verify it
            cv2.imwrite("debug_cloth_rembg.png", img)
            current_cloth = img
            return jsonify({"status": "success", "message": f"Selected {cloth_name}"})
        else:
            return jsonify({"status": "error", "message": "Cloth not found"}), 404
            

if __name__ == "__main__":
    app.run(debug=True, port=5000)
