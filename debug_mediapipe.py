import mediapipe
print(f"MediaPipe Version: {getattr(mediapipe, '__version__', 'unknown')}")
print(f"File: {mediapipe.__file__}")
try:
    print(f"Solutions: {mediapipe.solutions}")
except AttributeError as e:
    print(f"Error accessing solutions: {e}")
    print(f"Dir(mediapipe): {dir(mediapipe)}")
