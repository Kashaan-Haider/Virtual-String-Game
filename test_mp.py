import mediapipe as mp
import cv2
import time

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2
)

try:
    with HandLandmarker.create_from_options(options) as landmarker:
        print("Successfully created HandLandmarker!")
        # Test detect method to verify it works
        import numpy as np
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=test_image)
        result = landmarker.detect(mp_image)
        print(f"Test detection successful! Result: {result}")
except Exception as e:
    print(f"Error: {e}")
