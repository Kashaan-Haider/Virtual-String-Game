"""
Real-Time Hand Tracker - Flask + OpenCV + MediaPipe
Streams processed webcam frames with glowing neon hand skeleton overlays.
"""

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, Response, render_template, jsonify
import threading
import time

# ─────────────────────────────────────────────
#  Flask app setup
# ─────────────────────────────────────────────
app = Flask(__name__)

# ─────────────────────────────────────────────
#  Neon color palette per finger group
#  Each tuple: (B, G, R)
# ─────────────────────────────────────────────
FINGER_COLORS = {
    "thumb":   (0,   100, 255),   # Neon Orange
    "index":   (0,   255, 180),   # Neon Green
    "middle":  (255, 0,   200),   # Neon Magenta
    "ring":    (255, 200, 0),     # Neon Cyan
    "pinky":   (0,   80,  255),   # Neon Red-Orange
    "palm":    (255, 255, 0),     # Neon Aqua
}

# MediaPipe landmark connection groups
HAND_CONNECTIONS = {
    "thumb":  [(0,1),(1,2),(2,3),(3,4)],
    "index":  [(0,5),(5,6),(6,7),(7,8)],
    "middle": [(0,9),(9,10),(10,11),(11,12)],
    "ring":   [(0,13),(13,14),(14,15),(15,16)],
    "pinky":  [(0,17),(17,18),(18,19),(19,20)],
    "palm":   [(5,9),(9,13),(13,17),(5,17),(0,5),(0,17)],
}

LANDMARK_COLOR = (200, 255, 255)   # Soft white-cyan dots
GLOW_LAYERS    = 1                 # Number of blur passes for glow effect (minimal for ultra-low latency)
FRAME_QUALITY  = 45                # JPEG quality (0-100) - ultra-optimized for fastest streaming
USE_FRAME_SKIP = 0                 # Process every frame (0=all, >0=skip frames)

# Dual-hand connection colors
DUAL_HAND_COLOR = (0, 255, 255)    # Cyan for hand-to-hand connections

# ─────────────────────────────────────────────
#  Shared state (thread-safe via lock)
# ─────────────────────────────────────────────
frame_lock   = threading.Lock()
latest_frame = None
stats        = {"fps": 0, "hands": 0, "latency_ms": 0}


# ─────────────────────────────────────────────
#  Drawing helpers
# ─────────────────────────────────────────────

def landmark_px(lm, w, h):
    """Convert normalized landmark to pixel coordinates."""
    return int(lm.x * w), int(lm.y * h)


def draw_glow_line(img, pt1, pt2, color, thickness=2):
    """
    Draw a line with minimal blur for ultra-low latency.
    """
    if GLOW_LAYERS <= 0:
        cv2.line(img, pt1, pt2, color, thickness, cv2.LINE_AA)
    else:
        # Only single pass for minimal latency
        cv2.line(img, pt1, pt2, color, thickness, cv2.LINE_AA)


def draw_glow_circle(img, center, radius, color, thickness=-1):
    """Draw a landmark dot with minimal processing for low latency."""
    cv2.circle(img, center, radius, color, thickness, cv2.LINE_AA)


def draw_hand(frame, lms, w, h, handedness_label):
    """Draw all finger threads + landmark dots for one hand."""
    # Draw connections per finger group
    for group, connections in HAND_CONNECTIONS.items():
        color = FINGER_COLORS[group]
        for (a, b) in connections:
            pt1 = landmark_px(lms[a], w, h)
            pt2 = landmark_px(lms[b], w, h)
            draw_glow_line(frame, pt1, pt2, color, thickness=2)

    # Draw landmark dots
    for lm in lms:
        px = landmark_px(lm, w, h)
        draw_glow_circle(frame, px, radius=4, color=LANDMARK_COLOR)

    # Label the hand (Left / Right)
    wrist = landmark_px(lms[0], w, h)
    label_pos = (wrist[0] - 30, wrist[1] + 30)
    cv2.putText(frame, handedness_label,
                label_pos, cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 1, cv2.LINE_AA)


def draw_hud(frame, fps, num_hands):
    """Overlay HUD information on the frame (minimal version for low latency)."""
    h, w = frame.shape[:2]

    # Minimal text overlay without semi-transparent bar (faster)
    cv2.putText(frame, f"FPS: {fps:>2}",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 255, 180), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Hands: {num_hands}",
                (110, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 180, 255), 1, cv2.LINE_AA)


def connect_dual_hands(frame, hand_landmarks_list, w, h):
    """
    When both hands are detected, draw interactive connecting lines.
    Connects corresponding fingers between both hands with animated effects.
    """
    if len(hand_landmarks_list) < 2:
        return
    
    left_hand = hand_landmarks_list[0]
    right_hand = hand_landmarks_list[1]
    
    # Connect corresponding landmark points between hands
    connect_points = [0, 4, 8, 12, 16, 20]  # Wrist + finger tips
    
    for point_idx in connect_points:
        pt1 = landmark_px(left_hand[point_idx], w, h)
        pt2 = landmark_px(right_hand[point_idx], w, h)
        
        # Draw connection line
        draw_glow_line(frame, pt1, pt2, DUAL_HAND_COLOR, thickness=1)
        
        # Draw interactive midpoint
        mid_x = (pt1[0] + pt2[0]) // 2
        mid_y = (pt1[1] + pt2[1]) // 2
        cv2.circle(frame, (mid_x, mid_y), 3, (255, 100, 200), -1)
    
    # Connect the palms more densely for interactive web effect
    palm_points = [0, 5, 9, 13, 17]  # Wrist and base of each finger
    for i in range(len(palm_points) - 1):
        pt1_l = landmark_px(left_hand[palm_points[i]], w, h)
        pt1_n = landmark_px(left_hand[palm_points[i + 1]], w, h)
        pt2_l = landmark_px(right_hand[palm_points[i]], w, h)
        pt2_n = landmark_px(right_hand[palm_points[i + 1]], w, h)
        
        # Cross-connect for web effect
        draw_glow_line(frame, pt1_l, pt2_n, DUAL_HAND_COLOR, thickness=1)
        draw_glow_line(frame, pt1_n, pt2_l, DUAL_HAND_COLOR, thickness=1)


# ─────────────────────────────────────────────
#  Background capture + processing thread
# ─────────────────────────────────────────────

def capture_loop():
    global latest_frame, stats

    # MediaPipe Tasks API Setup
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.55,  # Lowered for faster detection
        min_hand_presence_confidence=0.45,   # Lowered threshold
        min_tracking_confidence=0.45         # Lowered for faster tracking
    )
    
    landmarker = HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  800)   # Further reduced for maximum speed
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 450)  # Reduced from 540p
    cap.set(cv2.CAP_PROP_FPS, 60)  # Maximum FPS for reduced latency
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize buffer for real-time streaming
    # Optimize camera settings for reduced latency
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)  # Disable autofocus hunting
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)  # Enable auto exposure for stability

    fps_counter = 0
    fps_timer   = time.time()
    current_fps = 0
    frame_count = 0

    while True:
        t0 = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.001)
            continue

        # Flip for mirror view, convert to RGB for MediaPipe
        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Only detect every N frames to reduce latency
        num_hands = 0
        hand_landmarks_list = []
        
        if frame_count % (USE_FRAME_SKIP + 1) == 0:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            results = landmarker.detect(mp_image)

            if results.hand_landmarks:
                num_hands = len(results.hand_landmarks)
                hand_landmarks_list = results.hand_landmarks
                handedness_list = results.handedness
                
                for idx, hand_lms in enumerate(results.hand_landmarks):
                    label = results.handedness[idx][0].category_name
                    draw_hand(frame, hand_lms, w, h, label)
                
                # Draw interactive dual-hand connection when both hands detected
                if num_hands >= 2:
                    connect_dual_hands(frame, hand_landmarks_list, w, h)

        # FPS calculation
        fps_counter += 1
        frame_count += 1
        elapsed = time.time() - fps_timer
        if elapsed >= 1.0:
            current_fps = fps_counter
            fps_counter = 0
            fps_timer   = time.time()

        draw_hud(frame, current_fps, num_hands)

        latency = int((time.perf_counter() - t0) * 1000)

        # Encode to JPEG
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), FRAME_QUALITY]
        _, buf = cv2.imencode(".jpg", frame, encode_param)

        with frame_lock:
            latest_frame = buf.tobytes()
            stats["fps"]        = current_fps
            stats["hands"]      = num_hands
            stats["latency_ms"] = latency

    cap.release()
    landmarker.close()


# Start background thread
thread = threading.Thread(target=capture_loop, daemon=True)
thread.start()


# ─────────────────────────────────────────────
#  MJPEG generator
# ─────────────────────────────────────────────

def generate_mjpeg():
    """Yield multipart JPEG frames for MJPEG streaming."""
    last_frame = None
    while True:
        with frame_lock:
            frame = latest_frame

        if frame is None or frame == last_frame:
            time.sleep(0.001)  # Minimal sleep to prevent CPU spinning
            continue

        last_frame = frame
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        )


# ─────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_mjpeg(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/stats")
def get_stats():
    with frame_lock:
        return jsonify(stats)


if __name__ == "__main__":
    print("\n  Hand Tracker is running!")
    print("   Open your browser at  ->  http://127.0.0.1:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
