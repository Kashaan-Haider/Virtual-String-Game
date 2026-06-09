# 🖐 Hand Tracker — Neon Vision

Real-time hand tracking streamed live to your browser using **Python**, **MediaPipe**, **OpenCV**, and **Flask**.

---

## 📸 Features

- **Dual-hand tracking** — up to 2 hands, 21 landmarks each
- **Glowing neon threads** — each finger group rendered in a distinct neon color
- **MJPEG streaming** — low-latency live feed straight to your browser
- **Live HUD** — FPS, hand count, and processing latency updated every 500 ms
- **Snapshot button** — download any frame as a JPEG
- **Fullscreen mode** — press `F` or click the button
- **Auto-reconnect** — browser recovers if the stream drops

---

## 🗂 Project Structure

```
handTracker/
├── app.py               ← Flask server + OpenCV + MediaPipe pipeline
├── requirements.txt     ← Python dependencies
├── README.md
└── templates/
    └── index.html       ← Dark neon web UI
```

---

## ⚙️ Installation

### 1. (Recommended) Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** MediaPipe requires Python 3.8–3.12. Make sure your Python version is compatible.

---

## 🚀 Run

```bash
python app.py
```

Then open your browser at:

```
http://127.0.0.1:5000
```

---

## 🎨 Neon Color Guide

| Finger Group | Color |
|---|---|
| Thumb | 🟠 Neon Orange |
| Index | 🟢 Neon Green |
| Middle | 🟣 Neon Magenta |
| Ring | 🔵 Neon Cyan |
| Pinky | 🔴 Neon Red-Orange |
| Palm / Wrist | 🟡 Neon Aqua |

---

## ⌨️ Keyboard Shortcuts

| Key | Action |
|---|---|
| `F` | Toggle fullscreen |
| `S` | Save snapshot |

---

## 🔧 Configuration (in `app.py`)

| Constant | Default | Description |
|---|---|---|
| `GLOW_LAYERS` | `4` | Number of blur passes per glow (higher = softer glow) |
| `FRAME_QUALITY` | `80` | JPEG quality 0–100 (lower = faster streaming) |
| `max_num_hands` | `2` | Max simultaneous hands tracked |
| `min_detection_confidence` | `0.65` | MediaPipe detection threshold |
| `min_tracking_confidence` | `0.55` | MediaPipe tracking threshold |

---

## 🚀 Bonus Upgrade Ideas

### 1. WebSocket Streaming (lower latency)
Replace MJPEG with `flask-sock` + binary WebSocket frames:
```python
pip install flask-sock
```
Send each frame as binary over a WebSocket instead of multipart HTTP. Reduces overhead and achieves near-true real-time.

### 2. Gesture-Based Controls
Detect gestures (e.g., pinch, open palm, peace sign) by measuring distances between landmarks:
```python
# Pinch = thumb tip (4) close to index tip (8)
dist = math.hypot(lms[4].x - lms[8].x, lms[4].y - lms[8].y)
if dist < 0.05:
    trigger_action()
```

### 3. Multiplayer / Network Hand Sharing
Use `socket.io` (python-socketio) to broadcast hand landmark JSON payloads to multiple connected browsers. Renders both local and remote hands simultaneously.

### 4. Particle Trails & AR Effects
```python
# Keep a deque of previous fingertip positions
from collections import deque
trails = {i: deque(maxlen=20) for i in range(21)}

# Each frame, draw fading lines through the trail
for i, pos in enumerate(trails[8]):   # index fingertip
    alpha = i / len(trails[8])
    cv2.circle(frame, pos, int(alpha * 6), (0, 255, 150), -1)
```

### 5. 3D Depth Estimation
Use `mediapipe.solutions.hands` `z` coordinate (relative depth) to modulate glow intensity — closer = brighter, further = dimmer.

---

## 📦 Tech Stack

| Component | Library |
|---|---|
| Webcam capture | OpenCV |
| Hand tracking | MediaPipe Hands |
| Glow rendering | OpenCV + NumPy |
| Web server | Flask |
| Streaming | MJPEG (multipart HTTP) |
| Frontend | Vanilla HTML / CSS / JS |

---

## 📝 License

MIT — free to use, modify, and share.
