#!/usr/bin/env python3
"""
host_camera.py — feed the Mac's webcam into the Docker container.

Docker Desktop on macOS can't pass the built-in camera through, so run THIS on
the Mac (the host), natively, and point the container's body_tracker_node at it
via `camera_source`. No ROS needed on the host — just OpenCV.

Install once (on the Mac, NOT in the container):
    python3 -m pip install opencv-python

Two modes:

  stream   serve the live webcam as an MJPEG HTTP stream the container reads.
             python3 ros2_ws/tools/host_camera.py stream --port 8080
           then, inside the container:
             ros2 launch g1_upper_body_teleop teleop.launch.py \
                  camera_source:=http://host.docker.internal:8080/

  record   save a clip to replay later (mount the file into the container).
             python3 ros2_ws/tools/host_camera.py record --seconds 20 --out clip.mp4

  test     just open a preview window to confirm the camera + framing.
             python3 ros2_ws/tools/host_camera.py test

macOS will prompt for camera permission the first time — allow it for your
terminal app (System Settings > Privacy & Security > Camera).
"""

import argparse
import os
import sys
import tempfile
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    import cv2
    import numpy as np
except ImportError:
    sys.exit("OpenCV missing. On the Mac run:  python3 -m pip install opencv-python")


# --- optional on-camera skeleton overlay (MediaPipe Tasks) ----------------- #
_POSE_BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
               (11, 23), (12, 24), (23, 24)]
_POSE_JOINTS = [11, 12, 13, 14, 15, 16, 23, 24]
_HAND_BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
               (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15),
               (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
_MODELS = {
    "hand": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/1/hand_landmarker.task",
    "pose": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
}


class SkeletonOverlay:
    """Runs MediaPipe on the host and draws the pose + hands onto each frame."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision
        self.mp = mp
        cache = os.path.join(tempfile.gettempdir(), "mp_models")
        os.makedirs(cache, exist_ok=True)
        paths = {}
        for k, url in _MODELS.items():
            p = os.path.join(cache, os.path.basename(url))
            if not os.path.exists(p):
                print(f"downloading {k} model...")
                urllib.request.urlretrieve(url, p)
            paths[k] = p
        self.hand = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=paths["hand"]),
                running_mode=vision.RunningMode.IMAGE, num_hands=2))
        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=paths["pose"]),
                running_mode=vision.RunningMode.IMAGE, num_poses=1))

    def draw(self, frame):
        h, w = frame.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        pr = self.pose.detect(img)
        if pr.pose_landmarks:
            p = [(int(l.x * w), int(l.y * h)) for l in pr.pose_landmarks[0]]
            for a, b in _POSE_BONES:
                cv2.line(frame, p[a], p[b], (0, 255, 0), 3)
            for i in _POSE_JOINTS:
                cv2.circle(frame, p[i], 5, (0, 200, 0), -1)
        hr = self.hand.detect(img)
        for lms in hr.hand_landmarks:
            p = [(int(l.x * w), int(l.y * h)) for l in lms]
            for a, b in _HAND_BONES:
                cv2.line(frame, p[a], p[b], (255, 180, 0), 2)
            for pt in p:
                cv2.circle(frame, pt, 3, (255, 120, 0), -1)
        return frame


def make_overlay(enabled):
    if not enabled:
        return None
    try:
        ov = SkeletonOverlay()
        print("skeleton overlay ON (MediaPipe)")
        return ov
    except Exception as e:
        print(f"overlay disabled (mediapipe unavailable: {e}). "
              "On the Mac: python3 -m pip install mediapipe")
        return None


def open_cam(index, width, height):
    cap = cv2.VideoCapture(index)
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        sys.exit(f"could not open camera index {index}. Try --index 1, and check "
                 "macOS camera permission for your terminal.")
    return cap


class MJPEGHandler(BaseHTTPRequestHandler):
    cap = None          # shared VideoCapture, set before serving
    quality = 80
    overlay = None      # optional SkeletonOverlay

    def do_GET(self):
        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type",
                         "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        enc = [int(cv2.IMWRITE_JPEG_QUALITY), self.quality]
        try:
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    time.sleep(0.02)
                    continue
                if self.overlay is not None:
                    frame = self.overlay.draw(frame)
                ok, jpg = cv2.imencode(".jpg", frame, enc)
                if not ok:
                    continue
                buf = jpg.tobytes()
                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(buf)}\r\n\r\n".encode())
                self.wfile.write(buf)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass  # client (the container) disconnected; keep serving

    def log_message(self, *_):
        pass  # quiet


def cmd_stream(a):
    MJPEGHandler.cap = open_cam(a.index, a.width, a.height)
    MJPEGHandler.quality = a.quality
    MJPEGHandler.overlay = make_overlay(a.overlay)
    srv = ThreadingHTTPServer((a.host, a.port), MJPEGHandler)
    print(f"Streaming webcam {a.index} as MJPEG on http://{a.host}:{a.port}/")
    print("In the container use:")
    print(f"  camera_source:=http://host.docker.internal:{a.port}/")
    print("Ctrl-C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        MJPEGHandler.cap.release()


def cmd_record(a):
    cap = open_cam(a.index, a.width, a.height)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = int(a.seconds * fps)
    print(f"Recording {a.seconds:.0f}s ({n} frames) at {w}x{h}@{fps:.0f} -> {a.out}")
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
    writer.release()
    cap.release()
    print(f"Wrote {a.out}. Mount it into the container (add under compose "
          f"`volumes:`  - ./{a.out}:/{a.out}) and use camera_source:=/{a.out}")


def cmd_test(a):
    cap = open_cam(a.index, a.width, a.height)
    overlay = make_overlay(a.overlay)
    print("Preview window open. Press q to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if overlay is not None:
            frame = overlay.draw(frame)
        cv2.imshow("host_camera test (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description="Feed the Mac webcam to the container.")
    p.add_argument("--index", type=int, default=0, help="webcam device index")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    sub = p.add_subparsers(dest="mode", required=True)

    ps = sub.add_parser("stream", help="serve live MJPEG over HTTP")
    ps.add_argument("--host", default="0.0.0.0")
    ps.add_argument("--port", type=int, default=8080)
    ps.add_argument("--quality", type=int, default=80, help="JPEG quality 1-100")
    ps.add_argument("--overlay", action="store_true",
                    help="draw the tracked skeleton on the feed (needs mediapipe)")
    ps.set_defaults(func=cmd_stream)

    pr = sub.add_parser("record", help="record a clip to a file")
    pr.add_argument("--seconds", type=float, default=20.0)
    pr.add_argument("--out", default="clip.mp4")
    pr.set_defaults(func=cmd_record)

    pt = sub.add_parser("test", help="open a local preview window")
    pt.add_argument("--overlay", action="store_true",
                    help="draw the tracked skeleton on the preview (needs mediapipe)")
    pt.set_defaults(func=cmd_test)

    a = p.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
