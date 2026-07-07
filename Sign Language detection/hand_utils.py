"""
hand_utils.py
-------------
Shared helper functions for hand-landmark extraction using MediaPipe's
Tasks API (HandLandmarker). Used by collect_data.py, train_model.py,
and app.py so all three scripts turn an image/frame into the SAME
feature vector format.

On first run this module downloads the small (~8 MB) hand landmark
model file from Google's model repository and caches it locally in
./models/hand_landmarker.task. This requires an internet connection
the first time only; after that it's loaded from disk.
"""

import os
import time
import urllib.request

import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "hand_landmarker.task")

NUM_LANDMARKS = 21
NUM_HANDS = 2
FEATURE_LENGTH = NUM_LANDMARKS * 3 * NUM_HANDS

# Standard 21-point MediaPipe hand skeleton connections, used for drawing.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index finger
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky finger
    (0, 17),                                 # palm base
]


def ensure_model_downloaded():
    """Downloads the hand_landmarker.task model file if not already cached."""
    if os.path.exists(MODEL_PATH):
        return MODEL_PATH
    os.makedirs(MODEL_DIR, exist_ok=True)
    print(f"Downloading hand landmark model to {MODEL_PATH} (first run only)...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as e:
        raise RuntimeError(
            f"Failed to download the hand landmark model automatically ({e}).\n"
            f"Please manually download it from:\n  {MODEL_URL}\n"
            f"and save it as: {MODEL_PATH}"
        )
    print("Model downloaded.")
    return MODEL_PATH


class HandDetector:
    """
    Thin wrapper around mediapipe's HandLandmarker Tasks API that
    supports both single-image mode and streaming video mode, and
    exposes a simple `.detect(frame_bgr)` method.
    """

    def __init__(self, mode="image", max_num_hands=2,
                 min_hand_detection_confidence=0.5,
                 min_tracking_confidence=0.5):
        model_path = ensure_model_downloaded()
        base_options = mp_python.BaseOptions(model_asset_path=model_path)

        running_mode = (
            mp_vision.RunningMode.IMAGE if mode == "image"
            else mp_vision.RunningMode.VIDEO
        )

        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=running_mode,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_hand_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.mode = mode
        self.landmarker = mp_vision.HandLandmarker.create_from_options(options)
        self._start_time = time.time()

    def detect(self, frame_bgr):
        """
        Runs detection on a BGR OpenCV frame.
        Returns a HandLandmarkerResult-like object with `.hand_landmarks`
        (a list of lists of landmarks, each with .x, .y, .z in [0,1]).
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self.mode == "image":
            return self.landmarker.detect(mp_image)
        else:
            timestamp_ms = int((time.time() - self._start_time) * 1000)
            return self.landmarker.detect_for_video(mp_image, timestamp_ms)

    def close(self):
        self.landmarker.close()


def get_hands_detector(mode="image", max_num_hands=2):
    """
    Factory used by the rest of the app.
    mode: "image" for single-image (upload tab / data collection stills)
          "video" for streaming webcam frames (real-time tab / live collection)
    """
    return HandDetector(mode=mode, max_num_hands=max_num_hands)


def normalize_landmarks(landmark_list):
    """
    Takes a list of (x, y, z) tuples for ONE hand and normalizes them:
      1. Translate so the wrist (landmark 0) is the origin.
      2. Scale so the largest coordinate distance is 1.
    This makes the feature vector invariant to hand position in the
    frame and to hand size / distance from camera, which greatly
    improves classifier accuracy and generalization.
    """
    pts = np.array(landmark_list, dtype=np.float32)
    wrist = pts[0].copy()
    pts -= wrist
    max_val = np.max(np.abs(pts)) if np.max(np.abs(pts)) > 0 else 1.0
    pts /= max_val
    return pts.flatten()


def extract_feature_vector(results):
    """
    Given a HandLandmarker result, build a fixed-length feature vector
    of size FEATURE_LENGTH (126).

    Slot 0-62   -> first detected hand (normalized x,y,z * 21)
    Slot 63-125 -> second detected hand (zeros if not present)

    Returns None if no hand was detected at all.
    """
    feature = np.zeros(FEATURE_LENGTH, dtype=np.float32)

    if not results or not results.hand_landmarks:
        return None

    for hand_idx, hand_landmarks in enumerate(results.hand_landmarks[:NUM_HANDS]):
        coords = [(lm.x, lm.y, lm.z) for lm in hand_landmarks]
        norm = normalize_landmarks(coords)
        start = hand_idx * NUM_LANDMARKS * 3
        feature[start:start + NUM_LANDMARKS * 3] = norm

    return feature


def draw_landmarks(frame, results):
    """Draws hand skeleton overlays on a BGR frame (for visual feedback)."""
    if not results or not results.hand_landmarks:
        return frame

    h, w = frame.shape[:2]
    for hand_landmarks in results.hand_landmarks:
        points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]

        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(frame, points[start_idx], points[end_idx], (0, 200, 0), 2)

        for (x, y) in points:
            cv2.circle(frame, (x, y), 4, (0, 100, 255), -1)

    return frame
