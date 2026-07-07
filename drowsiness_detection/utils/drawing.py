"""
utils/drawing.py  —  OpenCV drawing helpers.

All draw_* functions operate in-place on a BGR numpy array and return it
so calls can be chained.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


# ── Colour palette ────────────────────────────────────────────────────────────
GREEN = (0, 200, 0)      # Awake
RED   = (0, 0, 220)      # Sleeping
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
YELLOW = (0, 215, 255)


def _put_label(
    frame: np.ndarray,
    text: str,
    x: int,
    y: int,
    font_scale: float = 0.55,
    color: Tuple[int, int, int] = WHITE,
    bg_color: Optional[Tuple[int, int, int]] = BLACK,
    thickness: int = 1,
) -> np.ndarray:
    """Draw text with an optional filled background rectangle."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    if bg_color is not None:
        # Draw filled rectangle slightly larger than the text
        cv2.rectangle(
            frame,
            (x, y - th - baseline - 2),
            (x + tw + 4, y + baseline),
            bg_color,
            cv2.FILLED,
        )

    cv2.putText(frame, text, (x + 2, y - baseline), font, font_scale, color, thickness, cv2.LINE_AA)
    return frame


def draw_person(
    frame: np.ndarray,
    box: Tuple[int, int, int, int],   # x1, y1, x2, y2
    state: str,                         # "Awake" | "Sleeping"
    age: Optional[float],
    conf: float,
    person_id: int,
) -> np.ndarray:
    """
    Draw a coloured bounding box around a person with state, age, and ID label.

    Green  → Awake
    Red    → Sleeping
    """
    x1, y1, x2, y2 = box
    color = GREEN if state == "Awake" else RED

    # Main bounding box (thickness 2)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Build label string
    age_str = f"Age≈{age:.0f}" if age is not None else "Age:?"
    label = f"#{person_id} {state} | {age_str} | {conf:.0%}"

    _put_label(frame, label, x1, y1, color=color, bg_color=BLACK)

    return frame


def draw_face_box(
    frame: np.ndarray,
    box: Tuple[int, int, int, int],
    color: Tuple[int, int, int] = YELLOW,
) -> np.ndarray:
    """Draw a thin rectangle around the detected face."""
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
    return frame


def draw_hud(
    frame: np.ndarray,
    total_people: int,
    total_sleeping: int,
) -> np.ndarray:
    """
    Draw a semi-transparent HUD in the top-left corner showing counts.
    """
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Background pill
    cv2.rectangle(overlay, (8, 8), (270, 68), BLACK, cv2.FILLED)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    _put_label(frame, f"People detected : {total_people}", 12, 32,
               color=WHITE, bg_color=None, font_scale=0.6)
    sleeping_color = RED if total_sleeping > 0 else GREEN
    _put_label(frame, f"Sleeping        : {total_sleeping}", 12, 60,
               color=sleeping_color, bg_color=None, font_scale=0.6)

    return frame


def resize_for_display(
    frame: np.ndarray,
    max_w: int = 960,
    max_h: int = 720,
) -> np.ndarray:
    """Downscale frame to fit within max_w × max_h while preserving aspect ratio."""
    h, w = frame.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        new_w, new_h = int(w * scale), int(h * scale)
        frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return frame
