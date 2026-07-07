"""
utils/video_utils.py  —  Helpers for video I/O and frame sampling.
"""

import cv2
import os
import numpy as np
from typing import Iterator, Tuple, Optional
from utils.logger import get_logger

log = get_logger(__name__)

# Codec preference list for VideoWriter (tries each in order)
_CODECS = ["mp4v", "XVID", "MJPG"]


def get_video_writer(
    out_path: str,
    fps: float,
    width: int,
    height: int,
) -> cv2.VideoWriter:
    """
    Create a cv2.VideoWriter, trying multiple codecs until one works.
    The output container is always .mp4 or .avi depending on extension.
    """
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

    for codec in _CODECS:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        if writer.isOpened():
            log.info(f"VideoWriter opened with codec '{codec}' → {out_path}")
            return writer
        writer.release()

    raise RuntimeError(f"Could not open VideoWriter for path: {out_path}")


def frame_generator(
    source,                          # path str | int (webcam index)
    max_frames: Optional[int] = None,
) -> Iterator[Tuple[int, np.ndarray]]:
    """
    Yield (frame_idx, BGR frame) from a video file or webcam.

    Parameters
    ----------
    source     : file path or integer webcam index
    max_frames : stop after this many frames (None = unlimited)
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")

    idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            yield idx, frame
            idx += 1
            if max_frames is not None and idx >= max_frames:
                break
    finally:
        cap.release()


def get_video_properties(source) -> dict:
    """Return fps, width, height, frame_count for a video source."""
    cap = cv2.VideoCapture(source)
    props = {
        "fps":         cap.get(cv2.CAP_PROP_FPS) or 25.0,
        "width":  int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return props


def save_image(frame: np.ndarray, out_path: str) -> str:
    """Save a BGR numpy array as an image file. Returns the saved path."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, frame)
    log.info(f"Image saved → {out_path}")
    return out_path
