

import cv2
import numpy as np
import os
import urllib.request
from typing import Optional, Tuple
from utils.logger import get_logger

log = get_logger(__name__)

# URLs for auto-download
_PROTO_URL  = "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt"
_MODEL_URL  = "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
_PROTO_PATH = "models/face_detector/deploy.prototxt"
_MODEL_PATH = "models/face_detector/res10_300x300_ssd_iter_140000.caffemodel"


def _download_if_missing():
    """Download the Caffe face detection model if not already present."""
    os.makedirs("models/face_detector", exist_ok=True)
    for url, path in [(_PROTO_URL, _PROTO_PATH), (_MODEL_URL, _MODEL_PATH)]:
        if not os.path.exists(path):
            log.info(f"Downloading face detector asset: {path}")
            try:
                urllib.request.urlretrieve(url, path)
                log.info(f"  Downloaded → {path}")
            except Exception as e:
                log.warning(f"  Download failed ({e}). Will use Haar cascade fallback.")


class FaceDetector:
    """
    Detects the largest/most-confident face within a BGR image region.

    Parameters
    ----------
    conf_threshold : minimum detection confidence (DNN mode)
    expand_ratio   : expand the detected face box by this fraction on each side
    proto_path     : path to DNN prototxt
    model_path     : path to DNN caffemodel
    """

    def __init__(
        self,
        conf_threshold: float = 0.5,
        expand_ratio: float   = 0.20,
        proto_path: str       = _PROTO_PATH,
        model_path: str       = _MODEL_PATH,
    ):
        self.conf    = conf_threshold
        self.expand  = expand_ratio
        self.use_dnn = False

        _download_if_missing()

        if os.path.exists(proto_path) and os.path.exists(model_path):
            try:
                self.net     = cv2.dnn.readNetFromCaffe(proto_path, model_path)
                self.use_dnn = True
                log.info("FaceDetector: using OpenCV DNN (res10 SSD)")
            except Exception as e:
                log.warning(f"Could not load DNN face model: {e}")

        if not self.use_dnn:
            # Fallback: Haar cascade (bundled with OpenCV)
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.cascade = cv2.CascadeClassifier(cascade_path)
            log.info("FaceDetector: using Haar cascade fallback")

    def detect(self, crop: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """
        Detect the most prominent face in *crop* (BGR).

        Returns
        -------
        (x1, y1, x2, y2) of the best face in *crop* coordinates,
        or None if no face is found.
        """
        h, w = crop.shape[:2]
        if h < 10 or w < 10:
            return None

        if self.use_dnn:
            return self._dnn_detect(crop, h, w)
        else:
            return self._haar_detect(crop)

    def _dnn_detect(self, crop, h, w):
        blob = cv2.dnn.blobFromImage(
            cv2.resize(crop, (300, 300)), 1.0,
            (300, 300), (104.0, 177.0, 123.0)
        )
        self.net.setInput(blob)
        dets = self.net.forward()

        best_conf, best_box = 0.0, None
        for i in range(dets.shape[2]):
            confidence = float(dets[0, 0, i, 2])
            if confidence < self.conf:
                continue
            x1 = max(0, int(dets[0, 0, i, 3] * w))
            y1 = max(0, int(dets[0, 0, i, 4] * h))
            x2 = min(w, int(dets[0, 0, i, 5] * w))
            y2 = min(h, int(dets[0, 0, i, 6] * h))
            if confidence > best_conf and x2 > x1 and y2 > y1:
                best_conf = confidence
                best_box  = (x1, y1, x2, y2)

        return self._expand(best_box, h, w) if best_box else None

    def _haar_detect(self, crop):
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )
        if len(faces) == 0:
            return None
        # Pick the largest face
        x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])
        return self._expand((x, y, x + fw, y + fh), *crop.shape[:2])

    def _expand(self, box, h, w):
        x1, y1, x2, y2 = box
        dx = int((x2 - x1) * self.expand)
        dy = int((y2 - y1) * self.expand)
        return (
            max(0, x1 - dx),
            max(0, y1 - dy),
            min(w, x2 + dx),
            min(h, y2 + dy),
        )

    def get_face_crop(
        self,
        frame: np.ndarray,
        person_box: Tuple[int, int, int, int],
    ) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
        """
        Crop the person region from *frame*, detect a face, and return:
          (face_BGR_crop, face_box_in_frame_coords) or (None, None).
        """
        px1, py1, px2, py2 = person_box
        person_crop = frame[py1:py2, px1:px2]

        face_in_crop = self.detect(person_crop)
        if face_in_crop is None:
            # Fall back: use the upper-third of the person box
            face_h = (py2 - py1) // 3
            face_in_crop = (0, 0, px2 - px1, face_h)

        fx1, fy1, fx2, fy2 = face_in_crop
        # Convert to full-frame coordinates
        face_box_global = (px1 + fx1, py1 + fy1, px1 + fx2, py1 + fy2)
        face_crop = frame[face_box_global[1]:face_box_global[3],
                          face_box_global[0]:face_box_global[2]]

        if face_crop.size == 0:
            return None, None

        return face_crop, face_box_global
