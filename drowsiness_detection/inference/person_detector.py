

import numpy as np
import torch
from typing import List, Tuple
from utils.logger import get_logger

log = get_logger(__name__)

# YOLOv8 auto-downloads the model on first run
try:
    from ultralytics import YOLO
    _YOLO_AVAILABLE = True
except ImportError:
    _YOLO_AVAILABLE = False
    log.warning("ultralytics not installed. Person detection disabled.")


class PersonDetector:
    """
    YOLOv8-based person detector.

    Parameters
    ----------
    model_path      : e.g. "yolov8n.pt" (auto-downloaded if not present)
    conf_threshold  : minimum confidence to keep a detection
    iou_threshold   : NMS IoU threshold
    person_class_id : COCO class ID for 'person' (0)
    device          : "cpu" | "cuda" | "mps" | "auto"
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.40,
        iou_threshold: float = 0.45,
        person_class_id: int = 0,
        device: str = "auto",
    ):
        if not _YOLO_AVAILABLE:
            raise RuntimeError("Install ultralytics:  pip install ultralytics")

        self.conf     = conf_threshold
        self.iou      = iou_threshold
        self.cls_id   = person_class_id

        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.device = device
        self.model  = YOLO(model_path)
        self.model.to(device)
        log.info(f"PersonDetector | model={model_path} | device={device} | "
                 f"conf={conf_threshold} | iou={iou_threshold}")

    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """
        Run inference on a single BGR frame.

        Returns
        -------
        List of (x1, y1, x2, y2, confidence) tuples for detected persons.
        Coordinates are clipped to the frame dimensions.
        """
        h, w = frame.shape[:2]
        results = self.model.predict(
            source  = frame,
            conf    = self.conf,
            iou     = self.iou,
            classes = [self.cls_id],
            verbose = False,
        )

        detections = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy())
                # Clip to frame
                x1 = max(0, int(x1))
                y1 = max(0, int(y1))
                x2 = min(w, int(x2))
                y2 = min(h, int(y2))
                if x2 > x1 and y2 > y1:
                    detections.append((x1, y1, x2, y2, conf))

        return detections
