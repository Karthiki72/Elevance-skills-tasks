"""
detector.py
Core animal-detection engine built on a pretrained YOLOv8 model (COCO weights).

Responsibilities:
  - Load the pretrained model
  - Run detection on a single frame/image, restricted to animal classes
  - Classify each detected animal as "carnivore" or "other"
  - Draw annotated bounding boxes (red = carnivore, green = other animal)
  - Provide per-frame and per-video summary statistics
"""

import cv2
import numpy as np

# ----------------------------------------------------------------------
# Class configuration
# ----------------------------------------------------------------------
# COCO class ids/names for animals that the default YOLOv8 pretrained
# weights already recognise. (COCO does not include every real-world
# species, but this covers all animal classes the base model supports.)
ANIMAL_CLASS_NAMES = {
    "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe",
}

# Species considered carnivorous for the purposes of this task.
# (cat/dog are technically omnivorous in diet but are conventionally
# grouped with carnivora; bear covers the large carnivorous mammal
# class recognised by COCO.) Edit this set to change behaviour.
CARNIVORE_CLASS_NAMES = {"cat", "dog", "bear"}

COLOR_CARNIVORE = (0, 0, 255)      # BGR red
COLOR_OTHER_ANIMAL = (0, 170, 0)   # BGR green
COLOR_TEXT_BG_ALPHA = 0.55


class Detection:
    """Simple container for a single detected animal."""

    __slots__ = ("label", "conf", "box", "is_carnivore")

    def __init__(self, label, conf, box, is_carnivore):
        self.label = label
        self.conf = conf
        self.box = box  # (x1, y1, x2, y2)
        self.is_carnivore = is_carnivore


class AnimalDetector:
    def __init__(self, model_path="yolov8n.pt", conf_threshold=0.4, iou_threshold=0.45):
        # Imported lazily so the GUI can start and show a friendly message
        # even if ultralytics / weights are not yet available.
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        # Map class name -> class id for the classes this model knows about
        self.name_to_id = {v: k for k, v in self.model.names.items()}
        self.animal_class_ids = [
            self.name_to_id[name] for name in ANIMAL_CLASS_NAMES if name in self.name_to_id
        ]

        if not self.animal_class_ids:
            raise RuntimeError(
                "The loaded model does not expose any of the expected animal "
                "classes. Make sure you are using a COCO-pretrained YOLO model."
            )

    # ------------------------------------------------------------------
    def detect(self, frame_bgr):
        """Run detection on a single BGR frame (numpy array).

        Returns a list of Detection objects (animals only).
        """
        results = self.model.predict(
            source=frame_bgr,
            classes=self.animal_class_ids,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
        )

        detections = []
        if not results:
            return detections

        result = results[0]
        if result.boxes is None:
            return detections

        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = self.model.names[cls_id]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            is_carnivore = label in CARNIVORE_CLASS_NAMES
            detections.append(
                Detection(label, conf, (int(x1), int(y1), int(x2), int(y2)), is_carnivore)
            )
        return detections

    # ------------------------------------------------------------------
    @staticmethod
    def annotate(frame_bgr, detections):
        """Draw bounding boxes + labels on a copy of the frame and return it."""
        out = frame_bgr.copy()
        for det in detections:
            x1, y1, x2, y2 = det.box
            color = COLOR_CARNIVORE if det.is_carnivore else COLOR_OTHER_ANIMAL
            thickness = 3 if det.is_carnivore else 2
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

            tag = "CARNIVORE" if det.is_carnivore else "animal"
            text = f"{det.label} {det.conf * 100:.0f}% [{tag}]"
            (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty1 = max(0, y1 - th - baseline - 6)
            overlay = out.copy()
            cv2.rectangle(overlay, (x1, ty1), (x1 + tw + 6, ty1 + th + baseline + 6), color, -1)
            cv2.addWeighted(overlay, COLOR_TEXT_BG_ALPHA, out, 1 - COLOR_TEXT_BG_ALPHA, 0, out)
            cv2.putText(
                out, text, (x1 + 3, ty1 + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
            )
        return out

    @staticmethod
    def summarize(detections):
        """Return (total_animals, carnivore_count, per_species_counts dict)."""
        per_species = {}
        carnivore_count = 0
        for det in detections:
            per_species[det.label] = per_species.get(det.label, 0) + 1
            if det.is_carnivore:
                carnivore_count += 1
        return len(detections), carnivore_count, per_species
