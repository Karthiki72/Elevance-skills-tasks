"""
detector.py
------------
Core computer-vision logic for the Car Color Detection project.

Responsibilities:
  1. Load a YOLOv8 object-detection model (downloaded automatically on first run).
  2. Detect cars/buses/trucks and people in a frame.
  3. Classify each detected car's dominant color as "blue" or "other" using
     HSV color space + k-means clustering (robust to lighting / shadows / glare).
  4. Draw annotated rectangles:
        - RED rectangle  -> car classified as BLUE
        - BLUE rectangle -> car classified as any OTHER color
        - GREEN rectangle -> person
  5. Return counts: total cars, blue cars, other-color cars, people.
"""

import cv2
import numpy as np

# COCO class ids used by YOLOv8 pretrained weights
CAR_CLASSES = {2: "car", 5: "bus", 7: "truck"}
PERSON_CLASS = 0

_model = None  # cached model instance


def load_model(model_path: str = "yolov8n.pt"):
    """
    Loads (and caches) a YOLOv8 model.
    On first call, the 'ultralytics' library will automatically download the
    small pretrained weights file (yolov8n.pt, ~6MB) if it isn't already
    present locally. Requires an internet connection the first time only.
    """
    global _model
    if _model is None:
        from ultralytics import YOLO  # imported here so the GUI can start even
        _model = YOLO(model_path)      # if ultralytics isn't installed yet
    return _model


def classify_car_color(bgr_crop: np.ndarray) -> str:
    """
    Classifies the dominant color of a cropped car image as 'blue' or 'other'.

    Approach:
      - Crop to the central region of the bounding box to reduce contamination
        from road/background pixels near the edges.
      - Convert to HSV (Hue-Saturation-Value), which separates color (Hue)
        from brightness/shadow effects far better than raw BGR.
      - Discard very dark / very desaturated pixels (shadows, glass, glare).
      - Run k-means (k=3) to find the dominant color cluster.
      - If the dominant cluster's Hue falls in the blue range (roughly 90-135
        in OpenCV's 0-179 Hue scale) with reasonable saturation/value,
        classify as 'blue'; otherwise 'other'.
    """
    if bgr_crop is None or bgr_crop.size == 0:
        return "other"

    h, w = bgr_crop.shape[:2]
    y1, y2 = int(h * 0.25), int(h * 0.85)
    x1, x2 = int(w * 0.15), int(w * 0.85)
    region = bgr_crop[y1:y2, x1:x2]
    if region.size == 0:
        region = bgr_crop

    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    pixels = hsv.reshape(-1, 3).astype(np.float32)

    # Filter out shadows / near-white glare / near-black pixels
    mask = (pixels[:, 1] > 40) & (pixels[:, 2] > 40)
    filtered = pixels[mask]

    # If only a small sliver of pixels actually carry color information,
    # the car is effectively achromatic (white/black/silver/gray) and any
    # hue found in the leftover noisy pixels is meaningless - classify as
    # 'other' rather than letting a handful of noisy pixels decide it.
    saturated_fraction = filtered.shape[0] / max(pixels.shape[0], 1)
    if saturated_fraction < 0.15:
        return "other"
    if filtered.shape[0] < 3:
        return "other"

    k = min(3, filtered.shape[0])
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        filtered, k, None, criteria, 5, cv2.KMEANS_RANDOM_CENTERS
    )
    counts = np.bincount(labels.flatten())
    dominant = centers[np.argmax(counts)]
    hue, sat, val = dominant

    is_blue = (90 <= hue <= 135) and sat > 45 and val > 40
    return "blue" if is_blue else "other"


def detect_and_annotate(image_bgr: np.ndarray, model, conf: float = 0.35):
    """
    Runs detection on a single BGR image (numpy array) and returns:
        annotated_image (numpy array, BGR),
        summary (dict with car_count, blue_car_count, other_car_count, person_count)
    """
    results = model.predict(image_bgr, conf=conf, verbose=False)[0]
    annotated = image_bgr.copy()

    car_count = 0
    person_count = 0
    blue_count = 0
    other_count = 0

    for box in results.boxes:
        cls_id = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        x1, y1 = max(x1, 0), max(y1, 0)

        if cls_id in CAR_CLASSES:
            car_count += 1
            crop = image_bgr[y1:y2, x1:x2]
            color = classify_car_color(crop)

            if color == "blue":
                blue_count += 1
                rect_color = (0, 0, 255)   # RED (BGR) for blue cars
                label = "Blue Car"
            else:
                other_count += 1
                rect_color = (255, 0, 0)   # BLUE (BGR) for other-colored cars
                label = CAR_CLASSES[cls_id].capitalize()

            cv2.rectangle(annotated, (x1, y1), (x2, y2), rect_color, 2)
            cv2.putText(
                annotated, label, (x1, max(y1 - 8, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, rect_color, 2
            )

        elif cls_id == PERSON_CLASS:
            person_count += 1
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated, "Person", (x1, max(y1 - 8, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
            )

    summary = {
        "car_count": car_count,
        "blue_car_count": blue_count,
        "other_car_count": other_count,
        "person_count": person_count,
    }

    # Overlay a summary banner on the annotated image
    lines = [
        f"Cars: {car_count}  (Blue: {blue_count}, Other: {other_count})",
        f"People: {person_count}",
    ]
    for i, line in enumerate(lines):
        y = 25 + i * 25
        cv2.putText(annotated, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 0), 3, cv2.LINE_AA)   # black outline
        cv2.putText(annotated, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)  # white fill

    return annotated, summary
