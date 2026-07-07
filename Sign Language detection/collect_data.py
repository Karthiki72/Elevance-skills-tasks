"""
collect_data.py
----------------
Step 1 of the pipeline: build your OWN training dataset for the sign
words you choose, using your webcam.

Usage:
    python collect_data.py --labels hello,thanks,yes,no,iloveyou --samples 200

For each label, a window opens showing your webcam feed. Press:
    's'  -> start/resume capturing samples for the current label
    'p'  -> pause capturing
    'n'  -> skip to next label early
    'q'  -> quit the whole script

Captured hand-landmark feature vectors are appended to data/dataset.csv,
which train_model.py will later use.

Tips for good accuracy:
  - Capture at least 150-300 samples per sign.
  - Vary hand position, angle, and distance from camera slightly
    while capturing, so the model generalizes instead of memorizing
    one exact pose.
  - Keep lighting reasonably consistent and your hand fully in frame.
  - If a sign uses two hands (e.g. "thanks" in some sign systems),
    keep both hands visible.
"""

import argparse
import csv
import os
import time

import cv2

from hand_utils import get_hands_detector, extract_feature_vector, draw_landmarks, FEATURE_LENGTH

DATA_DIR = "data"
DATASET_PATH = os.path.join(DATA_DIR, "dataset.csv")


def ensure_dataset_file():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(DATASET_PATH):
        with open(DATASET_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            header = [f"f{i}" for i in range(FEATURE_LENGTH)] + ["label"]
            writer.writerow(header)


def collect(labels, samples_per_label, camera_index=0):
    ensure_dataset_file()
    hands = get_hands_detector(mode="video", max_num_hands=2)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            "Could not open webcam. Check --camera-index, and that no other "
            "application is using the camera."
        )

    for label in labels:
        print(f"\n=== Collecting for label: '{label}' ===")
        print("Press 's' to start capturing, 'p' to pause, 'n' for next label, 'q' to quit.")
        count = 0
        capturing = False

        with open(DATASET_PATH, "a", newline="") as f:
            writer = csv.writer(f)

            while count < samples_per_label:
                ret, frame = cap.read()
                if not ret:
                    print("Warning: failed to read frame from webcam.")
                    continue

                frame = cv2.flip(frame, 1)
                results = hands.detect(frame)
                frame = draw_landmarks(frame, results)

                feature = extract_feature_vector(results)

                if capturing and feature is not None:
                    writer.writerow(list(feature) + [label])
                    count += 1
                    time.sleep(0.03)  # slight delay so samples aren't near-duplicates

                status = "CAPTURING" if capturing else "PAUSED"
                color = (0, 255, 0) if capturing else (0, 0, 255)
                cv2.putText(frame, f"Label: {label}  [{status}]", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.putText(frame, f"Samples: {count}/{samples_per_label}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                cv2.putText(frame, "s=start p=pause n=next q=quit", (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

                cv2.imshow("Data Collection - Sign Language", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('s'):
                    capturing = True
                elif key == ord('p'):
                    capturing = False
                elif key == ord('n'):
                    break
                elif key == ord('q'):
                    cap.release()
                    cv2.destroyAllWindows()
                    print("Quit early. Progress so far has been saved.")
                    return

        print(f"Finished '{label}' with {count} samples.")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nAll done! Dataset saved to {DATASET_PATH}")
    print("Next step: python train_model.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect hand-landmark training data for sign words.")
    parser.add_argument("--labels", type=str, required=True,
                         help="Comma-separated list of sign words to record, e.g. hello,thanks,yes,no")
    parser.add_argument("--samples", type=int, default=200,
                         help="Number of samples to capture per label (default: 200)")
    parser.add_argument("--camera-index", type=int, default=0,
                         help="Webcam device index (default: 0)")
    args = parser.parse_args()

    label_list = [l.strip() for l in args.labels.split(",") if l.strip()]
    if not label_list:
        raise ValueError("Please provide at least one label via --labels")

    collect(label_list, args.samples, args.camera_index)
