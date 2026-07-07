# Multi-Person Drowsiness Detection System

A production-quality AI system that detects multiple people, classifies each as Awake/Sleeping,
and predicts their age — all in real time from webcam, video, or image input.

---

## Project Structure

```
drowsiness_detection/
├── configs/
│   └── config.yaml              # Central config for all hyperparameters & paths
├── datasets/
│   ├── drowsiness/              # Place merged drowsiness dataset here
│   ├── age/                     # Place UTKFace dataset here
│   └── scripts/
│       ├── prepare_drowsiness.py
│       └── prepare_age.py
├── models/
│   ├── drowsiness_model.py      # CNN classifier (Awake / Sleeping)
│   └── age_model.py             # CNN regressor for age prediction
├── training/
│   ├── train_drowsiness.py
│   └── train_age.py
├── inference/
│   ├── person_detector.py       # YOLOv8 person detection wrapper
│   ├── face_detector.py         # OpenCV / MediaPipe face detection
│   ├── drowsiness_classifier.py
│   ├── age_predictor.py
│   └── pipeline.py              # Orchestrates the full inference pipeline
├── gui/
│   └── main_window.py           # PyQt6 GUI
├── utils/
│   ├── video_utils.py
│   ├── drawing.py
│   └── logger.py
├── outputs/
│   ├── images/
│   └── videos/
├── checkpoints/                 # Saved model weights
├── logs/                        # Training logs
├── requirements.txt
└── main.py                      # Entry point
```

---

## Step-by-Step Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Datasets

#### Drowsiness Detection (merge all four):
- **NTHU Driver Drowsiness Detection Dataset** — https://cv.cs.nthu.edu.tw/php/callforpaper/datasets/DDD/
- **YawDD** — https://ieee-dataport.org/open-access/yawdd-yawning-detection-dataset
- **CEW (Closed Eyes in the Wild)** — http://parnec.nuaa.edu.cn/xtan/data/ClosedEyeDatabases.html
- **MRL Eye Dataset** — http://mrl.cs.vsb.cz/eyedataset

  Place all images inside:
  ```
  datasets/drowsiness/awake/     ← open-eye / awake frames
  datasets/drowsiness/sleeping/  ← closed-eye / drowsy frames
  ```

  Then run the preparation script:
  ```bash
  python datasets/scripts/prepare_drowsiness.py
  ```

#### Age Prediction:
- **UTKFace** — https://susanqq.github.io/UTKFace/
  Download the "Aligned&Cropped Faces" zip and extract into:
  ```
  datasets/age/UTKFace/
  ```
  Then run:
  ```bash
  python datasets/scripts/prepare_age.py
  ```

### 3. Train the Drowsiness Model

```bash
python training/train_drowsiness.py
```

Checkpoints saved to `checkpoints/drowsiness_best.pth`.
Logs written to `logs/drowsiness_training.log`.

### 4. Train the Age Model

```bash
python training/train_age.py
```

Checkpoints saved to `checkpoints/age_best.pth`.

### 5. Run the Application

```bash
python main.py
```

---

## Notes

- Person detection uses **YOLOv8n** (auto-downloaded by `ultralytics` on first run).
- Face detection uses **OpenCV's DNN face detector** (res10_300x300 SSD).
- Both custom models use a **MobileNetV3-Small** backbone for speed.
- The GUI is built with **PyQt6** and supports Image / Video / Webcam modes.
- Bounding boxes: **Green = Awake**, **Red = Sleeping**.
- A popup alert fires whenever sleeping people are detected.
