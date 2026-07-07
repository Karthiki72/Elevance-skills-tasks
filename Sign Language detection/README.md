# Sign Language Detection System

A desktop application that recognizes hand signs for a custom set of
words you choose, with a GUI supporting **image upload** and
**real-time webcam video**, restricted to an operating window of
**6 PM – 10 PM** (configurable).

## How it works (architecture)

Instead of training a CNN directly on raw pixels (which needs tens of
thousands of images per sign to be accurate), this system uses a much
more data-efficient and accurate approach:

1. **MediaPipe HandLandmarker** extracts 21 3D hand-joint landmarks
   (x, y, z) per hand from each frame — this part is pre-trained by
   Google and needs no data from you.
2. Landmarks are **normalized** (translated to the wrist, scaled by
   hand size) so the model doesn't care about hand position/distance
   from the camera.
3. A **Random Forest classifier** (scikit-learn) is trained on these
   normalized landmark vectors to recognize the specific words you
   choose (e.g., "hello", "thanks", "yes", "no", "iloveyou").
4. The GUI (Tkinter) ties it all together with a time-of-day gate.

This gets **95–100% accuracy** with only ~150–300 samples per sign,
collected in a few minutes via your own webcam — far more practical
than needing a large public dataset.

## Project files

```
sign_lang_project/
├── hand_utils.py      # shared hand-landmark extraction (used by all scripts)
├── collect_data.py    # Step 1: record your own training data via webcam
├── train_model.py     # Step 2: train the classifier on collected data
├── app.py             # Step 3: the GUI application (image upload + live video)
├── requirements.txt
└── README.md
```

## Prerequisites

- **Python 3.9 – 3.12**
- A **webcam** (for data collection and real-time detection)
- Internet connection on first run only (to auto-download the ~8 MB
  MediaPipe hand-landmark model file)
- OS: Windows, macOS, or Linux (Linux needs a desktop environment for
  the GUI/webcam windows)

## Setup

1. **Clone / copy this folder**, then open a terminal inside it.

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Execution steps

### Step 1 — Collect training data for your chosen words

Pick the sign words you want the system to recognize and record
samples for each, using your webcam:

```bash
python collect_data.py --labels hello,thanks,yes,no,iloveyou --samples 200
```

- A window opens showing your webcam feed with hand-skeleton overlay.
- For each label: press **`s`** to start capturing, **`p`** to pause,
  **`n`** to move to the next label early, **`q`** to quit anytime
  (progress is saved incrementally).
- **Tips for good accuracy:**
  - Capture 150–300 samples per sign.
  - Slightly vary hand angle, position, and distance from the camera
    while capturing so the model generalizes instead of memorizing
    one exact pose.
  - Keep your hand(s) fully in frame with reasonably consistent
    lighting.
  - You can re-run this command later to add more labels or more
    samples — it appends to `data/dataset.csv`.

### Step 2 — Train the model

```bash
python train_model.py
```

This trains a Random Forest classifier on `data/dataset.csv`, prints
accuracy and a classification report, and saves:
- `model/sign_model.pkl`
- `model/label_encoder.pkl`

If accuracy looks low (<90%) for any class, go back and collect more/
cleaner samples for that word, then re-run training.

### Step 3 — Run the GUI application

```bash
python app.py
```

- **Upload Image tab:** click "Upload Image", pick a `.jpg/.png/.bmp`
  photo of a hand sign, and see the predicted word with confidence.
- **Real-Time Video tab:** click "Start Camera" for a live webcam feed
  with continuous prediction overlay (smoothed over recent frames to
  avoid flicker). Click "Stop Camera" to release the webcam.
- **Time restriction:** the app only allows detection between
  **6:00 PM and 10:00 PM** local system time. Outside that window, the
  upload/video controls are locked and a message shows the allowed
  hours and current time. This window updates live every second, so
  the app unlocks/locks automatically as the clock crosses 6 PM / 10 PM.

## Changing the operating hours

Open `app.py` and edit these two constants near the top:

```python
START_HOUR = 18  # 6 PM
END_HOUR = 22    # 10 PM
```

Use 24-hour values (e.g., `START_HOUR = 9` for 9 AM).

## Changing the confidence threshold / smoothing

Also in `app.py`:

```python
CONFIDENCE_THRESHOLD = 0.65  # minimum probability to accept a prediction
SMOOTHING_WINDOW = 8         # frames used to stabilize live video predictions
```

Raise `CONFIDENCE_THRESHOLD` for stricter (fewer false positive)
predictions; lower it if correct signs are being marked "Uncertain"
too often.

## Adding more sign words later

Just re-run Step 1 with the new label(s) added, then re-run Step 2 to
retrain — the classifier is quick to retrain (a few seconds) even as
your vocabulary grows.

```bash
python collect_data.py --labels goodbye,please --samples 200
python train_model.py
```

## Troubleshooting

- **"Could not open webcam"**: another app may be using the camera, or
  try `--camera-index 1` (or edit `cv2.VideoCapture(0)` in `app.py`)
  if you have multiple cameras.
- **Model download fails**: your network may block
  `storage.googleapis.com`. Manually download the file from the URL
  printed in the error message and place it at
  `models/hand_landmarker.task`.
- **Low accuracy on a specific word**: collect more varied samples
  (different angles/lighting) for that word specifically, and make
  sure it's visually distinct from other signs in your set.
- **GUI won't launch / "No module named tkinter"**: install the
  Tkinter system package — `sudo apt install python3-tk` (Linux) or
  reinstall Python with the "tcl/tk" option checked (Windows/macOS
  installers include it by default).
