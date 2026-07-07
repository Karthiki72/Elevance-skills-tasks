# Car Color Detection & Traffic Signal Counter

A desktop GUI app that detects cars at a traffic signal, classifies each car's
color, and counts cars and people in the scene.

**Rules implemented (as specified):**
- 🟥 **Red rectangle** → car detected as **blue**
- 🟦 **Blue rectangle** → car detected as **any other color**
- 🟩 **Green rectangle** → a person (pedestrian) in frame
- Live counters for total cars, blue cars, other-color cars, and people
- Works on a single image **or** a video file (frame-by-frame)

---

## 1. How it works

| Stage | Technique |
|---|---|
| Car / person detection | YOLOv8n (pretrained on COCO), via the `ultralytics` package |
| Color classification | Crop → HSV color space → k-means clustering to find the dominant color → hue-range check for "blue" |
| GUI | Python `tkinter` (built into Python — no extra install needed) |

The color classifier is deliberately robust to shadows, glare, and noise:
it discards low-saturation pixels (shadows/glass/glare), and if too few
pixels carry real color information (i.e. the car is white/black/silver/gray),
it correctly falls back to "other" instead of guessing.

---

## 2. Setup Instructions

### Step 1 — Install Python
Requires **Python 3.9+**. Check with:
```bash
python3 --version
```

### Step 2 — (Recommended) create a virtual environment
```bash
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
```

### Step 3 — Install dependencies
```bash
pip install -r requirements.txt
```

> **Linux users only:** `tkinter` sometimes isn't bundled with Python.
> If you get `ModuleNotFoundError: No module named 'tkinter'`, install it with:
> ```bash
> sudo apt-get install python3-tk
> ```

### Step 4 — First run downloads the model automatically
The first time you run the app, `ultralytics` will automatically download
the pretrained `yolov8n.pt` weights file (~6 MB) into the project folder.
**An internet connection is required for this one-time download only.**
After that, the app works fully offline.

---

## 3. Running the App

```bash
python main_gui.py
```

A window will open with:
1. **Open Image** — browse and preview any `.jpg / .jpeg / .png / .bmp` file.
2. **Run Detection** — runs the model on the loaded image and shows the
   annotated result (red/blue/green boxes) next to the original, along with
   the counts.
3. **Open Video** — browse and play a `.mp4 / .avi / .mov / .mkv` traffic
   clip; detection runs live on every frame with counts updating in real time.
4. **Stop Video** — stops video playback/processing at any time.

---

## 4. Project Files

```
car_color_detection/
├── main_gui.py       # Tkinter GUI application (entry point)
├── detector.py        # YOLO loading, color classification, drawing logic
├── requirements.txt   # Python dependencies
└── README.md           # This file
```

---

## 5. Tuning / Customization

- **Detection confidence:** change `conf=0.35` in `detector.detect_and_annotate()`
  (higher = fewer, more confident detections).
- **Blue hue range:** adjust the `90 <= hue <= 135` check inside
  `classify_car_color()` in `detector.py` if your camera's color balance is
  different (OpenCV Hue is on a 0–179 scale).
- **Bigger/more accurate model:** swap `yolov8n.pt` for `yolov8s.pt` or
  `yolov8m.pt` in `load_model()` inside `detector.py` for higher accuracy at
  the cost of speed (also auto-downloads on first use).

---

## 6. Troubleshooting

| Issue | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'ultralytics'` | Run `pip install -r requirements.txt` again |
| GUI window doesn't open / tkinter error | Install `python3-tk` (Linux) — see Step 3 above |
| Model download fails / times out | Check your internet connection; retry — the file is cached after first success |
| Video plays very slowly | Use a smaller model (`yolov8n.pt`, already default) or a lower-resolution video |
