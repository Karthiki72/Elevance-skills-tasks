# Animal Detection Model

A desktop GUI application that detects and classifies multiple animals in a
single image or video frame, distinguishes between species, highlights
**carnivorous animals in red** (all other animals in green), and shows a
pop-up with the number of carnivorous animals detected.

## Features

- **Image mode**: load a photo, run detection, preview the annotated result, save it.
- **Video mode**: load a video, process it frame-by-frame in the background
  (with a progress bar and cancel button), save the annotated output, and
  play it back inside the app.
- **Multi-animal, multi-species detection** in a single frame.
- **Carnivore highlighting**: cat / dog / bear boxes are drawn in red;
  bird / horse / sheep / cow / elephant / zebra / giraffe are drawn in green.
  (Edit `CARNIVORE_CLASS_NAMES` in `detector.py` if you want a different split.)
- **Pop-up summary** after every detection run, plus a live side-panel
  breakdown of counts per species.
- Adjustable confidence threshold, model size (speed vs. accuracy), and
  frame-skip rate for faster video processing.

## Setup

```bash
pip install -r requirements.txt
python app.py
```

The first time you run detection, `ultralytics` will automatically download
the pretrained YOLOv8 weights (a few MB to ~50MB depending on the model you
choose in the dropdown). This requires an internet connection just for that
first download; after that the weights are cached locally.

## How it works

- Detection is powered by **YOLOv8** (Ultralytics), pretrained on the COCO
  dataset, which recognises these animal classes out of the box: `bird`,
  `cat`, `dog`, `horse`, `sheep`, `cow`, `elephant`, `bear`, `zebra`,
  `giraffe`. Non-animal classes (person, car, chair, etc.) are filtered out.
- `cat`, `dog`, and `bear` are treated as "carnivorous" for this task; you
  can change that set in `detector.py`.
- For video, each carnivore count is reported two ways in the pop-up:
  - **Peak carnivores in a single frame** — the best estimate of how many
    distinct carnivorous animals actually appear in the video.
  - **Total carnivore detections across all frames** — a raw sum useful for
    diagnostics, but note it is *not* a count of unique animals (the same
    animal detected across many frames adds to this total each time).

## Files

- `app.py` — Tkinter GUI application (entry point).
- `detector.py` — detection engine: model loading, inference, drawing, and
  summary statistics. Reusable outside the GUI if you want to script it.
- `requirements.txt` — Python dependencies.

## Notes / customization

- To use a more accurate (but slower) model, pick a larger option in the
  "Model" dropdown (`yolov8n` → `yolov8s` → `yolov8m`).
- To speed up video processing, increase "Process every Nth frame" — this
  reuses the last frame's boxes in between detection frames.
- Want to train your own custom model instead of using the pretrained one
  (e.g. on a specific animal dataset)? Point `AnimalDetector(model_path=...)`
  in `detector.py` at your own `.pt` weights file trained with
  `yolo train data=your_data.yaml model=yolov8n.pt`, and keep the
  `ANIMAL_CLASS_NAMES` / `CARNIVORE_CLASS_NAMES` sets in sync with your
  dataset's class names.
