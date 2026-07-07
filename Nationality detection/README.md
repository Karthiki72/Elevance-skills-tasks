# Nationality-Aware Emotion Detection

A Streamlit GUI app that takes an uploaded face image and predicts:

| Predicted category | Attributes shown |
|---|---|
| Indian | Age, Dress Colour, Emotion |
| United States | Age, Emotion |
| African | Dress Colour, Emotion |
| Other | Nationality, Emotion |

## ⚠️ Important caveat (read before presenting this project)

Nationality/citizenship is not something a face image can reveal — it's a
legal status, not a visual feature. Under the hood this app uses
[DeepFace](https://github.com/serengil/deepface)'s pretrained **"race"**
classifier (categories: Indian, Black, White, Asian, Middle Eastern, Latino
Hispanic), and maps that to the four "nationality" buckets requested:

- `Indian` → "Indian"
- `Black`  → "African"
- `White`  → "United States" (a simplification — many nationalities have
  people whom this classifier labels "White")
- Everything else → "Other"

This is a reasonable approach for a course/assignment-style demo, but it
should be described accurately as an **appearance/ethnicity classifier**
used as a proxy, not as a genuine nationality-detection system.

## How it works

1. **Face + attribute analysis** — `DeepFace.analyze()` runs a face detector
   and three pretrained CNNs to get `age`, `dominant_emotion`,
   `dominant_race`, and the face bounding box.
2. **Nationality bucket** — the race label is mapped to one of the four
   categories above.
3. **Dress colour** (only computed when needed) — the region just below the
   detected face box is cropped as an approximate "torso" area, clustered
   into 3 colours with K-Means, and the largest cluster's colour is matched
   to the nearest named colour (Red, Blue, Black, White, etc.).
4. **GUI** — Streamlit shows an image preview on the left and the computed
   attributes as metric cards on the right.

## Setup & Run Instructions

### 1. Prerequisites
- Python 3.9–3.11 recommended
- Internet connection on first run (DeepFace downloads pretrained model
  weights the first time each model is used, then caches them locally in
  `~/.deepface`)

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

### 5. Use it
- Streamlit will print a local URL, typically `http://localhost:8501`.
  Open it in your browser.
- Upload a `.jpg`/`.jpeg`/`.png` face photo — a preview appears on the left.
- Click **Analyze**. Results appear on the right as metric cards.
- The first analysis will be slower (models are being downloaded/loaded);
  subsequent runs are much faster.

## Notes / Limitations

- Works best on clear, front-facing, well-lit single-face photos.
- If no face is detected, DeepFace is configured with
  `enforce_detection=False` so it will still attempt a best-effort
  prediction rather than crashing — but accuracy will be low.
- Dress-colour detection is a heuristic (crop below the face + K-Means) and
  can be thrown off by backgrounds, jackets vs. shirts, patterns, etc. For a
  more robust version, integrate a person/clothing segmentation model
  (e.g., a lightweight U-Net or Mediapipe Selfie/Body segmentation) before
  clustering colours.
- The "race"→"nationality" mapping is a simplification made purely to match
  the four buckets in the assignment brief — see the caveat above.
