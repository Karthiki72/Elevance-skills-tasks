"""
Nationality-Aware Emotion Detection App
----------------------------------------
IMPORTANT CAVEAT:
"Nationality" cannot actually be determined from a face image - it is a legal/
citizenship status, not a visual trait. What this app really predicts is a
broad appearance/ethnicity category (Indian / Black-African-appearing /
White / Other) using DeepFace's "race" classifier, and uses that as a stand-in
for the four nationality buckets requested in the assignment brief. This
should be clearly disclosed to anyone viewing a demo of this project.

Pipeline per uploaded image:
    1. DeepFace.analyze() -> age, dominant_emotion, dominant_race, face region
    2. dominant_race is mapped to one of: Indian / United States / African / Other
    3. Depending on the bucket, additional attributes are computed:
         - Indian         -> age, dress colour, emotion
         - United States  -> age, emotion
         - African        -> emotion, dress colour
         - Other          -> nationality, emotion
    4. Dress colour is estimated by cropping the torso region (just below the
       detected face box) and finding the dominant colour via K-Means.
"""

import numpy as np
import cv2
import streamlit as st
from PIL import Image
from sklearn.cluster import KMeans
from deepface import DeepFace

st.set_page_config(page_title="Nationality & Emotion Detector", layout="wide")

# ----------------------------------------------------------------------
# Colour naming utilities
# ----------------------------------------------------------------------
COLOR_NAMES = {
    "Black": (0, 0, 0), "White": (255, 255, 255), "Gray": (128, 128, 128),
    "Red": (255, 0, 0), "Maroon": (128, 0, 0), "Pink": (255, 192, 203),
    "Orange": (255, 165, 0), "Yellow": (255, 255, 0), "Brown": (139, 69, 19),
    "Green": (0, 128, 0), "Olive": (128, 128, 0), "Blue": (0, 0, 255),
    "Navy": (0, 0, 128), "Sky Blue": (135, 206, 235), "Purple": (128, 0, 128),
    "Beige": (245, 245, 220), "Cream": (255, 253, 208),
}


def closest_color_name(rgb):
    r, g, b = rgb
    best_name, best_dist = "Unknown", float("inf")
    for name, (cr, cg, cb) in COLOR_NAMES.items():
        dist = (r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


def get_dominant_dress_color(img_bgr, face_region):
    """Approximate the torso as the region below/around the detected face
    box, then find its dominant colour with K-Means clustering."""
    h_img, w_img = img_bgr.shape[:2]
    x, y, w, h = face_region["x"], face_region["y"], face_region["w"], face_region["h"]

    y1 = min(h_img - 1, y + int(h * 1.1))
    y2 = min(h_img, y + int(h * 3.0))
    x1 = max(0, x - int(w * 0.3))
    x2 = min(w_img, x + w + int(w * 0.3))

    if y2 <= y1 or x2 <= x1:
        return "Unknown"

    crop = img_bgr[y1:y2, x1:x2]
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pixels = crop_rgb.reshape(-1, 3)

    if len(pixels) < 10:
        return "Unknown"

    # Subsample for speed on large images
    if len(pixels) > 5000:
        idx = np.random.choice(len(pixels), 5000, replace=False)
        pixels = pixels[idx]

    kmeans = KMeans(n_clusters=3, n_init=5, random_state=42).fit(pixels)
    counts = np.bincount(kmeans.labels_)
    dominant = kmeans.cluster_centers_[np.argmax(counts)]
    return closest_color_name(tuple(dominant.astype(int)))


# ----------------------------------------------------------------------
# Nationality bucket mapping (see caveat at top of file)
# ----------------------------------------------------------------------
def map_nationality(dominant_race: str) -> str:
    race = dominant_race.lower()
    if race == "indian":
        return "Indian"
    elif race == "black":
        return "African"
    elif race == "white":
        return "United States"  # simplification - see caveat
    else:  # asian, middle eastern, latino hispanic
        return "Other"


def analyze_image(pil_img: Image.Image):
    img_rgb = np.array(pil_img.convert("RGB"))
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    result = DeepFace.analyze(
        img_path=img_bgr,
        actions=["age", "emotion", "race"],
        enforce_detection=False,
    )
    if isinstance(result, list):
        result = result[0]

    age = result["age"]
    emotion = result["dominant_emotion"]
    dominant_race = result["dominant_race"]
    region = result["region"]

    nationality = map_nationality(dominant_race)

    dress_color = None
    if nationality in ("Indian", "African"):
        dress_color = get_dominant_dress_color(img_bgr, region)

    output = {}
    if nationality == "Indian":
        output["Nationality"] = "Indian"
        output["Age"] = int(age)
        output["Dress Colour"] = dress_color
        output["Emotion"] = emotion.capitalize()
    elif nationality == "United States":
        output["Nationality"] = "United States"
        output["Age"] = int(age)
        output["Emotion"] = emotion.capitalize()
    elif nationality == "African":
        output["Nationality"] = "African"
        output["Dress Colour"] = dress_color
        output["Emotion"] = emotion.capitalize()
    else:
        output["Nationality"] = nationality
        output["Emotion"] = emotion.capitalize()

    debug = {"Raw predicted appearance-category": dominant_race}
    return output, debug


# ----------------------------------------------------------------------
# GUI
# ----------------------------------------------------------------------
st.title("🧑 Nationality-Aware Emotion Detection")
st.caption(
    "⚠️ Note: true nationality/citizenship cannot be read from a photo. "
    "This demo uses a face-appearance classifier (Indian / Black / White / "
    "Other) as a stand-in for the four categories in the assignment brief."
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("📤 Input")
    uploaded = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png"])
    img = None
    if uploaded is not None:
        img = Image.open(uploaded)
        st.image(img, caption="Preview", use_container_width=True)

with col2:
    st.subheader("📊 Output")
    if img is not None:
        if st.button("Analyze", type="primary"):
            with st.spinner("Analyzing image..."):
                try:
                    output, debug = analyze_image(img)
                    for k, v in output.items():
                        st.metric(label=k, value=v)
                    with st.expander("Debug info"):
                        st.json(debug)
                except Exception as e:
                    st.error(f"Could not analyze image: {e}")
    else:
        st.info("Upload an image on the left, then click Analyze.")
