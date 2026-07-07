"""
app.py
------
Step 3 of the pipeline: the GUI application.

Features:
  - Operates only during an allowed time window (default 6 PM - 10 PM,
    i.e. 18:00 - 22:00 local system time). Outside that window the
    detection features are locked and a countdown/status is shown.
  - "Upload Image" tab: pick a photo from disk and get a sign prediction.
  - "Real-Time Video" tab: live webcam feed with continuous prediction
    overlay and a stability filter so the label doesn't flicker.

Usage:
    python app.py

Prerequisites:
    - Run collect_data.py and train_model.py first so that
      model/sign_model.pkl and model/label_encoder.pkl exist.
"""

import os
import time
import threading
from datetime import datetime, time as dtime
from collections import deque, Counter

import cv2
import joblib
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from hand_utils import get_hands_detector, extract_feature_vector, draw_landmarks

MODEL_PATH = os.path.join("model", "sign_model.pkl")
ENCODER_PATH = os.path.join("model", "label_encoder.pkl")

# ---- Configurable operating window ----
START_HOUR = 1  # 6 PM
END_HOUR = 23   # 10 PM
# ----------------------------------------

CONFIDENCE_THRESHOLD = 0.65  # minimum probability to accept a prediction
SMOOTHING_WINDOW = 8         # number of recent frames used to stabilize live predictions


def within_operating_hours(now=None):
    """Returns True if the current local time is within [START_HOUR, END_HOUR)."""
    now = now or datetime.now().time()
    return dtime(START_HOUR, 0) <= now < dtime(END_HOUR, 0)


def load_model():
    if not (os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH)):
        return None, None
    clf = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    return clf, encoder


class SignLanguageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sign Language Detection")
        self.root.geometry("980x680")
        self.root.minsize(860, 600)

        self.clf, self.encoder = load_model()
        self.hands_static = get_hands_detector(mode="image", max_num_hands=2)
        self.hands_video = get_hands_detector(mode="video", max_num_hands=2)

        self.video_capture = None
        self.video_running = False
        self.pred_history = deque(maxlen=SMOOTHING_WINDOW)

        self._build_layout()
        self._update_clock_and_lock_state()

    # ---------------------------------------------------------------
    # Layout
    # ---------------------------------------------------------------
    def _build_layout(self):
        top_bar = ttk.Frame(self.root, padding=10)
        top_bar.pack(fill="x")

        self.title_label = ttk.Label(
            top_bar, text="Sign Language Detection", font=("Segoe UI", 18, "bold")
        )
        self.title_label.pack(side="left")

        self.status_label = ttk.Label(
            top_bar, text="", font=("Segoe UI", 11), foreground="#555"
        )
        self.status_label.pack(side="right")

        if self.clf is None:
            warn = ttk.Label(
                self.root,
                text=("No trained model found (model/sign_model.pkl). "
                      "Run collect_data.py then train_model.py before predicting."),
                foreground="red", padding=10, wraplength=900,
            )
            warn.pack(fill="x")

        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=10, pady=10)

        self.image_tab = ttk.Frame(self.notebook)
        self.video_tab = ttk.Frame(self.notebook)
        self.notebook.add(self.image_tab, text="Upload Image")
        self.notebook.add(self.video_tab, text="Real-Time Video")
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_change)

        self._build_image_tab()
        self._build_video_tab()

        self.lock_overlay = ttk.Frame(self.root, padding=20)
        self.lock_message = ttk.Label(
            self.lock_overlay, text="", font=("Segoe UI", 13),
            foreground="#b30000", wraplength=850, justify="center"
        )
        self.lock_message.pack(expand=True)

    def _build_image_tab(self):
        frame = self.image_tab
        controls = ttk.Frame(frame, padding=10)
        controls.pack(fill="x")

        self.upload_btn = ttk.Button(controls, text="Upload Image", command=self.on_upload_image)
        self.upload_btn.pack(side="left")

        self.image_result_label = ttk.Label(
            controls, text="Prediction: -", font=("Segoe UI", 14, "bold")
        )
        self.image_result_label.pack(side="left", padx=20)

        self.image_canvas = ttk.Label(frame)
        self.image_canvas.pack(expand=True, fill="both", padx=10, pady=10)

    def _build_video_tab(self):
        frame = self.video_tab
        controls = ttk.Frame(frame, padding=10)
        controls.pack(fill="x")

        self.start_btn = ttk.Button(controls, text="Start Camera", command=self.on_start_video)
        self.start_btn.pack(side="left")

        self.stop_btn = ttk.Button(controls, text="Stop Camera", command=self.on_stop_video, state="disabled")
        self.stop_btn.pack(side="left", padx=8)

        self.video_result_label = ttk.Label(
            controls, text="Prediction: -", font=("Segoe UI", 14, "bold")
        )
        self.video_result_label.pack(side="left", padx=20)

        self.video_canvas = ttk.Label(frame)
        self.video_canvas.pack(expand=True, fill="both", padx=10, pady=10)

    # ---------------------------------------------------------------
    # Time-lock logic
    # ---------------------------------------------------------------
    def _update_clock_and_lock_state(self):
        now = datetime.now()
        allowed = within_operating_hours(now.time())

        self.status_label.config(
            text=f"System time: {now.strftime('%I:%M:%S %p')}  |  "
                 f"Operating window: {START_HOUR}:00-{END_HOUR}:00"
        )

        if allowed:
            self.lock_overlay.pack_forget()
            self._set_controls_enabled(True)
        else:
            self._set_controls_enabled(False)
            self.lock_message.config(
                text=(f"Detection is only available between "
                      f"{self._fmt_hour(START_HOUR)} and {self._fmt_hour(END_HOUR)}.\n"
                      f"Current time is {now.strftime('%I:%M:%S %p')}. Please come back "
                      f"during the operating window.")
            )
            self.lock_overlay.pack(fill="both", expand=True)
            if self.video_running:
                self.on_stop_video()

        self.root.after(1000, self._update_clock_and_lock_state)

    @staticmethod
    def _fmt_hour(h):
        return datetime.strptime(str(h), "%H").strftime("%I:%M %p")

    def _set_controls_enabled(self, enabled):
        state = "normal" if enabled else "disabled"
        self.upload_btn.config(state=state)
        # Video start button only enabled if allowed AND not already running
        if enabled and not self.video_running:
            self.start_btn.config(state="normal")
        else:
            self.start_btn.config(state="disabled")

    def _on_tab_change(self, event):
        if self.notebook.index(self.notebook.select()) != 1 and self.video_running:
            self.on_stop_video()

    # ---------------------------------------------------------------
    # Prediction helpers
    # ---------------------------------------------------------------
    def _predict(self, feature):
        if self.clf is None or feature is None:
            return None, 0.0
        proba = self.clf.predict_proba([feature])[0]
        idx = int(np.argmax(proba))
        conf = float(proba[idx])
        label = self.encoder.inverse_transform([idx])[0]
        return label, conf

    # ---------------------------------------------------------------
    # Image tab logic
    # ---------------------------------------------------------------
    def on_upload_image(self):
        if not within_operating_hours():
            return
        path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")],
        )
        if not path:
            return

        img_bgr = cv2.imread(path)
        if img_bgr is None:
            messagebox.showerror("Error", "Could not read the selected image.")
            return

        results = self.hands_static.detect(img_bgr)
        annotated = draw_landmarks(img_bgr.copy(), results)

        feature = extract_feature_vector(results)
        label, conf = self._predict(feature)

        if feature is None:
            text = "Prediction: No hand detected"
        elif self.clf is None:
            text = "Prediction: Model not trained yet"
        elif conf < CONFIDENCE_THRESHOLD:
            text = f"Prediction: Uncertain ({label}, {conf*100:.1f}%)"
        else:
            text = f"Prediction: {label}  ({conf*100:.1f}% confidence)"

        self.image_result_label.config(text=text)
        self._show_image_on_label(annotated, self.image_canvas)

    def _show_image_on_label(self, bgr_frame, label_widget, max_size=(760, 500)):
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        pil_img.thumbnail(max_size)
        tk_img = ImageTk.PhotoImage(pil_img)
        label_widget.imgtk = tk_img  # keep reference
        label_widget.config(image=tk_img)

    # ---------------------------------------------------------------
    # Video tab logic
    # ---------------------------------------------------------------
    def on_start_video(self):
        if not within_operating_hours() or self.video_running:
            return
        self.video_capture = cv2.VideoCapture(0)
        if not self.video_capture.isOpened():
            messagebox.showerror("Error", "Could not access the webcam.")
            self.video_capture = None
            return

        self.video_running = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.pred_history.clear()
        self._video_loop()

    def on_stop_video(self):
        self.video_running = False
        self.stop_btn.config(state="disabled")
        if within_operating_hours():
            self.start_btn.config(state="normal")
        if self.video_capture is not None:
            self.video_capture.release()
            self.video_capture = None
        self.video_result_label.config(text="Prediction: -")

    def _video_loop(self):
        if not self.video_running or self.video_capture is None:
            return
        if not within_operating_hours():
            self.on_stop_video()
            return

        ret, frame = self.video_capture.read()
        if ret:
            frame = cv2.flip(frame, 1)
            results = self.hands_video.detect(frame)
            frame = draw_landmarks(frame, results)

            feature = extract_feature_vector(results)
            label, conf = self._predict(feature)

            if feature is not None and self.clf is not None and conf >= CONFIDENCE_THRESHOLD:
                self.pred_history.append(label)
            else:
                self.pred_history.append(None)

            stable_label = self._most_common_recent()
            if stable_label:
                text = f"Prediction: {stable_label}"
                cv2.putText(frame, stable_label, (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 0), 2)
            else:
                text = "Prediction: -"

            self.video_result_label.config(text=text)
            self._show_image_on_label(frame, self.video_canvas)

        self.root.after(20, self._video_loop)

    def _most_common_recent(self):
        vals = [v for v in self.pred_history if v is not None]
        if len(vals) < max(3, SMOOTHING_WINDOW // 2):
            return None
        most_common, count = Counter(vals).most_common(1)[0]
        if count / len(vals) >= 0.6:
            return most_common
        return None

    def on_close(self):
        self.on_stop_video()
        try:
            self.hands_static.close()
            self.hands_video.close()
        except Exception:
            pass
        self.root.destroy()


def main():
    root = tk.Tk()
    app = SignLanguageApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
