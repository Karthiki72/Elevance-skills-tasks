"""
main_gui.py
-----------
Tkinter desktop GUI for the Car Color Detection project.

Features:
  - "Open Image"  : browse and preview an input image.
  - "Open Video"  : browse and play a video/CCTV clip with live detection.
  - "Run Detection" (image mode): runs YOLO detection + color classification
     on the loaded image and shows the annotated result side-by-side with
     the original.
  - Live counters for Cars (blue vs other) and People.
  - Status bar showing model-loading / processing state.

Run:
    python main_gui.py

(See README.md for full setup instructions.)
"""

import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
from PIL import Image, ImageTk

import detector

PREVIEW_W, PREVIEW_H = 480, 360


class CarColorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Car Color Detection & Traffic Signal Counter")
        self.root.geometry("1040x680")
        self.root.resizable(False, False)

        self.model = None
        self.current_image_bgr = None
        self.video_path = None
        self.video_thread = None
        self.stop_video_flag = threading.Event()

        self._build_ui()
        self._load_model_async()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        top_bar = tk.Frame(self.root, pady=8)
        top_bar.pack(side=tk.TOP, fill=tk.X)

        tk.Button(top_bar, text="Open Image", width=14,
                  command=self.open_image).pack(side=tk.LEFT, padx=6)
        tk.Button(top_bar, text="Open Video", width=14,
                  command=self.open_video).pack(side=tk.LEFT, padx=6)
        self.run_btn = tk.Button(top_bar, text="Run Detection", width=14,
                                  command=self.run_detection_on_image,
                                  state=tk.DISABLED)
        self.run_btn.pack(side=tk.LEFT, padx=6)
        self.stop_btn = tk.Button(top_bar, text="Stop Video", width=14,
                                   command=self.stop_video, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=6)

        self.status_var = tk.StringVar(value="Loading model, please wait...")
        tk.Label(top_bar, textvariable=self.status_var, fg="#555"
                 ).pack(side=tk.LEFT, padx=20)

        # Preview panels
        panels = tk.Frame(self.root)
        panels.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10)

        left = tk.LabelFrame(panels, text="Input Preview", width=PREVIEW_W,
                              height=PREVIEW_H + 20)
        left.grid(row=0, column=0, padx=10, pady=10)
        left.grid_propagate(False)
        self.input_canvas = tk.Label(left, bg="#222")
        self.input_canvas.pack(fill=tk.BOTH, expand=True)

        right = tk.LabelFrame(panels, text="Detection Output", width=PREVIEW_W,
                               height=PREVIEW_H + 20)
        right.grid(row=0, column=1, padx=10, pady=10)
        right.grid_propagate(False)
        self.output_canvas = tk.Label(right, bg="#222")
        self.output_canvas.pack(fill=tk.BOTH, expand=True)

        # Legend
        legend = tk.Frame(self.root, pady=4)
        legend.pack(side=tk.TOP)
        tk.Label(legend, text="■ Red box = Blue car", fg="red",
                 font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=10)
        tk.Label(legend, text="■ Blue box = Other color car", fg="blue",
                 font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=10)
        tk.Label(legend, text="■ Green box = Person", fg="green",
                 font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=10)

        # Counters
        counters = tk.LabelFrame(self.root, text="Summary", padx=10, pady=8)
        counters.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(0, 10))

        self.car_count_var = tk.StringVar(value="Total Cars: -")
        self.blue_count_var = tk.StringVar(value="Blue Cars: -")
        self.other_count_var = tk.StringVar(value="Other Cars: -")
        self.person_count_var = tk.StringVar(value="People: -")

        for var in (self.car_count_var, self.blue_count_var,
                    self.other_count_var, self.person_count_var):
            tk.Label(counters, textvariable=var, font=("Arial", 12, "bold"),
                     padx=14).pack(side=tk.LEFT)

    # --------------------------------------------------------------- model
    def _load_model_async(self):
        def _load():
            try:
                self.model = detector.load_model("yolov8n.pt")
                self.status_var.set("Model loaded. Ready.")
            except Exception as e:
                self.status_var.set("Model failed to load (see error).")
                messagebox.showerror(
                    "Model load error",
                    f"Could not load YOLOv8 model.\n\n{e}\n\n"
                    "Make sure 'ultralytics' is installed and you have an "
                    "internet connection for the first run (to download "
                    "yolov8n.pt)."
                )
        threading.Thread(target=_load, daemon=True).start()

    # --------------------------------------------------------------- image
    def open_image(self):
        path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Error", "Could not read the selected image.")
            return

        self.current_image_bgr = img
        self._show_on_canvas(img, self.input_canvas)
        self.output_canvas.configure(image="")
        self.run_btn.configure(state=tk.NORMAL)
        self.status_var.set(f"Loaded image: {path.split('/')[-1]}")
        self._reset_counters()

    def run_detection_on_image(self):
        if self.current_image_bgr is None:
            return
        if self.model is None:
            messagebox.showwarning("Please wait", "Model is still loading.")
            return

        self.status_var.set("Running detection...")
        self.run_btn.configure(state=tk.DISABLED)

        def _run():
            annotated, summary = detector.detect_and_annotate(
                self.current_image_bgr, self.model
            )
            self.root.after(0, lambda: self._show_results(annotated, summary))

        threading.Thread(target=_run, daemon=True).start()

    def _show_results(self, annotated_bgr, summary):
        self._show_on_canvas(annotated_bgr, self.output_canvas)
        self.car_count_var.set(f"Total Cars: {summary['car_count']}")
        self.blue_count_var.set(f"Blue Cars: {summary['blue_car_count']}")
        self.other_count_var.set(f"Other Cars: {summary['other_car_count']}")
        self.person_count_var.set(f"People: {summary['person_count']}")
        self.status_var.set("Detection complete.")
        self.run_btn.configure(state=tk.NORMAL)

    # --------------------------------------------------------------- video
    def open_video(self):
        path = filedialog.askopenfilename(
            title="Select a video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")]
        )
        if not path:
            return
        if self.model is None:
            messagebox.showwarning("Please wait", "Model is still loading.")
            return

        self.video_path = path
        self.stop_video_flag.clear()
        self.stop_btn.configure(state=tk.NORMAL)
        self.run_btn.configure(state=tk.DISABLED)
        self.status_var.set(f"Playing video: {path.split('/')[-1]}")

        self.video_thread = threading.Thread(target=self._video_loop, daemon=True)
        self.video_thread.start()

    def _video_loop(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.root.after(0, lambda: messagebox.showerror(
                "Error", "Could not open the selected video."))
            return

        while not self.stop_video_flag.is_set():
            ret, frame = cap.read()
            if not ret:
                break

            self.root.after(0, lambda f=frame: self._show_on_canvas(
                f, self.input_canvas))

            annotated, summary = detector.detect_and_annotate(frame, self.model)

            self.root.after(0, lambda a=annotated, s=summary:
                             self._show_results(a, s))

        cap.release()
        self.root.after(0, self._video_finished)

    def _video_finished(self):
        self.status_var.set("Video finished / stopped.")
        self.stop_btn.configure(state=tk.DISABLED)
        self.run_btn.configure(state=tk.DISABLED)

    def stop_video(self):
        self.stop_video_flag.set()

    # --------------------------------------------------------------- utils
    def _show_on_canvas(self, bgr_image, canvas_widget):
        img_rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        pil_img.thumbnail((PREVIEW_W, PREVIEW_H))
        tk_img = ImageTk.PhotoImage(pil_img)
        canvas_widget.imgtk = tk_img  # keep a reference to avoid GC
        canvas_widget.configure(image=tk_img)

    def _reset_counters(self):
        self.car_count_var.set("Total Cars: -")
        self.blue_count_var.set("Blue Cars: -")
        self.other_count_var.set("Other Cars: -")
        self.person_count_var.set("People: -")


def main():
    root = tk.Tk()
    app = CarColorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
