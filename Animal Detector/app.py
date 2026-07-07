"""
app.py
Animal Detection Model - Desktop GUI Application

Detects and classifies animals in images and videos using a pretrained
YOLOv8 model. Carnivorous species are highlighted in RED, all other
detected animals in GREEN. A pop-up reports how many carnivorous animals
were found.

Run:
    python app.py
"""

import os
import sys
import time
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import cv2
from PIL import Image, ImageTk

from detector import AnimalDetector, CARNIVORE_CLASS_NAMES, ANIMAL_CLASS_NAMES

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

PREVIEW_W, PREVIEW_H = 860, 520
MODEL_CHOICES = {
    "Fastest (yolov8n)": "yolov8n.pt",
    "Balanced (yolov8s)": "yolov8s.pt",
    "Most accurate (yolov8m)": "yolov8m.pt",
}


class AnimalDetectorApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Animal Detection Model")
        self.geometry("1180x760")
        self.minsize(1000, 680)
        self.configure(bg="#1e1e24")

        self.detector = None
        self.model_ready = False
        self.model_lock = threading.Lock()

        self.current_image_bgr = None       # loaded still image (BGR)
        self.current_annotated_bgr = None    # annotated still image (BGR)
        self.video_path = None
        self.output_video_path = None
        self.video_cap_preview = None
        self.playing = False
        self.processing = False
        self.stop_requested = False

        self.msg_queue = queue.Queue()

        self._build_style()
        self._build_layout()
        self.after(50, self._poll_queue)

        # Load the default model in the background right away.
        self._ensure_model_async()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background="#1e1e24")
        style.configure("TLabel", background="#1e1e24", foreground="#eaeaea", font=("Segoe UI", 10))
        style.configure("Header.TLabel", font=("Segoe UI", 14, "bold"), foreground="#ffffff")
        style.configure("Status.TLabel", foreground="#9fd3ff")
        style.configure("TButton", font=("Segoe UI", 10), padding=6)
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"))
        style.configure("TCombobox", padding=4)
        style.configure("Horizontal.TProgressbar", troughcolor="#2b2b35", background="#4c9aff")

    def _build_layout(self):
        # ---- Top toolbar -------------------------------------------------
        toolbar = ttk.Frame(self, padding=(12, 10))
        toolbar.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(toolbar, text="🐾 Animal Detection Model", style="Header.TLabel").pack(side=tk.LEFT)

        btn_frame = ttk.Frame(toolbar)
        btn_frame.pack(side=tk.RIGHT)

        self.btn_open_image = ttk.Button(btn_frame, text="Open Image", command=self.open_image)
        self.btn_open_image.pack(side=tk.LEFT, padx=4)

        self.btn_open_video = ttk.Button(btn_frame, text="Open Video", command=self.open_video)
        self.btn_open_video.pack(side=tk.LEFT, padx=4)

        self.btn_save = ttk.Button(btn_frame, text="Save Result", command=self.save_result, state=tk.DISABLED)
        self.btn_save.pack(side=tk.LEFT, padx=4)

        # ---- Options row ---------------------------------------------------
        opts = ttk.Frame(self, padding=(12, 0))
        opts.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(opts, text="Model:").pack(side=tk.LEFT, padx=(0, 4))
        self.model_var = tk.StringVar(value=list(MODEL_CHOICES.keys())[0])
        model_combo = ttk.Combobox(
            opts, textvariable=self.model_var, values=list(MODEL_CHOICES.keys()),
            state="readonly", width=22,
        )
        model_combo.pack(side=tk.LEFT, padx=(0, 16))
        model_combo.bind("<<ComboboxSelected>>", lambda e: self._ensure_model_async(force_reload=True))

        ttk.Label(opts, text="Confidence:").pack(side=tk.LEFT, padx=(0, 4))
        self.conf_var = tk.DoubleVar(value=0.4)
        conf_scale = ttk.Scale(opts, from_=0.1, to=0.9, variable=self.conf_var, orient=tk.HORIZONTAL, length=140)
        conf_scale.pack(side=tk.LEFT, padx=(0, 6))
        self.conf_label = ttk.Label(opts, text="0.40")
        self.conf_label.pack(side=tk.LEFT, padx=(0, 16))
        conf_scale.configure(command=lambda v: self.conf_label.configure(text=f"{float(v):.2f}"))

        ttk.Label(opts, text="Process every Nth frame (video):").pack(side=tk.LEFT, padx=(0, 4))
        self.frame_skip_var = tk.IntVar(value=1)
        skip_spin = ttk.Spinbox(opts, from_=1, to=10, width=4, textvariable=self.frame_skip_var)
        skip_spin.pack(side=tk.LEFT)

        # ---- Main content: preview + side panel ---------------------------
        main = ttk.Frame(self, padding=12)
        main.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Preview area
        preview_frame = ttk.Frame(main)
        preview_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas = tk.Label(
            preview_frame, bg="#101014", text="Load an image or video to begin",
            fg="#777", font=("Segoe UI", 12),
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Video playback controls (hidden until a video is processed)
        self.playback_frame = ttk.Frame(preview_frame)
        self.btn_play = ttk.Button(self.playback_frame, text="▶ Play Preview", command=self.toggle_play)
        self.btn_play.pack(side=tk.LEFT, padx=4, pady=6)
        self.btn_stop_playback = ttk.Button(self.playback_frame, text="⏹ Stop", command=self.stop_playback)
        self.btn_stop_playback.pack(side=tk.LEFT, padx=4, pady=6)

        # Progress bar (video processing)
        self.progress_var = tk.DoubleVar(value=0)
        self.progress = ttk.Progressbar(preview_frame, variable=self.progress_var, maximum=100)

        self.btn_cancel = ttk.Button(preview_frame, text="Cancel Processing", command=self.cancel_processing)

        # Side panel: legend + detection summary
        side = ttk.Frame(main, width=280)
        side.pack(side=tk.LEFT, fill=tk.Y, padx=(12, 0))
        side.pack_propagate(False)

        ttk.Label(side, text="Legend", style="Header.TLabel").pack(anchor="w", pady=(0, 6))
        legend_box = tk.Frame(side, bg="#1e1e24")
        legend_box.pack(anchor="w", pady=(0, 12))
        self._legend_row(legend_box, "#ff3b3b", "Carnivore (cat, dog, bear)")
        self._legend_row(legend_box, "#00aa00", "Other animal")

        ttk.Label(side, text="Detection Summary", style="Header.TLabel").pack(anchor="w", pady=(6, 6))
        self.summary_text = tk.Text(
            side, height=16, width=32, bg="#101014", fg="#eaeaea",
            insertbackground="#eaeaea", relief=tk.FLAT, wrap="word", font=("Consolas", 10),
        )
        self.summary_text.pack(fill=tk.BOTH, expand=True)
        self.summary_text.configure(state=tk.DISABLED)

        ttk.Label(side, text=f"Recognised species: {', '.join(sorted(ANIMAL_CLASS_NAMES))}",
                  wraplength=260, foreground="#888").pack(anchor="w", pady=(10, 0))

        # ---- Status bar -----------------------------------------------------
        self.status_var = tk.StringVar(value="Loading model, please wait…")
        status_bar = ttk.Label(self, textvariable=self.status_var, style="Status.TLabel", padding=(12, 6))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def _legend_row(self, parent, color, text):
        row = tk.Frame(parent, bg="#1e1e24")
        row.pack(anchor="w", pady=2)
        swatch = tk.Frame(row, bg=color, width=16, height=16)
        swatch.pack(side=tk.LEFT, padx=(0, 8))
        tk.Label(row, text=text, bg="#1e1e24", fg="#eaeaea", font=("Segoe UI", 10)).pack(side=tk.LEFT)

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def _ensure_model_async(self, force_reload=False):
        def worker():
            with self.model_lock:
                if self.model_ready and not force_reload:
                    return
                model_path = MODEL_CHOICES[self.model_var.get()]
                self.msg_queue.put(("status", f"Loading model ({model_path})… first run may download weights."))
                try:
                    conf = self.conf_var.get()
                    self.detector = AnimalDetector(model_path=model_path, conf_threshold=conf)
                    self.model_ready = True
                    self.msg_queue.put(("status", "Model ready. Load an image or video to begin."))
                except Exception as exc:  # noqa: BLE001
                    self.model_ready = False
                    self.msg_queue.put(("error", f"Failed to load model: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    # ------------------------------------------------------------------
    # Image workflow
    # ------------------------------------------------------------------
    def open_image(self):
        if not self._require_model():
            return
        path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All files", "*.*")],
        )
        if not path:
            return
        self._reset_video_state()
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            messagebox.showerror("Error", "Could not read that image file.")
            return

        self.status_var.set("Running detection…")
        self.update_idletasks()

        try:
            self.detector.conf_threshold = self.conf_var.get()
            detections = self.detector.detect(img_bgr)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Detection error", str(exc))
            self.status_var.set("Detection failed.")
            return

        annotated = self.detector.annotate(img_bgr, detections)
        self.current_image_bgr = img_bgr
        self.current_annotated_bgr = annotated
        self._show_frame(annotated)
        self.btn_save.configure(state=tk.NORMAL)

        total, carnivores, per_species = self.detector.summarize(detections)
        self._update_summary(per_species, carnivores, total)
        self.status_var.set(f"Done. {total} animal(s) detected, {carnivores} carnivorous.")

        self._popup_carnivore_count(carnivores, extra=None)

    # ------------------------------------------------------------------
    # Video workflow
    # ------------------------------------------------------------------
    def open_video(self):
        if not self._require_model():
            return
        path = filedialog.askopenfilename(
            title="Select a video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
        )
        if not path:
            return
        self._reset_video_state()
        self.video_path = path
        self.processing = True
        self.stop_requested = False
        self.btn_open_image.configure(state=tk.DISABLED)
        self.btn_open_video.configure(state=tk.DISABLED)
        self.btn_save.configure(state=tk.DISABLED)
        self.progress.pack(fill=tk.X, pady=(6, 0))
        self.btn_cancel.pack(pady=6)
        self.progress_var.set(0)

        threading.Thread(target=self._process_video_thread, args=(path,), daemon=True).start()

    def _process_video_thread(self, path):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            self.msg_queue.put(("error", "Could not open that video file."))
            self.msg_queue.put(("video_done_fail",))
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(OUTPUT_DIR, f"annotated_{timestamp}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

        frame_skip = max(1, self.frame_skip_var.get())
        self.detector.conf_threshold = self.conf_var.get()

        frame_idx = 0
        max_carnivores_in_frame = 0
        total_carnivore_detections = 0
        total_animal_detections = 0
        per_species_totals = {}
        last_annotated = None

        while True:
            if self.stop_requested:
                break
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_skip == 0:
                try:
                    detections = self.detector.detect(frame)
                except Exception as exc:  # noqa: BLE001
                    self.msg_queue.put(("error", f"Detection error on frame {frame_idx}: {exc}"))
                    break
                annotated = self.detector.annotate(frame, detections)
                last_annotated = detections
                _, carn, species = self.detector.summarize(detections)
                max_carnivores_in_frame = max(max_carnivores_in_frame, carn)
                total_carnivore_detections += carn
                total_animal_detections += len(detections)
                for k, v in species.items():
                    per_species_totals[k] = per_species_totals.get(k, 0) + v
            else:
                # Reuse the last annotation to keep boxes visible without
                # re-running inference on every single frame.
                annotated = self.detector.annotate(frame, last_annotated or [])

            writer.write(annotated)

            frame_idx += 1
            if frame_idx % 3 == 0 or frame_idx == total_frames:
                pct = min(100, (frame_idx / total_frames) * 100)
                self.msg_queue.put(("progress", pct, annotated))

        cap.release()
        writer.release()

        if self.stop_requested:
            self.msg_queue.put(("status", "Video processing cancelled."))
            self.msg_queue.put(("video_done_fail",))
            return

        stats = {
            "max_carnivores_in_frame": max_carnivores_in_frame,
            "total_carnivore_detections": total_carnivore_detections,
            "total_animal_detections": total_animal_detections,
            "per_species_totals": per_species_totals,
            "frames_processed": frame_idx,
        }
        self.msg_queue.put(("video_done", out_path, stats))

    def cancel_processing(self):
        self.stop_requested = True
        self.status_var.set("Cancelling…")

    # ------------------------------------------------------------------
    # Playback of the annotated output video
    # ------------------------------------------------------------------
    def toggle_play(self):
        if not self.output_video_path:
            return
        if self.playing:
            self.playing = False
            self.btn_play.configure(text="▶ Play Preview")
        else:
            if self.video_cap_preview is None or not self.video_cap_preview.isOpened():
                self.video_cap_preview = cv2.VideoCapture(self.output_video_path)
            self.playing = True
            self.btn_play.configure(text="⏸ Pause")
            self._play_loop()

    def _play_loop(self):
        if not self.playing:
            return
        ret, frame = self.video_cap_preview.read()
        if not ret:
            # loop back to start
            self.video_cap_preview.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.video_cap_preview.read()
        if ret:
            self._show_frame(frame)
        fps = self.video_cap_preview.get(cv2.CAP_PROP_FPS) or 25
        delay = max(1, int(1000 / fps))
        self.after(delay, self._play_loop)

    def stop_playback(self):
        self.playing = False
        self.btn_play.configure(text="▶ Play Preview")
        if self.video_cap_preview is not None:
            self.video_cap_preview.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def _reset_video_state(self):
        self.playing = False
        if self.video_cap_preview is not None:
            self.video_cap_preview.release()
            self.video_cap_preview = None
        self.output_video_path = None
        self.playback_frame.pack_forget()
        self.progress.pack_forget()
        self.btn_cancel.pack_forget()

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------
    def save_result(self):
        if self.output_video_path:
            dest = filedialog.asksaveasfilename(
                defaultextension=".mp4", filetypes=[("MP4 video", "*.mp4")],
                initialfile=os.path.basename(self.output_video_path),
            )
            if dest:
                import shutil
                shutil.copyfile(self.output_video_path, dest)
                messagebox.showinfo("Saved", f"Annotated video saved to:\n{dest}")
        elif self.current_annotated_bgr is not None:
            dest = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("PNG image", "*.png"), ("JPEG image", "*.jpg")],
            )
            if dest:
                cv2.imwrite(dest, self.current_annotated_bgr)
                messagebox.showinfo("Saved", f"Annotated image saved to:\n{dest}")

    # ------------------------------------------------------------------
    # Display helpers
    # ------------------------------------------------------------------
    def _show_frame(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        scale = min(PREVIEW_W / w, PREVIEW_H / h)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        photo = ImageTk.PhotoImage(image=img)
        self.canvas.configure(image=photo, text="")
        self.canvas.image = photo  # keep reference

    def _update_summary(self, per_species, carnivores, total):
        self.summary_text.configure(state=tk.NORMAL)
        self.summary_text.delete("1.0", tk.END)
        self.summary_text.insert(tk.END, f"Total animals: {total}\n")
        self.summary_text.insert(tk.END, f"Carnivorous:   {carnivores}\n")
        self.summary_text.insert(tk.END, "-" * 28 + "\n")
        for species, count in sorted(per_species.items(), key=lambda kv: -kv[1]):
            tag = " (carnivore)" if species in CARNIVORE_CLASS_NAMES else ""
            self.summary_text.insert(tk.END, f"{species:<12} x{count}{tag}\n")
        self.summary_text.configure(state=tk.DISABLED)

    def _popup_carnivore_count(self, carnivores, extra=None):
        if carnivores > 0:
            msg = f"🔴 {carnivores} carnivorous animal(s) detected!"
        else:
            msg = "No carnivorous animals were detected."
        if extra:
            msg += f"\n\n{extra}"
        messagebox.showinfo("Detection Result", msg)

    def _require_model(self):
        if not self.model_ready:
            messagebox.showwarning("Model not ready", "The detection model is still loading. Please wait a moment and try again.")
            return False
        return True

    # ------------------------------------------------------------------
    # Cross-thread message pump
    # ------------------------------------------------------------------
    def _poll_queue(self):
        try:
            while True:
                item = self.msg_queue.get_nowait()
                kind = item[0]

                if kind == "status":
                    self.status_var.set(item[1])

                elif kind == "error":
                    messagebox.showerror("Error", item[1])
                    self.status_var.set("Error - see message.")

                elif kind == "progress":
                    pct, frame = item[1], item[2]
                    self.progress_var.set(pct)
                    self._show_frame(frame)
                    self.status_var.set(f"Processing video… {pct:.0f}%")

                elif kind == "video_done":
                    out_path, stats = item[1], item[2]
                    self.output_video_path = out_path
                    self.progress.pack_forget()
                    self.btn_cancel.pack_forget()
                    self.playback_frame.pack(pady=(4, 0))
                    self.btn_open_image.configure(state=tk.NORMAL)
                    self.btn_open_video.configure(state=tk.NORMAL)
                    self.btn_save.configure(state=tk.NORMAL)
                    self.processing = False

                    self._update_summary(
                        stats["per_species_totals"],
                        stats["max_carnivores_in_frame"],
                        stats["total_animal_detections"],
                    )
                    self.status_var.set(
                        f"Video done: {stats['frames_processed']} frames processed. "
                        f"Saved to {out_path}"
                    )
                    extra = (
                        f"Peak carnivores in a single frame: {stats['max_carnivores_in_frame']}\n"
                        f"Total carnivore detections (all frames): {stats['total_carnivore_detections']}\n"
                        f"Frames processed: {stats['frames_processed']}"
                    )
                    self._popup_carnivore_count(stats["max_carnivores_in_frame"], extra=extra)

                elif kind == "video_done_fail":
                    self.progress.pack_forget()
                    self.btn_cancel.pack_forget()
                    self.btn_open_image.configure(state=tk.NORMAL)
                    self.btn_open_video.configure(state=tk.NORMAL)
                    self.processing = False

        except queue.Empty:
            pass
        finally:
            self.after(50, self._poll_queue)


def main():
    app = AnimalDetectorApp()
    app.mainloop()


if __name__ == "__main__":
    main()
