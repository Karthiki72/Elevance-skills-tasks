import os
import sys
import time
import yaml
import threading
from datetime import datetime

import cv2
import numpy as np
from PyQt6.QtCore import (
    Qt, QThread, pyqtSignal, QTimer, QSize, QMutex,
)
from PyQt6.QtGui import QImage, QPixmap, QFont, QColor, QPalette, QIcon
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QHBoxLayout, QVBoxLayout, QGridLayout, QFileDialog,
    QMessageBox, QGroupBox, QStatusBar, QSizePolicy,
    QFrame, QSplitter, QProgressBar, QDialog, QTextEdit,
)

# ── Ensure project root is on sys.path ───────────────────────────────────────
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from inference.pipeline import InferencePipeline, FrameResult
from utils.video_utils import get_video_writer, get_video_properties, save_image
from utils.logger import get_logger

log = get_logger("gui", log_dir="logs")

# ── Load config ───────────────────────────────────────────────────────────────
with open(os.path.join(_ROOT, "configs", "config.yaml")) as f:
    CFG = yaml.safe_load(f)

GUI_CFG = CFG["gui"]



def bgr_to_pixmap(bgr: np.ndarray, max_w: int, max_h: int) -> QPixmap:
    """Resize and convert a BGR frame to QPixmap for display."""
    h, w = bgr.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_AREA)
    rgb   = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h2, w2, ch = rgb.shape
    qimg  = QImage(rgb.data, w2, h2, ch * w2, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg)



class ProcessingWorker(QThread):
    """
    Background thread that feeds frames through the pipeline and emits results.

    Signals
    -------
    result_ready   : (original_frame: np.ndarray, result: FrameResult)
    progress       : int (0-100, for video progress bar)
    finished_signal: ()
    error_signal   : str
    """

    result_ready    = pyqtSignal(object, object)
    progress        = pyqtSignal(int)
    finished_signal = pyqtSignal()
    error_signal    = pyqtSignal(str)

    def __init__(self, pipeline: InferencePipeline, source, mode: str):
        super().__init__()
        self.pipeline  = pipeline
        self.source    = source          # file path str or int (webcam)
        self.mode      = mode            # "image" | "video" | "webcam"
        self._stop_evt = threading.Event()
        self._mutex    = QMutex()

    def stop(self):
        self._stop_evt.set()

    def run(self):
        try:
            if self.mode == "image":
                self._process_image()
            elif self.mode in ("video", "webcam"):
                self._process_video()
        except Exception as e:
            log.exception("Worker error")
            self.error_signal.emit(str(e))

    def _process_image(self):
        frame = cv2.imread(self.source)
        if frame is None:
            self.error_signal.emit(f"Cannot read image: {self.source}")
            return
        result = self.pipeline.process_frame(frame)
        self.result_ready.emit(frame, result)
        self.finished_signal.emit()

    def _process_video(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.error_signal.emit(f"Cannot open video source: {self.source}")
            return

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        idx   = 0

        try:
            while not self._stop_evt.is_set():
                ret, frame = cap.read()
                if not ret:
                    break
                result = self.pipeline.process_frame(frame)
                self.result_ready.emit(frame.copy(), result)
                idx += 1
                if total > 0:
                    self.progress.emit(int(100 * idx / total))
        finally:
            cap.release()
            self.finished_signal.emit()



class SleepAlertDialog(QDialog):
    def __init__(self, sleeping_count: int, ages: list, parent=None):
        super().__init__(parent)
        self.setWindowTitle("⚠  Drowsiness Alert!")
        self.setModal(False)
        self.setMinimumWidth(340)

        layout = QVBoxLayout(self)

        # Icon + title
        title = QLabel(f"🚨  {sleeping_count} Person(s) Sleeping Detected!")
        title.setStyleSheet("font-size: 16px; font-weight: bold; color: #cc0000;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        # Ages
        ages_clean = [f"{a:.0f}" if a is not None else "?" for a in ages]
        age_text = QLabel("Predicted ages: " + ", ".join(ages_clean))
        age_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        age_text.setStyleSheet("font-size: 13px; margin: 8px;")
        layout.addWidget(age_text)

        btn = QPushButton("Dismiss")
        btn.clicked.connect(self.accept)
        btn.setStyleSheet("padding: 6px 20px; font-size: 13px;")
        layout.addWidget(btn, alignment=Qt.AlignmentFlag.AlignCenter)

        # Auto-close after 8 s
        QTimer.singleShot(8000, self.accept)



class PreviewLabel(QLabel):
    def __init__(self, placeholder: str = "No feed"):
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(
            "background: #1a1a2e; color: #888; border: 1px solid #333; border-radius: 4px;"
        )
        self._pixmap = None

    def set_frame(self, bgr: np.ndarray):
        w = self.width()
        h = self.height()
        self._pixmap = bgr_to_pixmap(bgr, w, h)
        self._refresh()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self):
        if self._pixmap:
            scaled = self._pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self.setPixmap(scaled)



class StatsPanel(QGroupBox):
    def __init__(self):
        super().__init__("Detection Statistics")
        self.setStyleSheet("QGroupBox { font-weight: bold; }")
        layout = QGridLayout(self)

        def make_val(text="—"):
            lbl = QLabel(text)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setStyleSheet("font-size: 22px; font-weight: bold; color: #eee;")
            return lbl

        def make_key(text):
            lbl = QLabel(text)
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setStyleSheet("font-size: 11px; color: #aaa;")
            return lbl

        self.lbl_total    = make_val()
        self.lbl_awake    = make_val()
        self.lbl_sleeping = make_val()
        self.lbl_fps      = make_val()

        layout.addWidget(make_key("Total People"),    0, 0)
        layout.addWidget(make_key("Awake"),           0, 1)
        layout.addWidget(make_key("Sleeping"),        0, 2)
        layout.addWidget(make_key("FPS"),             0, 3)
        layout.addWidget(self.lbl_total,              1, 0)
        layout.addWidget(self.lbl_awake,              1, 1)
        layout.addWidget(self.lbl_sleeping,           1, 2)
        layout.addWidget(self.lbl_fps,                1, 3)

    def update_stats(self, total: int, awake: int, sleeping: int, fps: float):
        self.lbl_total.setText(str(total))
        self.lbl_awake.setText(str(awake))

        self.lbl_sleeping.setText(str(sleeping))
        self.lbl_sleeping.setStyleSheet(
            f"font-size: 22px; font-weight: bold; "
            f"color: {'#ff4444' if sleeping > 0 else '#44ff44'};"
        )
        self.lbl_fps.setText(f"{fps:.1f}")



class MainWindow(QMainWindow):

    _result_signal = pyqtSignal(object, object)   # (orig_frame, FrameResult)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(GUI_CFG["window_title"])
        self.setMinimumSize(1100, 700)

        # Pipeline (lazy-loaded on first use to keep startup fast)
        self._pipeline: InferencePipeline | None = None
        self._worker:   ProcessingWorker | None  = None

        # Saving
        self._video_writer = None
        self._save_video   = False
        self._save_path    = ""

        # Alert cooldown
        self._alert_cooldown = GUI_CFG["alert_cooldown_s"]
        self._last_alert_ts  = 0.0

        # FPS
        self._fps_times: list = []
        self._fps = 0.0

        # Internal signal to update UI from worker thread
        self._result_signal.connect(self._on_result)

        # ── Build UI ──────────────────────────────────────────────────────
        self._build_ui()
        self._apply_dark_theme()


    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # ── Top toolbar (mode buttons + file/cam controls) ─────────────
        toolbar = self._build_toolbar()
        root.addWidget(toolbar)

        # ── Preview area (input left, output right) ────────────────────
        preview_row = QHBoxLayout()
        preview_row.setSpacing(6)

        in_group = QGroupBox("Input Preview")
        in_layout = QVBoxLayout(in_group)
        self.preview_in = PreviewLabel("Input feed\nwill appear here")
        in_layout.addWidget(self.preview_in)

        out_group = QGroupBox("Output Preview (Annotated)")
        out_layout = QVBoxLayout(out_group)
        self.preview_out = PreviewLabel("Processed output\nwill appear here")
        out_layout.addWidget(self.preview_out)

        preview_row.addWidget(in_group, 1)
        preview_row.addWidget(out_group, 1)
        root.addLayout(preview_row, 1)

        # ── Stats panel ────────────────────────────────────────────────
        self.stats_panel = StatsPanel()
        root.addWidget(self.stats_panel)

        # ── Progress bar (video mode) ──────────────────────────────────
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setVisible(False)
        self.progress_bar.setMaximumHeight(12)
        root.addWidget(self.progress_bar)

        # ── Status bar ─────────────────────────────────────────────────
        self.statusBar().showMessage("Ready — load an image, video, or start webcam.")

    def _build_toolbar(self) -> QWidget:
        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 0)

        def btn(label, slot, color=None):
            b = QPushButton(label)
            b.clicked.connect(slot)
            b.setMinimumHeight(34)
            if color:
                b.setStyleSheet(
                    f"QPushButton {{ background: {color}; color: white; "
                    f"border-radius: 4px; padding: 4px 12px; font-weight: bold; }}"
                    f"QPushButton:hover {{ opacity: 0.85; }}"
                )
            else:
                b.setStyleSheet(
                    "QPushButton { background: #2d2d44; color: #ddd; "
                    "border: 1px solid #555; border-radius: 4px; padding: 4px 12px; }"
                    "QPushButton:hover { background: #3d3d5c; }"
                )
            return b

        self.btn_image  = btn("📷  Open Image",     self._open_image)
        self.btn_video  = btn("🎬  Open Video",     self._open_video)
        self.btn_webcam = btn("🎥  Start Webcam",   self._start_webcam, "#1a6b3a")
        self.btn_stop   = btn("⏹  Stop",           self._stop,         "#8b1a1a")
        self.btn_save   = btn("💾  Save Output",    self._save_output)
        self.btn_about  = btn("ℹ  About",          self._show_about)

        self.btn_stop.setEnabled(False)
        self.btn_save.setEnabled(False)

        for b in [self.btn_image, self.btn_video, self.btn_webcam,
                  self.btn_stop, self.btn_save, self.btn_about]:
            layout.addWidget(b)

        layout.addStretch()
        return bar

    def _apply_dark_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #12121e; color: #ddd; }
            QGroupBox {
                border: 1px solid #333;
                border-radius: 6px;
                margin-top: 12px;
                padding-top: 4px;
                color: #aaa;
                font-size: 11px;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; }
            QLabel { color: #ddd; }
            QStatusBar { color: #aaa; font-size: 11px; }
            QProgressBar {
                border: 1px solid #444; border-radius: 4px;
                background: #1e1e2e; color: white;
            }
            QProgressBar::chunk { background: #3a7bd5; border-radius: 3px; }
        """)


    def _get_pipeline(self) -> InferencePipeline:
        if self._pipeline is None:
            self.statusBar().showMessage("Loading models… (first run may download YOLO weights)")
            QApplication.processEvents()
            self._pipeline = InferencePipeline(CFG)
            self.statusBar().showMessage("Models loaded ✓")
        return self._pipeline


    def _open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
        )
        if not path:
            return
        self._stop()
        self.statusBar().showMessage(f"Processing image: {path}")
        QApplication.processEvents()

        pipeline = self._get_pipeline()
        self._start_worker(pipeline, path, "image")

    def _open_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Video", "",
            "Videos (*.mp4 *.avi *.mov *.mkv *.wmv)"
        )
        if not path:
            return
        self._stop()
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self._start_worker(self._get_pipeline(), path, "video")

    def _start_webcam(self):
        self._stop()
        idx = GUI_CFG.get("webcam_index", 0)
        self._start_worker(self._get_pipeline(), idx, "webcam")
        self.btn_webcam.setEnabled(False)
        self.btn_stop.setEnabled(True)

    def _stop(self):
        if self._worker is not None:
            self._worker.stop()
            self._worker.wait(3000)
            self._worker = None

        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None
            self._save_video   = False

        self.progress_bar.setVisible(False)
        self.btn_webcam.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.statusBar().showMessage("Stopped.")

    def _save_output(self):
        """Save current output frame (image mode) or choose file for video recording."""
        if not hasattr(self, "_last_result") or self._last_result is None:
            QMessageBox.information(self, "Save", "No output to save yet.")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Save Output", self._default_save_name("output.png"),
            "Images (*.png *.jpg)"
        )
        if not path:
            return

        frame = self._last_result.annotated_frame
        save_image(frame, path)
        self.statusBar().showMessage(f"Saved → {path}")
        QMessageBox.information(self, "Saved", f"Output saved:\n{path}")

    def _show_about(self):
        dlg = QDialog(self)
        dlg.setWindowTitle("About")
        dlg.setMinimumWidth(420)
        layout = QVBoxLayout(dlg)
        text = QTextEdit()
        text.setReadOnly(True)
        text.setMarkdown("""
## Multi-Person Drowsiness Detection System

**Stack:** Python · PyTorch · YOLOv8 · OpenCV · PyQt6

**Pipeline:**
1. YOLOv8 detects all *persons* in the frame (COCO class 0).
2. OpenCV DNN (res10 SSD) locates each person's face.
3. Custom MobileNetV3-Small classifies each face as **Awake** or **Sleeping**.
4. A second MobileNetV3-Small regression head predicts **age**.

**Bounding boxes:**  🟩 Green = Awake  |  🟥 Red = Sleeping

**Datasets:**
- Person: COCO (via YOLO pretrained)
- Drowsiness: NTHU DDD + YawDD + CEW + MRL Eye
- Age: UTKFace
        """)
        layout.addWidget(text)
        btn = QPushButton("Close")
        btn.clicked.connect(dlg.accept)
        layout.addWidget(btn, alignment=Qt.AlignmentFlag.AlignCenter)
        dlg.exec()


    def _start_worker(self, pipeline, source, mode: str):
        self._last_result = None
        self._fps_times   = []

        worker = ProcessingWorker(pipeline, source, mode)
        worker.result_ready.connect(self._enqueue_result)
        worker.progress.connect(self.progress_bar.setValue)
        worker.finished_signal.connect(self._on_worker_finished)
        worker.error_signal.connect(self._on_worker_error)
        worker.start()

        self._worker = worker
        self.btn_stop.setEnabled(True)
        self.btn_save.setEnabled(True)
        self.statusBar().showMessage(f"Running ({mode}) …")

    def _enqueue_result(self, orig_frame, result):
        """Called from worker thread — re-emit on main thread via signal."""
        self._result_signal.emit(orig_frame, result)


    def _on_result(self, orig_frame: np.ndarray, result: FrameResult):
        # ── Update previews ────────────────────────────────────────────
        self.preview_in.set_frame(orig_frame)
        self.preview_out.set_frame(result.annotated_frame)

        # ── FPS ────────────────────────────────────────────────────────
        now = time.perf_counter()
        self._fps_times.append(now)
        self._fps_times = [t for t in self._fps_times if now - t <= 2.0]
        fps = len(self._fps_times) / 2.0

        # ── Stats ──────────────────────────────────────────────────────
        total    = result.total_people
        sleeping = result.total_sleeping
        awake    = total - sleeping
        self.stats_panel.update_stats(total, awake, sleeping, fps)

        # ── Save video frame ───────────────────────────────────────────
        if self._save_video and self._video_writer is not None:
            self._video_writer.write(result.annotated_frame)

        # ── Alert ──────────────────────────────────────────────────────
        if sleeping > 0:
            ts = time.time()
            if ts - self._last_alert_ts >= self._alert_cooldown:
                self._last_alert_ts = ts
                ages = [p.age for p in result.sleeping_people]
                dlg  = SleepAlertDialog(sleeping, ages, self)
                dlg.show()     # non-blocking

        self._last_result = result
        self.statusBar().showMessage(
            f"People: {total}  |  Sleeping: {sleeping}  |  FPS: {fps:.1f}"
        )

    def _on_worker_finished(self):
        self.progress_bar.setVisible(False)
        self.btn_webcam.setEnabled(True)
        self.btn_stop.setEnabled(False)
        if self._video_writer:
            self._video_writer.release()
            self._video_writer = None
        self.statusBar().showMessage("Finished.")

    def _on_worker_error(self, msg: str):
        self._stop()
        QMessageBox.critical(self, "Processing Error", msg)


    @staticmethod
    def _default_save_name(base: str) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        name, ext = os.path.splitext(base)
        return os.path.join(
            os.path.expanduser("~"), f"{name}_{ts}{ext}"
        )

    def closeEvent(self, event):
        self._stop()
        super().closeEvent(event)



def run_app():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    run_app()
