"""
inference/pipeline.py
=======================
Orchestrates the full detection → face crop → classify → age predict pipeline.

Usage:
    pipeline = InferencePipeline(cfg)
    result   = pipeline.process_frame(frame)

    result.annotated_frame  — BGR frame with all annotations drawn
    result.people           — list of PersonResult dataclasses
    result.total_people     — int
    result.total_sleeping   — int
"""

from __future__ import annotations
import os
import yaml
import torch
import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from inference.person_detector       import PersonDetector
from inference.face_detector         import FaceDetector
from inference.drowsiness_classifier import DrowsinessClassifierInference
from inference.age_predictor         import AgePredictorInference
from utils.drawing import draw_person, draw_face_box, draw_hud
from utils.logger  import get_logger

log = get_logger(__name__)


@dataclass
class PersonResult:
    """Holds all detection info for one person in a frame."""
    person_id:   int
    person_box:  Tuple[int, int, int, int]   # x1,y1,x2,y2 in frame coords
    face_box:    Optional[Tuple[int, int, int, int]]
    state:       str                          # "Awake" | "Sleeping"
    state_conf:  float
    age:         Optional[float]
    person_conf: float                        # YOLO detection confidence


@dataclass
class FrameResult:
    """All results for a single processed frame."""
    annotated_frame: np.ndarray
    people:          List[PersonResult] = field(default_factory=list)

    @property
    def total_people(self) -> int:
        return len(self.people)

    @property
    def total_sleeping(self) -> int:
        return sum(1 for p in self.people if p.state == "Sleeping")

    @property
    def sleeping_people(self) -> List[PersonResult]:
        return [p for p in self.people if p.state == "Sleeping"]


def _resolve_device(preference: str) -> torch.device:
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(preference)


class InferencePipeline:
    """
    Full multi-person drowsiness detection pipeline.

    Parameters
    ----------
    cfg : parsed config.yaml dict
    """

    def __init__(self, cfg: dict):
        self.cfg    = cfg
        self.device = _resolve_device(cfg["pipeline"]["device"])
        log.info(f"InferencePipeline | device={self.device}")

        # ── Sub-modules ───────────────────────────────────────────────────
        pd_cfg = cfg["person_detector"]
        self.person_detector = PersonDetector(
            model_path      = pd_cfg["model"],
            conf_threshold  = pd_cfg["conf_threshold"],
            iou_threshold   = pd_cfg["iou_threshold"],
            person_class_id = pd_cfg["person_class_id"],
            device          = str(self.device),
        )

        fd_cfg = cfg["face_detector"]
        self.face_detector = FaceDetector(
            conf_threshold = fd_cfg["conf_threshold"],
            expand_ratio   = fd_cfg["expand_ratio"],
        )

        # ── Drowsiness model ──────────────────────────────────────────────
        d_ckpt = cfg["drowsiness"]["checkpoint"]
        if os.path.exists(d_ckpt):
            from models.drowsiness_model import load_drowsiness_model
            d_model = load_drowsiness_model(d_ckpt, cfg, self.device)
        else:
            log.warning(
                f"Drowsiness checkpoint not found: {d_ckpt}\n"
                "  Run: python training/train_drowsiness.py\n"
                "  Using random weights (results will be meaningless)."
            )
            from models.drowsiness_model import build_drowsiness_model
            d_model = build_drowsiness_model(cfg, self.device)

        self.drowsiness_clf = DrowsinessClassifierInference(
            model       = d_model,
            device      = self.device,
            img_size    = tuple(cfg["drowsiness"]["img_size"]),
            class_names = cfg["drowsiness"]["classes"],
        )

        # ── Age model ─────────────────────────────────────────────────────
        a_ckpt = cfg["age"]["checkpoint"]
        if os.path.exists(a_ckpt):
            from models.age_model import load_age_model
            a_model = load_age_model(a_ckpt, cfg, self.device)
        else:
            log.warning(
                f"Age checkpoint not found: {a_ckpt}\n"
                "  Run: python training/train_age.py\n"
                "  Age prediction will return None."
            )
            a_model = None

        self.age_predictor = (
            AgePredictorInference(
                model    = a_model,
                device   = self.device,
                img_size = tuple(cfg["age"]["img_size"]),
            )
            if a_model is not None else None
        )

    # ─────────────────────────────────────────────────────────────────────

    def process_frame(self, frame: np.ndarray) -> FrameResult:
        """
        Run the full pipeline on one BGR frame.

        Steps:
          1. Detect all persons with YOLO.
          2. For each person: extract face crop, classify drowsiness, predict age.
          3. Draw annotations on a copy of the frame.
          4. Return FrameResult.
        """
        annotated = frame.copy()
        people: List[PersonResult] = []

        # ── 1. Detect persons ─────────────────────────────────────────────
        detections = self.person_detector.detect(frame)

        # ── 2. Extract face crops for all persons ─────────────────────────
        face_crops = []
        face_boxes_global = []

        for (x1, y1, x2, y2, conf) in detections:
            face_crop, face_box = self.face_detector.get_face_crop(
                frame, (x1, y1, x2, y2)
            )
            face_crops.append(face_crop)
            face_boxes_global.append(face_box)

        # ── 3. Batch classify drowsiness ──────────────────────────────────
        states = self.drowsiness_clf.predict_batch(face_crops)

        # ── 4. Batch predict age ──────────────────────────────────────────
        if self.age_predictor is not None:
            ages = self.age_predictor.predict_batch(face_crops)
        else:
            ages = [None] * len(face_crops)

        # ── 5. Build PersonResult list ────────────────────────────────────
        for idx, (det, face_box, state_tuple, age) in enumerate(
            zip(detections, face_boxes_global, states, ages)
        ):
            x1, y1, x2, y2, p_conf = det
            state, state_conf = state_tuple

            pr = PersonResult(
                person_id   = idx + 1,
                person_box  = (x1, y1, x2, y2),
                face_box    = face_box,
                state       = state,
                state_conf  = state_conf,
                age         = age,
                person_conf = p_conf,
            )
            people.append(pr)

            # ── 6. Annotate ───────────────────────────────────────────────
            draw_person(
                annotated,
                box       = (x1, y1, x2, y2),
                state     = state,
                age       = age,
                conf      = p_conf,
                person_id = idx + 1,
            )
            if face_box:
                draw_face_box(annotated, face_box)

        # ── 7. HUD overlay ────────────────────────────────────────────────
        total_sleeping = sum(1 for p in people if p.state == "Sleeping")
        draw_hud(annotated, len(people), total_sleeping)

        return FrameResult(annotated_frame=annotated, people=people)
