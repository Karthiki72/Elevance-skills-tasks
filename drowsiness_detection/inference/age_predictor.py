"""
inference/age_predictor.py
============================
Inference wrapper for the trained age regression model.
Accepts a face crop (BGR numpy array) and returns predicted age.
"""

import numpy as np
import torch
import cv2
from torchvision import transforms
from typing import Optional
from utils.logger import get_logger

log = get_logger(__name__)

_MEAN = (0.485, 0.456, 0.406)
_STD  = (0.229, 0.224, 0.225)


class AgePredictorInference:
    """
    Wraps the trained AgePredictor for single-image / batch inference.

    Parameters
    ----------
    model    : loaded AgePredictor (already on device)
    device   : torch.device
    img_size : (H, W) expected by the model
    """

    def __init__(self, model, device: torch.device, img_size=(224, 224)):
        self.model   = model
        self.device  = device
        self.img_size = img_size

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=_MEAN, std=_STD),
        ])

    def predict(self, face_bgr: np.ndarray) -> Optional[float]:
        """
        Predict age from a single face crop.

        Returns
        -------
        Predicted age as a float, or None if face crop is invalid.
        """
        if face_bgr is None or face_bgr.size == 0:
            return None

        rgb    = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)

        self.model.eval()
        with torch.no_grad():
            age = float(self.model(tensor).clamp(min=0).item())

        return round(age, 1)

    def predict_batch(self, faces: list) -> list:
        """
        Predict ages for a batch of BGR face crops.

        Returns
        -------
        list of float | None
        """
        if not faces:
            return []

        tensors = []
        valid   = []
        for i, face in enumerate(faces):
            if face is not None and face.size > 0:
                rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
                tensors.append(self.transform(rgb))
                valid.append(i)

        if not tensors:
            return [None] * len(faces)

        batch = torch.stack(tensors).to(self.device)
        self.model.eval()
        with torch.no_grad():
            ages = self.model(batch).clamp(min=0).cpu().numpy()

        results = [None] * len(faces)
        for j, i in enumerate(valid):
            results[i] = round(float(ages[j]), 1)

        return results
