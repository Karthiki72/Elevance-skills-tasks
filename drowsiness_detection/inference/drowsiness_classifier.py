"""
inference/drowsiness_classifier.py
=====================================
Inference wrapper for the trained drowsiness model.
Accepts a face crop (BGR numpy array) and returns class label + confidence.
"""

import numpy as np
import torch
import cv2
from torchvision import transforms
from typing import Tuple
from utils.logger import get_logger

log = get_logger(__name__)

# ImageNet normalisation (matches training)
_MEAN = (0.485, 0.456, 0.406)
_STD  = (0.229, 0.224, 0.225)


class DrowsinessClassifierInference:
    """
    Wraps the trained DrowsinessClassifier for single-image inference.

    Parameters
    ----------
    model      : loaded DrowsinessClassifier (already on device)
    device     : torch.device
    img_size   : (H, W) expected by the model
    class_names: ["Awake", "Sleeping"]
    """

    def __init__(self, model, device: torch.device,
                 img_size=(224, 224), class_names=("Awake", "Sleeping")):
        self.model       = model
        self.device      = device
        self.class_names = list(class_names)
        self.img_size    = img_size

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=_MEAN, std=_STD),
        ])

    def predict(self, face_bgr: np.ndarray) -> Tuple[str, float]:
        """
        Classify a single face crop.

        Parameters
        ----------
        face_bgr : BGR numpy array (any size)

        Returns
        -------
        (class_name, confidence)  e.g. ("Sleeping", 0.92)
        """
        if face_bgr is None or face_bgr.size == 0:
            return "Unknown", 0.0

        # BGR → RGB
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)

        self.model.eval()
        with torch.no_grad():
            logits = self.model(tensor)
            probs  = torch.softmax(logits, dim=1)[0]
            cls_id = int(probs.argmax().item())
            conf   = float(probs[cls_id].item())

        return self.class_names[cls_id], conf

    def predict_batch(self, faces: list) -> list:
        """
        Classify a batch of face crops (more efficient for video).

        Parameters
        ----------
        faces : list of BGR numpy arrays

        Returns
        -------
        list of (class_name, confidence)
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
            return [("Unknown", 0.0)] * len(faces)

        batch = torch.stack(tensors).to(self.device)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(batch)
            probs  = torch.softmax(logits, dim=1)
            cls_ids = probs.argmax(dim=1).cpu().numpy()
            confs   = probs.max(dim=1).values.cpu().numpy()

        results = [("Unknown", 0.0)] * len(faces)
        for j, i in enumerate(valid):
            results[i] = (self.class_names[cls_ids[j]], float(confs[j]))

        return results
