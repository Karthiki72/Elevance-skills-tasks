"""
models/drowsiness_model.py
============================
Defines the drowsiness classifier (Awake vs Sleeping).

Architecture: MobileNetV3-Small backbone with a custom head.
Alternatives: set backbone="resnet18" in config.yaml.
"""

import torch
import torch.nn as nn
import torchvision.models as tvm
from utils.logger import get_logger

log = get_logger(__name__)


class DrowsinessClassifier(nn.Module):
    """
    Binary classifier: 0 = Awake, 1 = Sleeping.

    Parameters
    ----------
    backbone    : "mobilenet_v3_small" | "resnet18" | "efficientnet_b0"
    num_classes : 2 (Awake / Sleeping)
    pretrained  : use ImageNet weights for the backbone
    dropout     : dropout rate before the final linear layer
    """

    def __init__(
        self,
        backbone: str = "mobilenet_v3_small",
        num_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.backbone_name = backbone
        self.num_classes = num_classes

        weights_arg = "DEFAULT" if pretrained else None

        # ── Backbone ──────────────────────────────────────────────────────
        if backbone == "mobilenet_v3_small":
            base = tvm.mobilenet_v3_small(weights=weights_arg)
            in_features = base.classifier[0].in_features   # 576 (before first Linear)
            base.classifier = nn.Identity()
            self.features = base

        elif backbone == "resnet18":
            base = tvm.resnet18(weights=weights_arg)
            in_features = base.fc.in_features
            base.fc = nn.Identity()
            self.features = base

        elif backbone == "efficientnet_b0":
            base = tvm.efficientnet_b0(weights=weights_arg)
            in_features = base.classifier[1].in_features
            base.classifier = nn.Identity()
            self.features = base

        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # ── Head ──────────────────────────────────────────────────────────
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout / 2),
            nn.Linear(256, num_classes),
        )

        log.info(
            f"DrowsinessClassifier | backbone={backbone} | "
            f"in_features={in_features} | classes={num_classes}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        return self.head(feat)

    # ── Convenience methods ───────────────────────────────────────────────

    def predict(self, x: torch.Tensor) -> tuple:
        """
        Run a forward pass and return (class_idx, probabilities).

        x : (B, 3, H, W) tensor, values in [0, 1]
        """
        self.eval()
        with torch.no_grad():
            logits = self(x)
            probs  = torch.softmax(logits, dim=1)
            preds  = torch.argmax(probs, dim=1)
        return preds, probs


def build_drowsiness_model(cfg: dict, device: torch.device) -> DrowsinessClassifier:
    """Instantiate and move model to device."""
    model = DrowsinessClassifier(
        backbone    = cfg["drowsiness"]["backbone"],
        num_classes = cfg["drowsiness"]["num_classes"],
        pretrained  = True,
    )
    return model.to(device)


def load_drowsiness_model(ckpt_path: str, cfg: dict, device: torch.device) -> DrowsinessClassifier:
    """Load weights from a checkpoint file."""
    model = build_drowsiness_model(cfg, device)
    state = torch.load(ckpt_path, map_location=device)
    # Support checkpoints saved as plain state_dict or wrapped dict
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    log.info(f"DrowsinessClassifier loaded from {ckpt_path}")
    return model
