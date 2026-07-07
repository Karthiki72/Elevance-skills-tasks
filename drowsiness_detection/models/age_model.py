"""
models/age_model.py
======================
Defines the age regression model.

Architecture: MobileNetV3-Small backbone + regression head.
Output is a single scalar: predicted age in years.
"""

import torch
import torch.nn as nn
import torchvision.models as tvm
from utils.logger import get_logger

log = get_logger(__name__)


class AgePredictor(nn.Module):
    """
    Regression model predicting a person's age from a face crop.

    Parameters
    ----------
    backbone  : "mobilenet_v3_small" | "resnet18" | "efficientnet_b0"
    pretrained: use ImageNet weights for the backbone
    dropout   : dropout rate before the final regression layer
    """

    def __init__(
        self,
        backbone: str = "mobilenet_v3_small",
        pretrained: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.backbone_name = backbone
        weights_arg = "DEFAULT" if pretrained else None

        # ── Backbone ──────────────────────────────────────────────────────
        if backbone == "mobilenet_v3_small":
            base = tvm.mobilenet_v3_small(weights=weights_arg)
            in_features = base.classifier[0].in_features   # 576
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

        # ── Regression head ───────────────────────────────────────────────
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout / 2),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

        log.info(f"AgePredictor | backbone={backbone} | in_features={in_features}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B,) tensor of predicted ages."""
        feat = self.features(x)
        return self.head(feat).squeeze(1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return clipped age predictions as a 1-D tensor."""
        self.eval()
        with torch.no_grad():
            ages = self(x)
        return ages.clamp(min=0.0)


def build_age_model(cfg: dict, device: torch.device) -> AgePredictor:
    """Instantiate and move model to device."""
    model = AgePredictor(
        backbone   = cfg["age"]["backbone"],
        pretrained = True,
    )
    return model.to(device)


def load_age_model(ckpt_path: str, cfg: dict, device: torch.device) -> AgePredictor:
    """Load weights from a checkpoint file."""
    model = build_age_model(cfg, device)
    state = torch.load(ckpt_path, map_location=device)
    if "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    log.info(f"AgePredictor loaded from {ckpt_path}")
    return model
