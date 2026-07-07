"""
training/train_age.py
=======================
Full training pipeline for the age regression model.

Metrics:
  - Mean Absolute Error (MAE)  ← primary metric for checkpointing
  - Root Mean Squared Error (RMSE)
  - R² score

Run:
    python training/train_age.py
"""

import os
import sys
import time
import csv
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score
import albumentations as A
from albumentations.pytorch import ToTensorV2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.age_model import build_age_model
from utils.logger import get_logger

log = get_logger("train_age", log_dir="logs")

# ── Config ────────────────────────────────────────────────────────────────────
with open("configs/config.yaml") as f:
    CFG = yaml.safe_load(f)

A_CFG     = CFG["age"]
AGE_DIR   = Path(CFG["paths"]["age_data"]).parent   # datasets/age/
CKPT_DIR  = Path(CFG["paths"]["checkpoints"])
CKPT_DIR.mkdir(parents=True, exist_ok=True)

IMG_H, IMG_W = A_CFG["img_size"]
MAX_AGE      = A_CFG["max_age"]


# ── Dataset ───────────────────────────────────────────────────────────────────

class UTKFaceDataset(Dataset):
    """
    Reads from CSV files:  datasets/age/{train,val,test}.csv
    Columns: path, age
    """

    def __init__(self, split: str, augment: bool = False):
        self.augment = augment
        csv_path = AGE_DIR / f"{split}.csv"

        if not csv_path.exists():
            raise FileNotFoundError(
                f"CSV not found: {csv_path}\n"
                "Run:  python datasets/scripts/prepare_age.py"
            )

        with open(csv_path) as f:
            reader = csv.DictReader(f)
            self.samples = [(row["path"], float(row["age"])) for row in reader]

        log.info(f"UTKFace[{split}] : {len(self.samples)} samples")

        if augment:
            self.transform = A.Compose([
                A.Resize(IMG_H, IMG_W),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.4),
                A.HueSaturationValue(p=0.2),
                A.GaussNoise(p=0.15),
                A.Rotate(limit=10, p=0.3),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ])
        else:
            self.transform = A.Compose([
                A.Resize(IMG_H, IMG_W),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, age = self.samples[idx]
        img = cv2.imread(path)
        if img is None:
            img = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = self.transform(image=img)["image"]
        return img, torch.tensor(age, dtype=torch.float32)


# ── Train / Eval ──────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, total = 0.0, 0
    all_pred, all_true = [], []

    for imgs, ages in tqdm(loader, desc="  Train", leave=False):
        imgs, ages = imgs.to(device), ages.to(device)
        optimizer.zero_grad()
        preds = model(imgs)
        loss  = criterion(preds, ages)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        total      += imgs.size(0)
        all_pred.extend(preds.detach().cpu().numpy())
        all_true.extend(ages.cpu().numpy())

    mae = mean_absolute_error(all_true, all_pred)
    return total_loss / total, mae


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, total = 0.0, 0
    all_pred, all_true = [], []

    for imgs, ages in tqdm(loader, desc="  Eval", leave=False):
        imgs, ages = imgs.to(device), ages.to(device)
        preds = model(imgs)
        loss  = criterion(preds, ages)

        total_loss += loss.item() * imgs.size(0)
        total      += imgs.size(0)
        all_pred.extend(preds.cpu().numpy())
        all_true.extend(ages.cpu().numpy())

    mae  = mean_absolute_error(all_true, all_pred)
    rmse = np.sqrt(np.mean((np.array(all_true) - np.array(all_pred)) ** 2))
    r2   = r2_score(all_true, all_pred)
    return total_loss / total, mae, rmse, r2, np.array(all_pred), np.array(all_true)


def plot_age_scatter(y_true, y_pred, save_path):
    plt.figure(figsize=(6, 6))
    plt.scatter(y_true, y_pred, alpha=0.3, s=4)
    lim = [0, MAX_AGE]
    plt.plot(lim, lim, "r--")
    plt.xlabel("True Age")
    plt.ylabel("Predicted Age")
    plt.title("Age Prediction — True vs Predicted")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    log.info(f"Scatter plot saved → {save_path}")


def save_curves(train_losses, val_losses, train_maes, val_maes, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(train_losses) + 1)
    ax1.plot(epochs, train_losses, label="Train"); ax1.plot(epochs, val_losses, label="Val")
    ax1.set_title("Loss (MSE)"); ax1.legend()
    ax2.plot(epochs, train_maes, label="Train"); ax2.plot(epochs, val_maes, label="Val")
    ax2.set_title("MAE"); ax2.legend()
    plt.tight_layout(); plt.savefig(save_path); plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    log.info(f"Device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────
    train_ds = UTKFaceDataset("train", augment=True)
    val_ds   = UTKFaceDataset("val",   augment=False)
    test_ds  = UTKFaceDataset("test",  augment=False)

    BS = A_CFG["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=BS, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=BS, shuffle=False,
                              num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=BS, shuffle=False,
                              num_workers=4, pin_memory=True)

    # ── Model ─────────────────────────────────────────────────────────────
    model     = build_age_model(CFG, device)
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(),
                             lr=A_CFG["lr"],
                             weight_decay=A_CFG["weight_decay"])
    scheduler = optim.lr_scheduler.StepLR(optimizer,
                                           step_size=A_CFG["scheduler_step"],
                                           gamma=A_CFG["scheduler_gamma"])

    best_val_mae = float("inf")
    best_ckpt    = A_CFG["checkpoint"]
    history      = {"train_loss": [], "val_loss": [], "train_mae": [], "val_mae": []}

    log.info(f"Starting age training for {A_CFG['epochs']} epochs")

    for epoch in range(1, A_CFG["epochs"] + 1):
        t0 = time.time()

        train_loss, train_mae = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_mae, val_rmse, val_r2, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        log.info(
            f"Epoch {epoch:3d}/{A_CFG['epochs']} | "
            f"Train  loss={train_loss:.2f}  MAE={train_mae:.2f} | "
            f"Val    loss={val_loss:.2f}  MAE={val_mae:.2f}  "
            f"RMSE={val_rmse:.2f}  R²={val_r2:.3f} | {elapsed:.1f}s"
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_mae"].append(train_mae)
        history["val_mae"].append(val_mae)

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save({
                "epoch":            epoch,
                "model_state_dict": model.state_dict(),
                "val_mae":          val_mae,
                "cfg":              A_CFG,
            }, best_ckpt)
            log.info(f"  ✓ New best checkpoint (val_MAE={val_mae:.2f})")

    # ── Test evaluation ───────────────────────────────────────────────────
    log.info("Loading best checkpoint for test evaluation …")
    state = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(state["model_state_dict"])

    test_loss, test_mae, test_rmse, test_r2, y_pred, y_true = \
        evaluate(model, test_loader, criterion, device)

    log.info(
        f"Test → MAE={test_mae:.2f}  RMSE={test_rmse:.2f}  R²={test_r2:.3f}"
    )

    os.makedirs("logs", exist_ok=True)
    plot_age_scatter(y_true, y_pred, "logs/age_scatter.png")
    save_curves(
        history["train_loss"], history["val_loss"],
        history["train_mae"],  history["val_mae"],
        "logs/age_training_curves.png",
    )

    log.info("Age training complete ✓")


if __name__ == "__main__":
    main()
