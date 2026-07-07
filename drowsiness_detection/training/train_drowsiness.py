"""
training/train_drowsiness.py
==============================
Full training pipeline for the Awake / Sleeping classifier.

Features:
  - MobileNetV3-Small backbone with ImageNet init
  - Albumentations augmentation
  - LR scheduler (StepLR)
  - Best-model checkpointing (val accuracy)
  - Detailed logging and per-epoch metrics
  - Final evaluation on the test set with confusion matrix

Run:
    python training/train_drowsiness.py
"""

import os
import sys
import time
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import albumentations as A
from albumentations.pytorch import ToTensorV2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.drowsiness_model import build_drowsiness_model
from utils.logger import get_logger

log = get_logger("train_drowsiness", log_dir="logs")

# ── Load config ───────────────────────────────────────────────────────────────
with open("configs/config.yaml") as f:
    CFG = yaml.safe_load(f)

D_CFG = CFG["drowsiness"]
DATA_ROOT = Path(CFG["paths"]["drowsiness_data"]) / "processed"
CKPT_DIR  = Path(CFG["paths"]["checkpoints"])
CKPT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = D_CFG["classes"]           # ["Awake", "Sleeping"]
IMG_H, IMG_W = D_CFG["img_size"]


# ── Dataset ───────────────────────────────────────────────────────────────────

class DrowsinessDataset(Dataset):
    """
    Reads images from:
        processed/{split}/awake/
        processed/{split}/sleeping/
    """

    EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

    def __init__(self, split: str, augment: bool = False):
        self.split   = split
        self.augment = augment
        self.samples = []   # [(path, label)]

        split_dir = DATA_ROOT / split
        for label_idx, cls in enumerate(["awake", "sleeping"]):
            cls_dir = split_dir / cls
            if not cls_dir.exists():
                log.warning(f"Missing directory: {cls_dir}")
                continue
            for p in cls_dir.rglob("*"):
                if p.suffix.lower() in self.EXTS:
                    self.samples.append((str(p), label_idx))

        log.info(f"Dataset[{split}] : {len(self.samples)} samples")

        # ── Transforms ────────────────────────────────────────────────────
        if augment:
            self.transform = A.Compose([
                A.Resize(IMG_H, IMG_W),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.4),
                A.HueSaturationValue(p=0.3),
                A.GaussNoise(p=0.2),
                A.CoarseDropout(max_holes=8, max_height=20, max_width=20, p=0.2),
                A.Rotate(limit=15, p=0.3),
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
        path, label = self.samples[idx]
        img = cv2.imread(path)
        if img is None:
            # Return a blank image on read failure
            img = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = self.transform(image=img)["image"]
        return img, label


# ── Metrics helpers ───────────────────────────────────────────────────────────

def accuracy(preds, targets):
    return (preds == targets).float().mean().item()


# ── Training loop ─────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for imgs, labels in tqdm(loader, desc="  Train", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds       = logits.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for imgs, labels in tqdm(loader, desc="  Eval", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        logits = model(imgs)
        loss   = criterion(logits, labels)

        total_loss += loss.item() * imgs.size(0)
        preds       = logits.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return total_loss / total, correct / total, np.array(all_preds), np.array(all_labels)


def plot_confusion_matrix(y_true, y_pred, classes, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes)
    plt.title("Confusion Matrix — Drowsiness Classifier")
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    log.info(f"Confusion matrix saved → {save_path}")


def save_training_curves(train_losses, val_losses, train_accs, val_accs, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs = range(1, len(train_losses) + 1)

    ax1.plot(epochs, train_losses, label="Train")
    ax1.plot(epochs, val_losses, label="Val")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    ax2.plot(epochs, train_accs, label="Train")
    ax2.plot(epochs, val_accs, label="Val")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # ── Device ────────────────────────────────────────────────────────────
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    log.info(f"Device: {device}")

    # ── Data ──────────────────────────────────────────────────────────────
    train_ds = DrowsinessDataset("train", augment=True)
    val_ds   = DrowsinessDataset("val",   augment=False)
    test_ds  = DrowsinessDataset("test",  augment=False)

    if len(train_ds) == 0:
        log.error("No training data found. Run prepare_drowsiness.py first.")
        return

    BS = D_CFG["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=BS, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=BS, shuffle=False,
                              num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds, batch_size=BS, shuffle=False,
                              num_workers=4, pin_memory=True)

    # ── Model / Loss / Optimiser ──────────────────────────────────────────
    model     = build_drowsiness_model(CFG, device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(),
                             lr=D_CFG["lr"],
                             weight_decay=D_CFG["weight_decay"])
    scheduler = optim.lr_scheduler.StepLR(optimizer,
                                           step_size=D_CFG["scheduler_step"],
                                           gamma=D_CFG["scheduler_gamma"])

    # ── Training ──────────────────────────────────────────────────────────
    best_val_acc = 0.0
    best_ckpt    = D_CFG["checkpoint"]
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    log.info(f"Starting training for {D_CFG['epochs']} epochs")

    for epoch in range(1, D_CFG["epochs"] + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0
        log.info(
            f"Epoch {epoch:3d}/{D_CFG['epochs']} | "
            f"Train  loss={train_loss:.4f}  acc={train_acc:.4f} | "
            f"Val    loss={val_loss:.4f}  acc={val_acc:.4f} | "
            f"LR={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s"
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        # ── Checkpoint ────────────────────────────────────────────────────
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch":            epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state":  optimizer.state_dict(),
                "val_acc":          val_acc,
                "cfg":              D_CFG,
            }, best_ckpt)
            log.info(f"  ✓ New best checkpoint saved (val_acc={val_acc:.4f})")

    # ── Save latest epoch ──────────────────────────────────────────────────
    latest_path = str(CKPT_DIR / "drowsiness_latest.pth")
    torch.save(model.state_dict(), latest_path)

    # ── Test evaluation ───────────────────────────────────────────────────
    log.info("Loading best checkpoint for test evaluation …")
    best_state = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(best_state["model_state_dict"])

    test_loss, test_acc, y_pred, y_true = evaluate(model, test_loader, criterion, device)
    log.info(f"Test  loss={test_loss:.4f}  acc={test_acc:.4f}")

    print("\n── Classification Report ──────────────────────────────")
    print(classification_report(y_true, y_pred, target_names=CLASSES))

    # ── Plots ─────────────────────────────────────────────────────────────
    os.makedirs("logs", exist_ok=True)
    plot_confusion_matrix(y_true, y_pred, CLASSES, "logs/drowsiness_confusion_matrix.png")
    save_training_curves(
        history["train_loss"], history["val_loss"],
        history["train_acc"],  history["val_acc"],
        "logs/drowsiness_training_curves.png",
    )

    log.info("Training complete ✓")


if __name__ == "__main__":
    main()
