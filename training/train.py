"""
=============================================================================
Intrinsic Decomposition Model — Standalone Training Script
=============================================================================

PURPOSE
-------
Train the IntrinsicUNet model for video intrinsic decomposition.
This script is COMPLETELY INDEPENDENT from the backend.

USAGE (Kaggle / local GPU)
--------------------------
1. Upload this script (or copy into a Kaggle Notebook cell).
2. Set DATA_ROOT to point at your dataset directory.
3. Run: python train.py
4. Download the output file: model_weights.pth
5. Place it at: <project_root>/models/weights/model_weights.pth

ARCHITECTURE NOTE
-----------------
This file intentionally does NOT import any backend modules.
The model class is redefined here so training is fully self-contained.

DATASET EXPECTED FORMAT
-----------------------
DATA_ROOT/
    images/          ← input RGB frames (PNG/JPG)
        0001.png
        0002.png
        ...
    reflectance/     ← ground-truth reflectance images
        0001.png
        ...
    shading/         ← ground-truth shading images
        0001.png
        ...

If you don't have paired data, see the SyntheticDataset class below which
generates synthetic training pairs on-the-fly.
=============================================================================
"""

import logging
import os
import random
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "./data"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "."))
WEIGHTS_FILE = OUTPUT_DIR / "model_weights.pth"

EPOCHS = int(os.environ.get("EPOCHS", "30"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "8"))
LR = float(os.environ.get("LR", "1e-3"))
IMG_SIZE = int(os.environ.get("IMG_SIZE", "256"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAVE_EVERY = 5  # save checkpoint every N epochs
SEED = 42

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Model (self-contained copy — no backend imports)
# ---------------------------------------------------------------------------

class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        dh = skip.size(2) - x.size(2)
        dw = skip.size(3) - x.size(3)
        x = nn.functional.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class IntrinsicUNet(nn.Module):
    """
    Lightweight U-Net for intrinsic image decomposition.
    Input:  (B, 3, H, W)  — RGB [0, 1]
    Output: (B, 3, H, W) reflectance, (B, 3, H, W) shading  — both in [0, 1]
    """

    def __init__(self, base_ch: int = 32) -> None:
        super().__init__()
        self.inc = DoubleConv(3, base_ch)
        self.d1 = Down(base_ch, base_ch * 2)
        self.d2 = Down(base_ch * 2, base_ch * 4)
        self.d3 = Down(base_ch * 4, base_ch * 8)
        self.u1 = Up(base_ch * 8 + base_ch * 4, base_ch * 4)
        self.u2 = Up(base_ch * 4 + base_ch * 2, base_ch * 2)
        self.u3 = Up(base_ch * 2 + base_ch, base_ch)
        self.reflectance_head = nn.Sequential(nn.Conv2d(base_ch, 3, 1), nn.Sigmoid())
        self.shading_head = nn.Sequential(nn.Conv2d(base_ch, 3, 1), nn.Sigmoid())

    def forward(self, x):
        x0 = self.inc(x)
        x1 = self.d1(x0)
        x2 = self.d2(x1)
        x3 = self.d3(x2)
        y = self.u1(x3, x2)
        y = self.u2(y, x1)
        y = self.u3(y, x0)
        return self.reflectance_head(y), self.shading_head(y)


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

class SyntheticDataset(Dataset):
    """
    Generates synthetic training pairs on-the-fly for development/testing.

    A 'ground truth' is created by:
      - reflectance: random colour patches (checkerboard-like)
      - shading:     smooth gradient

    The input image is reflectance * shading (per the intrinsic image model).
    """

    def __init__(self, size: int = 1000, img_size: int = 256) -> None:
        self.size = size
        self.img_size = img_size

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(idx)
        H = W = self.img_size

        # Reflectance: random colour patches
        reflectance = rng.uniform(0.1, 0.9, (3, H, W)).astype(np.float32)
        block = H // 4
        for r in range(4):
            for c in range(4):
                colour = rng.uniform(0.1, 0.9, 3).astype(np.float32)
                reflectance[:, r * block:(r + 1) * block, c * block:(c + 1) * block] = colour[:, None, None]

        # Shading: smooth radial gradient
        y_lin = np.linspace(0, 1, H, dtype=np.float32)
        x_lin = np.linspace(0, 1, W, dtype=np.float32)
        xx, yy = np.meshgrid(x_lin, y_lin)
        cx, cy = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8)
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        shading_1ch = np.clip(1.0 - dist, 0.1, 1.0).astype(np.float32)
        shading = np.stack([shading_1ch] * 3, axis=0)

        # Input image
        image = np.clip(reflectance * shading, 0, 1)

        return (
            torch.from_numpy(image),
            torch.from_numpy(reflectance),
            torch.from_numpy(shading),
        )


class PairedImageDataset(Dataset):
    """
    Loads pre-existing paired (image, reflectance, shading) from disk.

    DATA_ROOT/images/       → input images
    DATA_ROOT/reflectance/  → reflectance ground truth
    DATA_ROOT/shading/      → shading ground truth
    """

    def __init__(self, data_root: Path, img_size: int = 256) -> None:
        from PIL import Image as PILImage
        self.PILImage = PILImage
        self.img_size = img_size
        self.images = sorted((data_root / "images").glob("*.[pj][np][g]*"))
        assert len(self.images) > 0, f"No images found in {data_root / 'images'}"
        logger.info("Found %d images in %s", len(self.images), data_root)

    def __len__(self) -> int:
        return len(self.images)

    def _load(self, path: Path) -> torch.Tensor:
        img = self.PILImage.open(path).convert("RGB").resize(
            (self.img_size, self.img_size), self.PILImage.BILINEAR
        )
        arr = np.array(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    def __getitem__(self, idx: int):
        img_path = self.images[idx]
        name = img_path.name
        ref_path = img_path.parent.parent / "reflectance" / name
        sha_path = img_path.parent.parent / "shading" / name
        return self._load(img_path), self._load(ref_path), self._load(sha_path)


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def reconstruction_loss(
    pred_ref: torch.Tensor,
    pred_sha: torch.Tensor,
    gt_ref: torch.Tensor,
    gt_sha: torch.Tensor,
    input_img: torch.Tensor,
) -> torch.Tensor:
    """
    Combined loss:
    1. L1 on predicted reflectance vs ground truth reflectance
    2. L1 on predicted shading vs ground truth shading
    3. Reconstruction consistency: ||pred_ref * pred_sha - input_img||_1
    """
    l_ref = nn.functional.l1_loss(pred_ref, gt_ref)
    l_sha = nn.functional.l1_loss(pred_sha, gt_sha)
    reconstructed = pred_ref * pred_sha
    l_rec = nn.functional.l1_loss(reconstructed, input_img)
    return l_ref + l_sha + 0.5 * l_rec


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: IntrinsicUNet,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    device: str,
    epoch: int,
) -> float:
    model.train()
    total_loss = 0.0

    for batch_idx, (imgs, refs, shas) in enumerate(loader):
        imgs = imgs.to(device)
        refs = refs.to(device)
        shas = shas.to(device)

        optimizer.zero_grad()
        pred_ref, pred_sha = model(imgs)
        loss = reconstruction_loss(pred_ref, pred_sha, refs, shas, imgs)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

        if (batch_idx + 1) % 20 == 0:
            logger.info(
                "Epoch %d | batch %d/%d | loss=%.4f",
                epoch, batch_idx + 1, len(loader), loss.item(),
            )

    return total_loss / max(len(loader), 1)


@torch.no_grad()
def validate(
    model: IntrinsicUNet,
    loader: DataLoader,
    device: str,
) -> float:
    model.eval()
    total_loss = 0.0
    for imgs, refs, shas in loader:
        imgs, refs, shas = imgs.to(device), refs.to(device), shas.to(device)
        pred_ref, pred_sha = model(imgs)
        loss = reconstruction_loss(pred_ref, pred_sha, refs, shas, imgs)
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


def save_checkpoint(model: IntrinsicUNet, path: Path, epoch: int) -> None:
    ckpt_path = path.parent / f"checkpoint_epoch_{epoch:04d}.pth"
    torch.save(model.state_dict(), ckpt_path)
    logger.info("Checkpoint saved → %s", ckpt_path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    seed_everything(SEED)
    logger.info("=== Intrinsic Decomposition Training ===")
    logger.info("Device: %s", DEVICE)
    logger.info("Epochs: %d | Batch: %d | LR: %.5f | IMG_SIZE: %d", EPOCHS, BATCH_SIZE, LR, IMG_SIZE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Dataset selection
    if (DATA_ROOT / "images").exists():
        logger.info("Using PairedImageDataset from %s", DATA_ROOT)
        full_dataset = PairedImageDataset(DATA_ROOT, img_size=IMG_SIZE)
        n_val = max(1, int(len(full_dataset) * 0.1))
        n_train = len(full_dataset) - n_val
        train_ds, val_ds = torch.utils.data.random_split(
            full_dataset, [n_train, n_val],
            generator=torch.Generator().manual_seed(SEED),
        )
    else:
        logger.warning(
            "DATA_ROOT/images not found at %s — using SyntheticDataset for demonstration.",
            DATA_ROOT,
        )
        train_ds = SyntheticDataset(size=2000, img_size=IMG_SIZE)
        val_ds = SyntheticDataset(size=200, img_size=IMG_SIZE)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=2, pin_memory=(DEVICE == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=2, pin_memory=(DEVICE == "cuda"),
    )

    model = IntrinsicUNet(base_ch=32).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_loss = float("inf")
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, DEVICE, epoch)
        val_loss = validate(model, val_loader, DEVICE)
        scheduler.step()

        logger.info(
            "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | lr=%.6f",
            epoch, EPOCHS, train_loss, val_loss,
            optimizer.param_groups[0]["lr"],
        )

        if epoch % SAVE_EVERY == 0:
            save_checkpoint(model, WEIGHTS_FILE, epoch)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), WEIGHTS_FILE)
            logger.info("✓ New best model saved → %s (val_loss=%.4f)", WEIGHTS_FILE, val_loss)

    logger.info("Training complete. Final weights: %s", WEIGHTS_FILE)
    logger.info(
        "\n"
        "=== NEXT STEPS ===\n"
        "1. Download: %s\n"
        "2. Place at: <project_root>/models/weights/model_weights.pth\n"
        "3. Start backend: uvicorn app.main:app --reload",
        WEIGHTS_FILE,
    )


if __name__ == "__main__":
    main()
