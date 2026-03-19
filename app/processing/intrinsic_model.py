"""
Intrinsic decomposition model definition and inference.

Architecture
------------
A lightweight U-Net style encoder-decoder that predicts:
  - reflectance (albedo) layer  — material / colour information
  - shading layer               — illumination / lighting information

The model is designed for CPU-only inference (batch_size=1).

Training
--------
This module is INFERENCE ONLY.
Training lives in training/train.py and must be run independently.
Weights are loaded from models/weights/model_weights.pth.

Fallback
--------
If the weights file is absent the model uses random initialisation and
a warning is emitted.  The pipeline continues with unrefined output so
the API remains functional during development.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model Architecture
# ---------------------------------------------------------------------------

class DoubleConv(nn.Module):
    """Two consecutive Conv → BN → ReLU blocks."""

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Down(nn.Module):
    """MaxPool → DoubleConv."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Up(nn.Module):
    """Bilinear upsample + skip-connection + DoubleConv."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Pad if spatial dims mismatch
        dh = skip.size(2) - x.size(2)
        dw = skip.size(3) - x.size(3)
        x = nn.functional.pad(x, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class IntrinsicUNet(nn.Module):
    """
    Lightweight U-Net for intrinsic image decomposition.

    Input  : (B, 3, H, W)  — RGB image normalised to [0, 1]
    Output : (B, 6, H, W)  — first 3 channels = reflectance, last 3 = shading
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

        # Two separate output heads
        self.reflectance_head = nn.Sequential(
            nn.Conv2d(base_ch, 3, 1), nn.Sigmoid()
        )
        self.shading_head = nn.Sequential(
            nn.Conv2d(base_ch, 3, 1), nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x0 = self.inc(x)
        x1 = self.d1(x0)
        x2 = self.d2(x1)
        x3 = self.d3(x2)

        y = self.u1(x3, x2)
        y = self.u2(y, x1)
        y = self.u3(y, x0)

        reflectance = self.reflectance_head(y)
        shading = self.shading_head(y)
        return reflectance, shading


# ---------------------------------------------------------------------------
# Model Manager (singleton-style lazy loader)
# ---------------------------------------------------------------------------

class IntrinsicModelManager:
    """
    Manages a single IntrinsicUNet instance with lazy loading.

    Usage
    -----
    manager = IntrinsicModelManager(weights_path="models/weights/model_weights.pth")
    reflectance, shading = manager.infer(bgr_frame)
    """

    def __init__(self, weights_path: str | Path, input_size: int = 256) -> None:
        self.weights_path = Path(weights_path)
        self.input_size = input_size
        self._model: Optional[IntrinsicUNet] = None
        self._weights_loaded = False

    def _load(self) -> None:
        """Initialise model and load weights (called once)."""
        logger.info("Loading IntrinsicUNet on CPU …")
        self._model = IntrinsicUNet(base_ch=32)
        self._model.eval()

        if self.weights_path.exists():
            state = torch.load(self.weights_path, map_location="cpu")
            self._model.load_state_dict(state)
            self._weights_loaded = True
            logger.info("Model weights loaded from %s", self.weights_path)
        else:
            self._weights_loaded = False
            logger.warning(
                "Weights file not found at %s. "
                "Running with random initialisation. "
                "Place model_weights.pth in models/weights/ for real inference.",
                self.weights_path,
            )

    @property
    def model(self) -> IntrinsicUNet:
        if self._model is None:
            self._load()
        return self._model  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # Public inference API
    # ------------------------------------------------------------------

    def infer(self, bgr_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Run intrinsic decomposition on a single BGR frame.

        Parameters
        ----------
        bgr_frame : (H, W, 3) uint8 BGR numpy array

        Returns
        -------
        reflectance : (H, W, 3) uint8 BGR array
        shading     : (H, W, 3) uint8 BGR array
        """
        orig_h, orig_w = bgr_frame.shape[:2]

        # Pre-process: BGR → RGB, resize, normalise, add batch dim
        import cv2
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_size, self.input_size))
        tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
        tensor = tensor.unsqueeze(0)  # (1, 3, H, W)

        with torch.no_grad():
            ref_t, sha_t = self.model(tensor)

        # Post-process: squeeze, to numpy, resize back, RGB → BGR
        def to_bgr(t: torch.Tensor) -> np.ndarray:
            arr = (t.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            arr = cv2.resize(arr, (orig_w, orig_h))
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

        return to_bgr(ref_t), to_bgr(sha_t)

    def reconstruct(
        self,
        reflectance: np.ndarray,
        shading: np.ndarray,
    ) -> np.ndarray:
        """
        Reconstruct frame from reflectance × shading (element-wise multiply).

        Parameters
        ----------
        reflectance : (H, W, 3) uint8 BGR
        shading     : (H, W, 3) uint8 BGR

        Returns
        -------
        Reconstructed (H, W, 3) uint8 BGR frame
        """
        ref_f = reflectance.astype(np.float32) / 255.0
        sha_f = shading.astype(np.float32) / 255.0
        reconstructed = np.clip(ref_f * sha_f * 255.0, 0, 255).astype(np.uint8)
        return reconstructed
