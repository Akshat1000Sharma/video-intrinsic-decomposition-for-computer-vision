from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def _import_intrinsic_pipeline():
    try:
        from intrinsic.pipeline import load_models, run_pipeline
        return load_models, run_pipeline
    except ImportError as exc:
        raise ImportError(
            "The compphoto/Intrinsic package is not installed.\n"
            "Install it with:\n"
            "    pip install https://github.com/compphoto/Intrinsic/archive/main.zip\n"
            "Also install the required helper library:\n"
            "    pip install git+https://github.com/ccareaga/chrislib.git"
        ) from exc


_GAMMA = 2.2


def _linear_to_srgb(arr: np.ndarray) -> np.ndarray:
    arr = np.clip(arr, 0.0, 1.0)
    arr = np.power(arr, 1.0 / _GAMMA)
    return (arr * 255.0).astype(np.uint8)


def _bgr_uint8_to_rgb_linear(bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.power(rgb, _GAMMA)


class IntrinsicDecomposer:

    def __init__(
        self,
        device: str = "cpu",
        weights_path: Optional[str | Path] = None,
        model_version: str = "v2",
    ) -> None:
        if device != "cpu":
            logger.warning(
                "IntrinsicDecomposer: device=%s requested but only 'cpu' is "
                "supported.  Falling back to CPU.",
                device,
            )
        self.device = "cpu"
        self.model_version = model_version
        self.weights_path = Path(weights_path) if weights_path else None

        self._models: Optional[dict] = None

    def _load_models(self) -> dict:
        load_models, _ = _import_intrinsic_pipeline()

        logger.info(
            "Loading compphoto/Intrinsic models (version=%s) ...",
            self.model_version,
        )

        if self.weights_path and self.weights_path.exists():
            logger.info("Using local weights: %s", self.weights_path)
            models = load_models(str(self.weights_path))
        else:
            if self.weights_path:
                logger.warning(
                    "Local weights not found at %s - "
                    "falling back to auto-download via load_models('%s').",
                    self.weights_path,
                    self.model_version,
                )
            models = load_models(self.model_version)

        for name, obj in models.items():
            if isinstance(obj, torch.nn.Module):
                obj.to("cpu")
                obj.eval()
                logger.debug("  model['%s'] -> cpu, eval()", name)

        logger.info("compphoto/Intrinsic models loaded.")
        return models

    @property
    def models(self) -> dict:
        if self._models is None:
            self._models = self._load_models()
        return self._models

    def decompose(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, run_pipeline = _import_intrinsic_pipeline()

        orig_h, orig_w = frame.shape[:2]

        rgb_linear = _bgr_uint8_to_rgb_linear(frame)

        with torch.no_grad():
            results = run_pipeline(
                self.models,
                rgb_linear,
            )

        alb: np.ndarray = results["hr_alb"]
        shd: np.ndarray = results["dif_shd"]

        if shd.ndim == 2:
            shd = np.stack([shd, shd, shd], axis=-1)
        if alb.ndim == 2:
            alb = np.stack([alb, alb, alb], axis=-1)

        def _to_bgr_uint8(arr: np.ndarray) -> np.ndarray:
            uint8_rgb = _linear_to_srgb(arr)
            if uint8_rgb.shape[:2] != (orig_h, orig_w):
                uint8_rgb = cv2.resize(
                    uint8_rgb, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
                )
            return cv2.cvtColor(uint8_rgb, cv2.COLOR_RGB2BGR)

        reflectance = _to_bgr_uint8(alb)
        shading = _to_bgr_uint8(shd)

        return reflectance, shading

    @staticmethod
    def reconstruct(
        reflectance: np.ndarray,
        shading: np.ndarray,
    ) -> np.ndarray:
        ref_f = reflectance.astype(np.float32) / 255.0
        sha_f = shading.astype(np.float32) / 255.0
        reconstructed = np.clip(ref_f * sha_f * 255.0, 0, 255).astype(np.uint8)
        return reconstructed
