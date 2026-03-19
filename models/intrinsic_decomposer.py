"""
IntrinsicDecomposer
===================
Inference-only wrapper around the compphoto/Intrinsic pipeline
(Careaga & Aksoy, TOG 2023 / TOG 2024).

The upstream library is installed as a Python package:
    pip install https://github.com/compphoto/Intrinsic/archive/main.zip

It exposes two public symbols:
    intrinsic.pipeline.load_models(version)  -> models dict
    intrinsic.pipeline.run_pipeline(models, image, R0=True) -> results dict

Key output keys used here:
    results['hr_alb']   – high-resolution albedo (reflectance), float32 [0,1]
    results['dif_shd']  – diffuse shading,                       float32 [0,1]

Both outputs are linear (gamma-expanded) and in RGB channel order as
numpy float32 arrays in [0, 1].

Interface contract
------------------
class IntrinsicDecomposer:
    def __init__(self, device="cpu"): ...
    def decompose(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        '''
        Input:
            frame: BGR uint8 image (OpenCV convention)
        Output:
            reflectance: BGR uint8 image
            shading:     BGR uint8 image
        '''

Compatibility with the existing pipeline
-----------------------------------------
The calling code in inference_service.py:
    reflectance, shading = manager.infer(frame)     # old API
is replaced by:
    R, S = decomposer.decompose(frame)              # new API
Both return (BGR uint8, BGR uint8).  The reconstruct() helper is retained
for code that multiplies R × S back together (video_service.py).

CPU-only
--------
The upstream pipeline contains internal calls to .to(device); we force
everything to CPU by setting the CUDA_VISIBLE_DEVICES env var and by
moving tensors explicitly where possible.  `device` is accepted as a
parameter for forward-compatibility but only "cpu" is guaranteed.

Model loading
-------------
On first call to decompose() the models are downloaded from the
compphoto/Intrinsic GitHub releases (~500 MB total) via the upstream
load_models() function and cached in ~/.cache/torch/intrinsic (or
wherever torch/huggingface_hub points).

To pre-download and ship weights locally, run the helper script:
    python models/download_weights.py
which saves the bundled checkpoint to models/weights/intrinsic_v2.pth.
When that file is present, IntrinsicDecomposer loads it directly and
skips the network download.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional: suppress CUDA so all upstream torch ops stay on CPU
# ---------------------------------------------------------------------------
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


# ---------------------------------------------------------------------------
# Lazy import helpers
# ---------------------------------------------------------------------------

def _import_intrinsic_pipeline():
    """Import intrinsic.pipeline, raising a clear error if not installed."""
    try:
        from intrinsic.pipeline import load_models, run_pipeline  # type: ignore
        return load_models, run_pipeline
    except ImportError as exc:
        raise ImportError(
            "The compphoto/Intrinsic package is not installed.\n"
            "Install it with:\n"
            "    pip install https://github.com/compphoto/Intrinsic/archive/main.zip\n"
            "Also install the required helper library:\n"
            "    pip install git+https://github.com/ccareaga/chrislib.git"
        ) from exc


# ---------------------------------------------------------------------------
# Gamma helpers
# ---------------------------------------------------------------------------
_GAMMA = 2.2


def _linear_to_srgb(arr: np.ndarray) -> np.ndarray:
    """Convert linear float32 [0,1] → sRGB uint8."""
    arr = np.clip(arr, 0.0, 1.0)
    arr = np.power(arr, 1.0 / _GAMMA)
    return (arr * 255.0).astype(np.uint8)


def _bgr_uint8_to_rgb_linear(bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 → RGB float32 linear [0,1] (undo sRGB gamma)."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.power(rgb, _GAMMA)


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------

class IntrinsicDecomposer:
    """
    Wraps the compphoto/Intrinsic multi-stage pipeline for inference-only use.

    Parameters
    ----------
    device : str
        Target device.  Only "cpu" is supported at this time.
    weights_path : str or Path or None
        Path to a locally cached bundled checkpoint (.pth).
        If None, the upstream load_models() will auto-download weights.
    model_version : str
        Upstream model version string passed to load_models().
        Use 'v2' for the latest weights (TOG 2024).

    Usage
    -----
    >>> decomposer = IntrinsicDecomposer()
    >>> R, S = decomposer.decompose(bgr_frame)
    """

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

        # Lazy-loaded – populated on first call to decompose()
        self._models: Optional[dict] = None

    # ------------------------------------------------------------------
    # Private: model initialisation
    # ------------------------------------------------------------------

    def _load_models(self) -> dict:
        """Load upstream models (downloads weights on first run)."""
        load_models, _ = _import_intrinsic_pipeline()

        logger.info(
            "Loading compphoto/Intrinsic models (version=%s) …",
            self.model_version,
        )

        # The upstream load_models() accepts either a version string ('v2')
        # or a dict of explicit weight file paths.  When a local bundled
        # checkpoint exists we pass its path; otherwise auto-download.
        if self.weights_path and self.weights_path.exists():
            logger.info("Using local weights: %s", self.weights_path)
            # load_models supports a path string for single-file bundles
            models = load_models(str(self.weights_path))
        else:
            if self.weights_path:
                logger.warning(
                    "Local weights not found at %s — "
                    "falling back to auto-download via load_models('%s').",
                    self.weights_path,
                    self.model_version,
                )
            models = load_models(self.model_version)

        # Force all sub-models to CPU and eval mode
        for name, obj in models.items():
            if isinstance(obj, torch.nn.Module):
                obj.to("cpu")
                obj.eval()
                logger.debug("  model['%s'] → cpu, eval()", name)

        logger.info("compphoto/Intrinsic models loaded.")
        return models

    @property
    def models(self) -> dict:
        """Lazily initialise and cache models."""
        if self._models is None:
            self._models = self._load_models()
        return self._models

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def decompose(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Run intrinsic decomposition on a single video frame.

        Parameters
        ----------
        frame : np.ndarray
            BGR uint8 image as returned by cv2.imread() or VideoCapture.

        Returns
        -------
        reflectance : np.ndarray
            High-resolution albedo layer, BGR uint8, same spatial size as input.
        shading : np.ndarray
            Diffuse shading layer, BGR uint8, same spatial size as input.

        Notes
        -----
        * Input frame is converted BGR → RGB → linear float32 [0,1] before
          being passed to the upstream pipeline (which expects linear RGB).
        * Pipeline outputs (hr_alb, dif_shd) are linear float32 [0,1].
        * Outputs are gamma-encoded (sRGB) and converted back to BGR uint8
          so they are compatible with the rest of the OpenCV-based pipeline.
        * The upstream run_pipeline() resizes internally (R_0 scheme).  The
          returned arrays are already the same resolution as the input.
        """
        _, run_pipeline = _import_intrinsic_pipeline()

        orig_h, orig_w = frame.shape[:2]

        # ---- Pre-processing ------------------------------------------------
        # upstream expects: RGB float32 linear [0,1]
        rgb_linear = _bgr_uint8_to_rgb_linear(frame)

        # ---- Inference (no_grad, eval mode already set) --------------------
        with torch.no_grad():
            results = run_pipeline(
                self.models,
                rgb_linear,  # (H, W, 3) float32 linear
            )

        # ---- Extract outputs -----------------------------------------------
        # hr_alb  : high-res albedo   (H, W, 3) float32 linear [0,1]
        # dif_shd : diffuse shading   (H, W, 3) float32 linear [0,1]
        # If dif_shd is grayscale (H, W) we expand to 3-channel.
        alb: np.ndarray = results["hr_alb"]
        shd: np.ndarray = results["dif_shd"]

        if shd.ndim == 2:
            shd = np.stack([shd, shd, shd], axis=-1)
        if alb.ndim == 2:
            alb = np.stack([alb, alb, alb], axis=-1)

        # ---- Post-processing -----------------------------------------------
        # gamma encode → uint8 → resize to original dims → RGB → BGR
        def _to_bgr_uint8(arr: np.ndarray) -> np.ndarray:
            uint8_rgb = _linear_to_srgb(arr)  # (H', W', 3) uint8 RGB
            if uint8_rgb.shape[:2] != (orig_h, orig_w):
                uint8_rgb = cv2.resize(
                    uint8_rgb, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
                )
            return cv2.cvtColor(uint8_rgb, cv2.COLOR_RGB2BGR)

        reflectance = _to_bgr_uint8(alb)
        shading = _to_bgr_uint8(shd)

        return reflectance, shading

    # ------------------------------------------------------------------
    # Compatibility helper (used by inference_service.py reconstruct())
    # ------------------------------------------------------------------

    @staticmethod
    def reconstruct(
        reflectance: np.ndarray,
        shading: np.ndarray,
    ) -> np.ndarray:
        """
        Reconstruct a frame as reflectance ⊗ shading (element-wise multiply).

        Both inputs and the output are BGR uint8.
        """
        ref_f = reflectance.astype(np.float32) / 255.0
        sha_f = shading.astype(np.float32) / 255.0
        reconstructed = np.clip(ref_f * sha_f * 255.0, 0, 255).astype(np.uint8)
        return reconstructed
