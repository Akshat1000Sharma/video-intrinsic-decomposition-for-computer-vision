"""
intrinsic_model.py
==================
Adapter layer between the application's inference service and the
compphoto/Intrinsic pipeline.

The custom IntrinsicUNet architecture has been removed.  All decomposition
is now performed by IntrinsicDecomposer, which wraps the multi-stage
ordinal-shading pipeline from:

    Careaga & Aksoy, "Intrinsic Image Decomposition via Ordinal Shading", TOG 2023
    Careaga & Aksoy, "Colorful Diffuse Intrinsic Image Decomposition in the Wild", TOG 2024
    https://github.com/compphoto/Intrinsic

IntrinsicModelManager preserves the same public API as the old class so
that inference_service.py and the rest of the pipeline require no changes:

    manager = IntrinsicModelManager(weights_path=..., input_size=...)
    reflectance, shading = manager.infer(bgr_frame)
    reconstructed       = manager.reconstruct(reflectance, shading)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from models.intrinsic_decomposer import IntrinsicDecomposer

logger = logging.getLogger(__name__)


class IntrinsicModelManager:
    """
    Thin adapter that exposes the old IntrinsicModelManager interface while
    delegating all inference to IntrinsicDecomposer.

    Parameters
    ----------
    weights_path : str or Path
        Path to a locally bundled checkpoint (.pth).
        If the file does not exist the upstream load_models() will
        auto-download the weights from GitHub releases.
    input_size : int
        Kept for API compatibility; the upstream pipeline handles resizing
        internally and ignores this value.
    device : str
        Compute device.  Only "cpu" is supported.
    """

    def __init__(
        self,
        weights_path: str | Path = "models/weights/intrinsic_v2.pth",
        input_size: int = 256,
        device: str = "cpu",
    ) -> None:
        self.weights_path = Path(weights_path)
        self.input_size = input_size   # retained for API compat only
        self.device = device
        self._decomposer: Optional[IntrinsicDecomposer] = None

    @property
    def decomposer(self) -> IntrinsicDecomposer:
        if self._decomposer is None:
            logger.info(
                "Initialising IntrinsicDecomposer (weights_path=%s, device=%s) …",
                self.weights_path,
                self.device,
            )
            self._decomposer = IntrinsicDecomposer(
                device=self.device,
                # weights_path=self.weights_path if self.weights_path.exists() else None,
                weights_path=None,
                model_version="v2",
            )
        return self._decomposer

    def infer(self, bgr_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Run intrinsic decomposition on a single BGR uint8 frame.

        Parameters
        ----------
        bgr_frame : np.ndarray  (H, W, 3) uint8 BGR

        Returns
        -------
        reflectance : np.ndarray  (H, W, 3) uint8 BGR
        shading     : np.ndarray  (H, W, 3) uint8 BGR
        """
        return self.decomposer.decompose(bgr_frame)

    @staticmethod
    def reconstruct(
        reflectance: np.ndarray,
        shading: np.ndarray,
    ) -> np.ndarray:
        """
        Reconstruct a frame as reflectance ⊗ shading (element-wise multiply).

        Parameters
        ----------
        reflectance : (H, W, 3) uint8 BGR
        shading     : (H, W, 3) uint8 BGR

        Returns
        -------
        reconstructed : (H, W, 3) uint8 BGR
        """
        return IntrinsicDecomposer.reconstruct(reflectance, shading)
