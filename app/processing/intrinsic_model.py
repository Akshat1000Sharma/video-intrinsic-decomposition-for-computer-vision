"""
intrinsic_model.py
==================
Adapter layer between the application and the compphoto/Intrinsic pipeline.

The custom IntrinsicUNet training architecture has been removed.  All
decomposition is now performed by IntrinsicDecomposer which wraps the
multi-stage ordinal-shading pipeline from:

    Careaga & Aksoy, TOG 2023 / TOG 2024
    https://github.com/compphoto/Intrinsic

Weights are always loaded via the upstream load_models() call which reads
from the torch cache (~/.cache/torch/hub) — no explicit local path needed.

Public API (unchanged from previous version):
    manager = IntrinsicModelManager()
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
    Adapter that delegates inference to IntrinsicDecomposer.

    Parameters
    ----------
    weights_path : ignored — always None; weights loaded from torch cache.
    input_size   : retained for API compatibility; pipeline resizes internally.
    device       : compute device (only "cpu" is supported).
    """

    def __init__(
        self,
        weights_path=None,
        input_size: int = 256,
        device: str = "cpu",
    ) -> None:
        self.input_size = input_size
        self.device = device
        self._decomposer: Optional[IntrinsicDecomposer] = None

    @property
    def decomposer(self) -> IntrinsicDecomposer:
        if self._decomposer is None:
            logger.info("Initialising IntrinsicDecomposer (device=%s) …", self.device)
            self._decomposer = IntrinsicDecomposer(
                device=self.device,
                weights_path=None,      # always use torch cache
                model_version="v2",
            )
        return self._decomposer

    def infer(self, bgr_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Run intrinsic decomposition on a single BGR uint8 frame.

        Returns
        -------
        reflectance : (H, W, 3) uint8 BGR
        shading     : (H, W, 3) uint8 BGR
        """
        return self.decomposer.decompose(bgr_frame)

    @staticmethod
    def reconstruct(
        reflectance: np.ndarray,
        shading: np.ndarray,
    ) -> np.ndarray:
        """Reconstruct frame as reflectance ⊗ shading → BGR uint8."""
        return IntrinsicDecomposer.reconstruct(reflectance, shading)
