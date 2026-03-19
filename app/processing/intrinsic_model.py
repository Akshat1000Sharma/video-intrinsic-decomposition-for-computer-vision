from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from models.intrinsic_decomposer import IntrinsicDecomposer

logger = logging.getLogger(__name__)


class IntrinsicModelManager:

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
            logger.info("Initialising IntrinsicDecomposer (device=%s) ...", self.device)
            self._decomposer = IntrinsicDecomposer(
                device=self.device,
                weights_path=None,
                model_version="v2",
            )
        return self._decomposer

    def infer(self, bgr_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.decomposer.decompose(bgr_frame)

    @staticmethod
    def reconstruct(
        reflectance: np.ndarray,
        shading: np.ndarray,
    ) -> np.ndarray:
        return IntrinsicDecomposer.reconstruct(reflectance, shading)
