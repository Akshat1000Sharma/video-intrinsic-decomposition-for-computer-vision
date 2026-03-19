"""
Inference service — thin wrapper around IntrinsicModelManager.

Provides a module-level singleton so the model is loaded once and
reused across requests (lazy loading on first inference call).
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np

from app.config import settings
from app.processing.intrinsic_model import IntrinsicModelManager

logger = logging.getLogger(__name__)

# Module-level singleton
_manager: IntrinsicModelManager | None = None


def get_model_manager() -> IntrinsicModelManager:
    """Return the singleton IntrinsicModelManager, initialising on first call."""
    global _manager
    if _manager is None:
        logger.info("Initialising IntrinsicModelManager …")
        _manager = IntrinsicModelManager(
            weights_path=settings.weights_path,
            input_size=settings.model_input_size,
            device=settings.device,
        )
    return _manager


def run_intrinsic_decomposition(
    frames: List[np.ndarray],
) -> List[np.ndarray]:
    """
    Run per-frame intrinsic decomposition and reconstruct output frames.

    Parameters
    ----------
    frames : list of (H, W, 3) uint8 BGR frames

    Returns
    -------
    List of reconstructed (H, W, 3) uint8 BGR frames (reflectance × shading)
    """
    manager = get_model_manager()
    reconstructed: List[np.ndarray] = []

    logger.info("Running intrinsic decomposition on %d frames …", len(frames))

    for idx, frame in enumerate(frames):
        reflectance, shading = manager.infer(frame)
        rec = manager.reconstruct(reflectance, shading)
        reconstructed.append(rec)

        if (idx + 1) % 50 == 0:
            logger.info("  Processed %d / %d frames", idx + 1, len(frames))

    logger.info("Intrinsic decomposition complete.")
    return reconstructed
