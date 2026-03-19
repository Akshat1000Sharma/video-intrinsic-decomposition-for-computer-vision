"""
Inference service — orchestrates per-frame decomposition with progress logging.

Provides a module-level singleton so the model is loaded once and
reused across requests (lazy loading on first inference call).
"""

from __future__ import annotations

import logging
import time
from typing import List

import numpy as np

from app.config import settings
from app.processing.intrinsic_model import IntrinsicModelManager

logger = logging.getLogger(__name__)

_manager: IntrinsicModelManager | None = None


def get_model_manager() -> IntrinsicModelManager:
    """Return the singleton IntrinsicModelManager, initialising on first call."""
    global _manager
    if _manager is None:
        logger.info("Initialising IntrinsicModelManager …")
        _manager = IntrinsicModelManager(
            weights_path=None,          # always auto-load from torch cache
            input_size=settings.model_input_size,
            device=settings.device,
        )
    return _manager


def run_intrinsic_decomposition(
    frames: List[np.ndarray],
) -> List[np.ndarray]:
    """
    Run per-frame intrinsic decomposition and reconstruct output frames,
    emitting detailed progress logs throughout.

    Parameters
    ----------
    frames : list of (H, W, 3) uint8 BGR frames

    Returns
    -------
    List of reconstructed (H, W, 3) uint8 BGR frames (reflectance × shading)
    """
    manager = get_model_manager()
    total = len(frames)

    logger.info("━━━ Decomposition started | total_frames=%d ━━━", total)
    stage_start = time.perf_counter()
    reconstructed: List[np.ndarray] = []

    for idx, frame in enumerate(frames):
        frame_start = time.perf_counter()
        reflectance, shading = manager.infer(frame)
        rec = manager.reconstruct(reflectance, shading)
        reconstructed.append(rec)

        elapsed = time.perf_counter() - stage_start
        frame_ms = (time.perf_counter() - frame_start) * 1000
        pct = (idx + 1) / total * 100

        # Log every frame at DEBUG; every 10 frames (or last) at INFO
        msg = (
            "  Frame %d / %d  (%.1f%%)  |  frame_time=%.0fms  |  elapsed=%.1fs",
            idx + 1, total, pct, frame_ms, elapsed,
        )
        if (idx + 1) % 10 == 0 or idx + 1 == total:
            remaining = (elapsed / (idx + 1)) * (total - idx - 1) if idx > 0 else 0
            logger.info(
                "  Frame %d / %d  (%.1f%%)  |  %.0fms/frame  |  "
                "elapsed=%.1fs  |  ETA=%.1fs",
                idx + 1, total, pct, frame_ms, elapsed, remaining,
            )
        else:
            logger.debug(
                "  Frame %d / %d  (%.1f%%)  |  %.0fms/frame",
                idx + 1, total, pct, frame_ms,
            )

    total_elapsed = time.perf_counter() - stage_start
    avg_ms = (total_elapsed / total * 1000) if total > 0 else 0
    logger.info(
        "━━━ Decomposition complete | frames=%d  total=%.1fs  avg=%.0fms/frame ━━━",
        total, total_elapsed, avg_ms,
    )
    return reconstructed
