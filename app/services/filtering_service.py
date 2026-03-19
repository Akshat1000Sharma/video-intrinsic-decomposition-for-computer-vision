from __future__ import annotations

import logging
from typing import List

import numpy as np

from app.processing.consistency_filter import apply_consistency_filter
from app.processing.deflicker import deflicker

logger = logging.getLogger(__name__)


def apply_full_filter_pipeline(
    frames: List[np.ndarray],
    filter_strength: float = 0.5,
    smoothing_window: int = 5,
    brightness_adjustment: float = 1.0,
) -> List[np.ndarray]:
    logger.info(
        "Full filter pipeline | frames=%d filter_strength=%.2f "
        "smoothing_window=%d brightness=%.2f",
        len(frames),
        filter_strength,
        smoothing_window,
        brightness_adjustment,
    )
    frames = apply_consistency_filter(
        frames,
        filter_strength=filter_strength,
        smoothing_window=smoothing_window,
    )
    frames = deflicker(frames, brightness_adjustment=brightness_adjustment)
    return frames
