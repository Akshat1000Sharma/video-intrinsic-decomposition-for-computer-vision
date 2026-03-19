from __future__ import annotations

import logging
from typing import List

import numpy as np

logger = logging.getLogger(__name__)


def exponential_moving_average(
    frames: List[np.ndarray],
    alpha: float = 0.5,
) -> List[np.ndarray]:
    if not frames:
        return []

    alpha = float(np.clip(alpha, 0.0, 1.0))
    logger.info("EMA filter | frames=%d alpha=%.3f", len(frames), alpha)

    smoothed: List[np.ndarray] = []
    prev = frames[0].astype(np.float32)

    for frame in frames:
        curr = frame.astype(np.float32)
        blended = alpha * prev + (1.0 - alpha) * curr
        prev = blended
        smoothed.append(np.clip(blended, 0, 255).astype(np.uint8))

    return smoothed


def temporal_window_filter(
    frames: List[np.ndarray],
    window: int = 5,
) -> List[np.ndarray]:
    if not frames:
        return []

    window = max(1, window | 1)
    half = window // 2
    n = len(frames)
    float_frames = [f.astype(np.float32) for f in frames]

    logger.info("Temporal window filter | frames=%d window=%d", n, window)

    result: List[np.ndarray] = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        patch = float_frames[lo:hi]
        mean_frame = np.mean(patch, axis=0)
        result.append(np.clip(mean_frame, 0, 255).astype(np.uint8))

    return result


def apply_consistency_filter(
    frames: List[np.ndarray],
    filter_strength: float = 0.5,
    smoothing_window: int = 5,
) -> List[np.ndarray]:
    logger.info(
        "Applying consistency filter | strength=%.2f window=%d",
        filter_strength,
        smoothing_window,
    )
    frames = exponential_moving_average(frames, alpha=filter_strength)
    frames = temporal_window_filter(frames, window=smoothing_window)
    return frames
