"""
Temporal consistency filtering for video frame sequences.

Techniques
----------
1. Exponential Moving Average (EMA)
   Each output frame is a weighted blend of the current frame and the
   previous output frame.  High alpha → more smoothing (heavier history).

2. Temporal Window Averaging
   Each frame is replaced by the mean of a symmetric window of neighbours.
   More expensive but produces smoother output for high-motion sequences.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np

logger = logging.getLogger(__name__)


def exponential_moving_average(
    frames: List[np.ndarray],
    alpha: float = 0.5,
) -> List[np.ndarray]:
    """
    Apply EMA smoothing across a frame sequence.

    Parameters
    ----------
    frames : list of (H, W, 3) uint8 BGR frames
    alpha  : smoothing factor in [0, 1].
             0 = no smoothing (output == input)
             1 = maximum smoothing (all frames equal to first frame)

    Returns
    -------
    List of smoothed frames (same shape/dtype as input)
    """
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
    """
    Replace each frame with the mean of a symmetric temporal window.

    Parameters
    ----------
    frames : list of (H, W, 3) uint8 BGR frames
    window : number of frames in the averaging window (must be odd >= 1)

    Returns
    -------
    List of filtered frames
    """
    if not frames:
        return []

    window = max(1, window | 1)  # ensure odd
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
    """
    Combined consistency filter.

    Applies:
    1. EMA with alpha=filter_strength
    2. Temporal window averaging with size=smoothing_window

    Parameters
    ----------
    frames           : input frame list
    filter_strength  : EMA alpha [0, 1]
    smoothing_window : temporal averaging window size (odd int)

    Returns
    -------
    Filtered frames
    """
    logger.info(
        "Applying consistency filter | strength=%.2f window=%d",
        filter_strength,
        smoothing_window,
    )
    frames = exponential_moving_average(frames, alpha=filter_strength)
    frames = temporal_window_filter(frames, window=smoothing_window)
    return frames
