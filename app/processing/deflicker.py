"""
Video deflickering module.

Techniques
----------
1. Luminance stabilisation
   Computes the mean luminance of each frame and scales pixels so that
   the per-frame mean tracks a globally computed target luminance.

2. Frame intensity normalisation
   Histogram-based global normalisation that stretches per-frame pixel
   ranges to a consistent [min_out, max_out] band.
"""

from __future__ import annotations

import logging
from typing import List

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def luminance_stabilise(
    frames: List[np.ndarray],
    target_luminance: float | None = None,
) -> List[np.ndarray]:
    """
    Scale each frame so its mean luminance matches a target.

    Parameters
    ----------
    frames            : list of (H, W, 3) uint8 BGR frames
    target_luminance  : desired mean luminance [0, 255].
                        If None, uses the global mean across all frames.

    Returns
    -------
    Luminance-stabilised frame list
    """
    if not frames:
        return []

    # Compute per-frame mean luminance (in YUV Y-channel)
    per_frame_lum = []
    for frame in frames:
        yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
        per_frame_lum.append(float(yuv[:, :, 0].mean()))

    if target_luminance is None:
        target_luminance = float(np.mean(per_frame_lum))

    logger.info(
        "Luminance stabilisation | frames=%d target_luminance=%.2f",
        len(frames),
        target_luminance,
    )

    stabilised: List[np.ndarray] = []
    for frame, lum in zip(frames, per_frame_lum):
        if lum < 1e-6:
            stabilised.append(frame)
            continue
        scale = target_luminance / lum
        scaled = np.clip(frame.astype(np.float32) * scale, 0, 255).astype(np.uint8)
        stabilised.append(scaled)

    return stabilised


def intensity_normalise(
    frames: List[np.ndarray],
    min_out: int = 5,
    max_out: int = 250,
) -> List[np.ndarray]:
    """
    Stretch each frame's pixel range to [min_out, max_out].

    Parameters
    ----------
    frames   : list of (H, W, 3) uint8 BGR frames
    min_out  : lower bound of output pixel range
    max_out  : upper bound of output pixel range

    Returns
    -------
    Normalised frame list
    """
    if not frames:
        return []

    logger.info(
        "Intensity normalisation | frames=%d output_range=[%d, %d]",
        len(frames),
        min_out,
        max_out,
    )

    result: List[np.ndarray] = []
    for frame in frames:
        lo = float(frame.min())
        hi = float(frame.max())
        if hi - lo < 1e-6:
            result.append(frame)
            continue
        stretched = (frame.astype(np.float32) - lo) / (hi - lo)
        stretched = stretched * (max_out - min_out) + min_out
        result.append(np.clip(stretched, 0, 255).astype(np.uint8))

    return result


def deflicker(
    frames: List[np.ndarray],
    brightness_adjustment: float = 1.0,
    target_luminance: float | None = None,
) -> List[np.ndarray]:
    """
    Full deflickering pass.

    Applies:
    1. Luminance stabilisation
    2. Intensity normalisation
    3. Optional brightness multiplier

    Parameters
    ----------
    frames               : input frame list
    brightness_adjustment: final multiplicative brightness factor
    target_luminance     : passed through to luminance_stabilise

    Returns
    -------
    Deflickered frame list
    """
    logger.info(
        "Deflickering | frames=%d brightness_adjustment=%.3f",
        len(frames),
        brightness_adjustment,
    )
    frames = luminance_stabilise(frames, target_luminance=target_luminance)
    frames = intensity_normalise(frames)

    if brightness_adjustment != 1.0:
        frames = [
            np.clip(f.astype(np.float32) * brightness_adjustment, 0, 255).astype(np.uint8)
            for f in frames
        ]

    return frames
