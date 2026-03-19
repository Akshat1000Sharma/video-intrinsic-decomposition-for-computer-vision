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
    if not frames:
        return []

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
