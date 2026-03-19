"""
Core video I/O utilities.

Functions
---------
extract_frames        : Read video → list of BGR numpy frames
assemble_video        : List of BGR frames → write video file
process_frame_placeholder : Grayscale + brightness demo processing
get_video_metadata    : Return fps, width, height, frame_count
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def get_video_metadata(video_path: str | Path) -> dict:
    """
    Return basic metadata for a video file.

    Returns
    -------
    dict with keys: fps, width, height, frame_count, duration_seconds
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    duration = frame_count / fps if fps > 0 else 0.0

    return {
        "fps": fps,
        "width": width,
        "height": height,
        "frame_count": frame_count,
        "duration_seconds": round(duration, 3),
    }


def extract_frames(
    video_path: str | Path,
    max_frames: int = 3000,
) -> Tuple[List[np.ndarray], dict]:
    """
    Extract all frames from a video file.

    Parameters
    ----------
    video_path : path to input video
    max_frames : safety cap to avoid OOM on very long videos

    Returns
    -------
    frames  : list of BGR numpy arrays (H, W, 3)
    metadata: dict from get_video_metadata
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    metadata = get_video_metadata(video_path)
    logger.info(
        "Extracting frames | file=%s fps=%.2f resolution=%dx%d total_frames=%d",
        video_path.name,
        metadata["fps"],
        metadata["width"],
        metadata["height"],
        metadata["frame_count"],
    )

    cap = cv2.VideoCapture(str(video_path))
    frames: List[np.ndarray] = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        if len(frames) >= max_frames:
            logger.warning("Reached max_frames cap (%d). Truncating.", max_frames)
            break

    cap.release()

    if len(frames) == 0:
        raise ValueError("No frames could be extracted. The video may be corrupted.")

    logger.info("Extracted %d frames.", len(frames))
    return frames, metadata


def process_frame_placeholder(
    frame: np.ndarray,
    brightness_adjustment: float = 1.0,
) -> np.ndarray:
    """
    Placeholder processing: grayscale → 3-channel + brightness adjustment.
    Used when model weights are not available.

    Parameters
    ----------
    frame               : BGR numpy array (H, W, 3)
    brightness_adjustment : multiplicative factor applied to pixel values

    Returns
    -------
    Processed BGR frame (H, W, 3)
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_3ch = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    if brightness_adjustment != 1.0:
        gray_3ch = np.clip(
            gray_3ch.astype(np.float32) * brightness_adjustment, 0, 255
        ).astype(np.uint8)

    return gray_3ch


def assemble_video(
    frames: List[np.ndarray],
    fps: float,
    output_path: str | Path,
    output_format: str = "mp4",
) -> Path:
    """
    Reassemble processed frames into an output video.

    Parameters
    ----------
    frames      : list of BGR numpy arrays (all same shape)
    fps         : frames per second for output
    output_path : destination file path (extension overridden by output_format)
    output_format : 'mp4' or 'avi'

    Returns
    -------
    Path to written video file
    """
    if not frames:
        raise ValueError("frames list is empty — cannot assemble video.")

    output_path = Path(output_path)
    output_path = output_path.with_suffix(f".{output_format}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    h, w = frames[0].shape[:2]

    fourcc_map = {"mp4": cv2.VideoWriter_fourcc(*"mp4v"), "avi": cv2.VideoWriter_fourcc(*"XVID")}
    fourcc = fourcc_map.get(output_format, cv2.VideoWriter_fourcc(*"mp4v"))

    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"VideoWriter failed to open: {output_path}")

    for frame in frames:
        # Ensure consistent shape
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h))
        writer.write(frame)

    writer.release()
    logger.info("Video assembled | path=%s frames=%d fps=%.2f", output_path, len(frames), fps)
    return output_path
