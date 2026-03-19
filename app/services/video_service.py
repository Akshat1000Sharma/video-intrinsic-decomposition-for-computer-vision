"""
Video service — high-level orchestrator for both pipeline endpoints.

upload_and_decompose  : basic endpoint (Week 2)
process_full_pipeline : full pipeline (Week 3+)
"""

from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path
from typing import Optional

from app.config import settings
from app.processing.video_utils import (
    assemble_video,
    extract_frames,
    process_frame_placeholder,
)
from app.services.filtering_service import apply_full_filter_pipeline
from app.services.inference_service import run_intrinsic_decomposition

logger = logging.getLogger(__name__)


def _save_upload(upload_bytes: bytes, original_filename: str) -> Path:
    """Persist raw upload bytes to the uploads temp directory."""
    suffix = Path(original_filename).suffix.lower() or ".mp4"
    dest = settings.uploads_dir / f"{uuid.uuid4().hex}{suffix}"
    dest.write_bytes(upload_bytes)
    logger.info("Saved upload | path=%s size_bytes=%d", dest, len(upload_bytes))
    return dest


def upload_and_decompose(
    upload_bytes: bytes,
    original_filename: str,
    brightness_adjustment: float = 1.0,
    output_format: str = "mp4",
) -> Path:
    """
    Week-2 endpoint: extract frames, run intrinsic decomposition, reassemble.

    Parameters
    ----------
    upload_bytes        : raw video bytes
    original_filename   : original file name (for extension)
    brightness_adjustment : placeholder brightness factor
    output_format       : 'mp4' or 'avi'

    Returns
    -------
    Path to assembled output video
    """
    job_id = uuid.uuid4().hex
    logger.info("upload_and_decompose | job_id=%s file=%s", job_id, original_filename)

    upload_path = _save_upload(upload_bytes, original_filename)
    try:
        frames, meta = extract_frames(upload_path, max_frames=settings.max_frames)
        processed = run_intrinsic_decomposition(frames)

        out_path = settings.outputs_dir / f"{job_id}_decomposed"
        result = assemble_video(processed, meta["fps"], out_path, output_format)
        logger.info("upload_and_decompose done | job_id=%s output=%s", job_id, result)
        return result
    finally:
        upload_path.unlink(missing_ok=True)


def process_full_pipeline(
    upload_bytes: bytes,
    original_filename: str,
    filter_strength: float = 0.5,
    brightness_adjustment: float = 1.0,
    smoothing_window: int = 5,
    output_format: str = "mp4",
) -> Path:
    """
    Week-3 endpoint: full pipeline including filtering and deflickering.

    Parameters
    ----------
    upload_bytes          : raw video bytes
    original_filename     : original file name (for extension)
    filter_strength       : EMA alpha for temporal consistency filter
    brightness_adjustment : brightness multiplier
    smoothing_window      : temporal window size
    output_format         : 'mp4' or 'avi'

    Returns
    -------
    Path to assembled output video
    """
    job_id = uuid.uuid4().hex
    logger.info("process_full_pipeline | job_id=%s file=%s", job_id, original_filename)

    upload_path = _save_upload(upload_bytes, original_filename)
    try:
        frames, meta = extract_frames(upload_path, max_frames=settings.max_frames)

        # Stage 1: Intrinsic decomposition
        frames = run_intrinsic_decomposition(frames)

        # Stage 2: Consistency filtering + deflickering
        frames = apply_full_filter_pipeline(
            frames,
            filter_strength=filter_strength,
            smoothing_window=smoothing_window,
            brightness_adjustment=brightness_adjustment,
        )

        out_path = settings.outputs_dir / f"{job_id}_processed"
        result = assemble_video(frames, meta["fps"], out_path, output_format)
        logger.info("process_full_pipeline done | job_id=%s output=%s", job_id, result)
        return result
    finally:
        upload_path.unlink(missing_ok=True)


def placeholder_pipeline(
    upload_bytes: bytes,
    original_filename: str,
    brightness_adjustment: float = 1.0,
    output_format: str = "mp4",
) -> Path:
    """
    Development-only: runs placeholder (grayscale) processing with no model.
    Useful for testing the pipeline without weights.
    """
    job_id = uuid.uuid4().hex
    logger.info("placeholder_pipeline | job_id=%s", job_id)

    upload_path = _save_upload(upload_bytes, original_filename)
    try:
        frames, meta = extract_frames(upload_path, max_frames=settings.max_frames)
        processed = [
            process_frame_placeholder(f, brightness_adjustment=brightness_adjustment)
            for f in frames
        ]
        out_path = settings.outputs_dir / f"{job_id}_placeholder"
        result = assemble_video(processed, meta["fps"], out_path, output_format)
        return result
    finally:
        upload_path.unlink(missing_ok=True)
