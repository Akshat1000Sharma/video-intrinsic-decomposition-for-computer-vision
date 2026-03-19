"""
Video service — high-level orchestrator with stage-wise progress logging.

upload_and_decompose  : decompose frames and reassemble
process_full_pipeline : decompose → EMA filter → deflicker
placeholder_pipeline  : dev only — grayscale, no model
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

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
    logger.info("Saved upload | path=%s  size=%.1f KB", dest, len(upload_bytes) / 1024)
    return dest


def _log_stage(stage: str, job_id: str) -> float:
    """Log a stage boundary and return the current monotonic time."""
    logger.info("── [%s] %s ──", job_id[:8], stage)
    return time.perf_counter()


def upload_and_decompose(
    upload_bytes: bytes,
    original_filename: str,
    brightness_adjustment: float = 1.0,
    output_format: str = "mp4",
) -> Path:
    """
    Extract frames → intrinsic decomposition → reassemble video.
    """
    job_id = uuid.uuid4().hex
    t0 = time.perf_counter()
    logger.info(
        "▶ upload_and_decompose | job=%s  file=%s  brightness=%.2f  fmt=%s",
        job_id, original_filename, brightness_adjustment, output_format,
    )

    upload_path = _save_upload(upload_bytes, original_filename)
    try:
        _log_stage("Frame extraction started", job_id)
        frames, meta = extract_frames(upload_path, max_frames=settings.max_frames)
        logger.info(
            "  Frame extraction complete | frames=%d  fps=%.2f  size=%dx%d",
            len(frames), meta["fps"], meta["width"], meta["height"],
        )

        _log_stage("Decomposition started", job_id)
        processed = run_intrinsic_decomposition(frames)

        _log_stage("Video assembly started", job_id)
        out_path = settings.outputs_dir / f"{job_id}_decomposed"
        result = assemble_video(processed, meta["fps"], out_path, output_format)

        logger.info(
            "✔ upload_and_decompose done | job=%s  output=%s  total=%.1fs",
            job_id, result.name, time.perf_counter() - t0,
        )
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
    Extract frames → intrinsic decomposition → EMA filter → deflicker → reassemble.
    """
    job_id = uuid.uuid4().hex
    t0 = time.perf_counter()
    logger.info(
        "▶ process_full_pipeline | job=%s  file=%s  filter=%.2f  "
        "brightness=%.2f  window=%d  fmt=%s",
        job_id, original_filename, filter_strength,
        brightness_adjustment, smoothing_window, output_format,
    )

    upload_path = _save_upload(upload_bytes, original_filename)
    try:
        _log_stage("Frame extraction started", job_id)
        frames, meta = extract_frames(upload_path, max_frames=settings.max_frames)
        logger.info(
            "  Frame extraction complete | frames=%d  fps=%.2f  size=%dx%d",
            len(frames), meta["fps"], meta["width"], meta["height"],
        )

        _log_stage("Decomposition started", job_id)
        frames = run_intrinsic_decomposition(frames)

        _log_stage("EMA filtering started", job_id)
        _log_stage("Deflickering started", job_id)
        frames = apply_full_filter_pipeline(
            frames,
            filter_strength=filter_strength,
            smoothing_window=smoothing_window,
            brightness_adjustment=brightness_adjustment,
        )

        _log_stage("Video assembly started", job_id)
        out_path = settings.outputs_dir / f"{job_id}_processed"
        result = assemble_video(frames, meta["fps"], out_path, output_format)

        logger.info(
            "✔ process_full_pipeline done | job=%s  output=%s  total=%.1fs",
            job_id, result.name, time.perf_counter() - t0,
        )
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
    Development-only: grayscale + brightness — no model weights required.
    """
    job_id = uuid.uuid4().hex
    t0 = time.perf_counter()
    logger.info("▶ placeholder_pipeline | job=%s", job_id)

    upload_path = _save_upload(upload_bytes, original_filename)
    try:
        frames, meta = extract_frames(upload_path, max_frames=settings.max_frames)
        processed = [
            process_frame_placeholder(f, brightness_adjustment=brightness_adjustment)
            for f in frames
        ]
        out_path = settings.outputs_dir / f"{job_id}_placeholder"
        result = assemble_video(processed, meta["fps"], out_path, output_format)
        logger.info(
            "✔ placeholder_pipeline done | job=%s  total=%.2fs",
            job_id, time.perf_counter() - t0,
        )
        return result
    finally:
        upload_path.unlink(missing_ok=True)
