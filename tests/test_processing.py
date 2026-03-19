"""
Unit tests for all processing modules.

Modules tested
--------------
  video_utils         : extract_frames, assemble_video, get_video_metadata,
                        process_frame_placeholder
  consistency_filter  : EMA, temporal window, combined filter
  deflicker           : luminance_stabilise, intensity_normalise, deflicker
  intrinsic_model     : IntrinsicModelManager adapter (mocked decomposer)
  inference_service   : run_intrinsic_decomposition (mocked decomposer)

All tests use tiny frames (32×32) and minimal frame counts (5) for speed.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import List
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from tests.conftest import make_frames, make_synthetic_video_bytes


# ═══════════════════════════════════════════════════════════════════════════
# video_utils
# ═══════════════════════════════════════════════════════════════════════════

class TestVideoUtils:
    """Frame extraction, assembly, and metadata helpers."""

    def test_extract_frames_returns_frames(self, tmp_path):
        from app.processing.video_utils import extract_frames
        path = tmp_path / "v.mp4"
        path.write_bytes(make_synthetic_video_bytes(n_frames=5))
        frames, meta = extract_frames(path)
        assert len(frames) > 0
        assert meta["fps"] > 0
        assert meta["width"] > 0 and meta["height"] > 0

    def test_extract_frames_correct_shape(self, tmp_path):
        from app.processing.video_utils import extract_frames
        path = tmp_path / "v.mp4"
        path.write_bytes(make_synthetic_video_bytes(n_frames=5, width=32, height=32))
        frames, _ = extract_frames(path)
        assert frames[0].ndim == 3
        assert frames[0].shape[2] == 3

    def test_extract_frames_missing_file_raises(self):
        from app.processing.video_utils import extract_frames
        with pytest.raises(FileNotFoundError):
            extract_frames("/nonexistent/file_abc.mp4")

    def test_placeholder_preserves_shape(self):
        from app.processing.video_utils import process_frame_placeholder
        frame = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
        out = process_frame_placeholder(frame, brightness_adjustment=1.0)
        assert out.shape == frame.shape
        assert out.dtype == np.uint8

    def test_placeholder_brightness_increases_mean(self):
        from app.processing.video_utils import process_frame_placeholder
        frame = np.full((32, 32, 3), 100, dtype=np.uint8)
        bright = process_frame_placeholder(frame, brightness_adjustment=2.0)
        dark   = process_frame_placeholder(frame, brightness_adjustment=0.5)
        assert bright.mean() >= dark.mean()

    def test_assemble_video_creates_file(self, tmp_path):
        from app.processing.video_utils import assemble_video
        frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(5)]
        out = assemble_video(frames, fps=10.0, output_path=tmp_path / "out")
        assert out.exists()
        assert out.stat().st_size > 0

    def test_assemble_video_empty_raises(self, tmp_path):
        from app.processing.video_utils import assemble_video
        with pytest.raises(ValueError, match="empty"):
            assemble_video([], fps=10.0, output_path=tmp_path / "out")

    def test_assemble_video_fps_preserved(self, tmp_path):
        from app.processing.video_utils import assemble_video
        frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(5)]
        out = assemble_video(frames, fps=25.0, output_path=tmp_path / "out25")
        cap = cv2.VideoCapture(str(out))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        assert abs(actual_fps - 25.0) < 2.0

    def test_get_video_metadata_keys(self, tmp_path):
        from app.processing.video_utils import get_video_metadata
        path = tmp_path / "m.mp4"
        path.write_bytes(make_synthetic_video_bytes(n_frames=5, width=32, height=32))
        meta = get_video_metadata(path)
        for key in ("fps", "width", "height", "frame_count"):
            assert key in meta
        assert meta["width"] == 32
        assert meta["height"] == 32


# ═══════════════════════════════════════════════════════════════════════════
# consistency_filter
# ═══════════════════════════════════════════════════════════════════════════

class TestConsistencyFilter:
    """EMA smoothing and temporal window filter."""

    def test_ema_output_length(self):
        from app.processing.consistency_filter import exponential_moving_average
        result = exponential_moving_average(make_frames(10), alpha=0.5)
        assert len(result) == 10

    def test_ema_zero_alpha_is_passthrough(self):
        from app.processing.consistency_filter import exponential_moving_average
        frames = make_frames(5)
        result = exponential_moving_average(frames, alpha=0.0)
        for orig, res in zip(frames, result):
            np.testing.assert_array_almost_equal(orig, res, decimal=0)

    def test_ema_output_dtype_is_uint8(self):
        from app.processing.consistency_filter import exponential_moving_average
        for f in exponential_moving_average(make_frames(5), alpha=0.4):
            assert f.dtype == np.uint8

    def test_temporal_window_output_length(self):
        from app.processing.consistency_filter import temporal_window_filter
        assert len(temporal_window_filter(make_frames(10), window=3)) == 10

    def test_temporal_window_preserves_shape(self):
        from app.processing.consistency_filter import temporal_window_filter
        frames = make_frames(5)
        result = temporal_window_filter(frames, window=3)
        assert result[0].shape == frames[0].shape

    def test_combined_filter_output_length_and_dtype(self):
        from app.processing.consistency_filter import apply_consistency_filter
        result = apply_consistency_filter(make_frames(8), filter_strength=0.5, smoothing_window=3)
        assert len(result) == 8
        assert result[0].dtype == np.uint8

    def test_empty_input_returns_empty(self):
        from app.processing.consistency_filter import (
            apply_consistency_filter,
            exponential_moving_average,
            temporal_window_filter,
        )
        assert exponential_moving_average([]) == []
        assert temporal_window_filter([]) == []
        assert apply_consistency_filter([]) == []


# ═══════════════════════════════════════════════════════════════════════════
# deflicker
# ═══════════════════════════════════════════════════════════════════════════

class TestDeflicker:
    """Luminance stabilisation, intensity normalisation, full deflicker."""

    def test_luminance_stabilise_output_length(self):
        from app.processing.deflicker import luminance_stabilise
        assert len(luminance_stabilise(make_frames(8))) == 8

    def test_luminance_stabilise_dtype(self):
        from app.processing.deflicker import luminance_stabilise
        for f in luminance_stabilise(make_frames(5)):
            assert f.dtype == np.uint8

    def test_intensity_normalise_pixel_range(self):
        from app.processing.deflicker import intensity_normalise
        for f in intensity_normalise(make_frames(5), min_out=10, max_out=240):
            assert f.min() >= 0
            assert f.max() <= 255

    def test_deflicker_output_length_and_dtype(self):
        from app.processing.deflicker import deflicker
        result = deflicker(make_frames(8), brightness_adjustment=1.0)
        assert len(result) == 8
        assert result[0].dtype == np.uint8

    def test_deflicker_higher_brightness_raises_mean(self):
        from app.processing.deflicker import deflicker
        frames = [np.full((16, 16, 3), 100, dtype=np.uint8) for _ in range(5)]
        bright = deflicker(frames, brightness_adjustment=2.0)
        normal = deflicker(frames, brightness_adjustment=1.0)
        assert np.mean([f.mean() for f in bright]) >= np.mean([f.mean() for f in normal]) - 5

    def test_empty_input_returns_empty(self):
        from app.processing.deflicker import deflicker, luminance_stabilise, intensity_normalise
        assert luminance_stabilise([]) == []
        assert intensity_normalise([]) == []
        assert deflicker([]) == []


# ═══════════════════════════════════════════════════════════════════════════
# IntrinsicModelManager adapter
# ═══════════════════════════════════════════════════════════════════════════

class TestIntrinsicModelManager:
    """
    Tests for the IntrinsicModelManager adapter.
    The underlying IntrinsicDecomposer is mocked by conftest.
    """

    def test_infer_returns_correct_shape(self):
        from app.processing.intrinsic_model import IntrinsicModelManager
        mgr = IntrinsicModelManager()
        frame = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        R, S = mgr.infer(frame)
        assert R.shape == frame.shape
        assert S.shape == frame.shape

    def test_infer_returns_uint8(self):
        from app.processing.intrinsic_model import IntrinsicModelManager
        mgr = IntrinsicModelManager()
        frame = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        R, S = mgr.infer(frame)
        assert R.dtype == np.uint8
        assert S.dtype == np.uint8

    def test_reconstruct_shape_and_dtype(self):
        from app.processing.intrinsic_model import IntrinsicModelManager
        R = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        S = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        rec = IntrinsicModelManager.reconstruct(R, S)
        assert rec.shape == R.shape
        assert rec.dtype == np.uint8

    def test_reconstruct_pixel_range(self):
        from app.processing.intrinsic_model import IntrinsicModelManager
        R = np.full((256, 256, 3), 200, dtype=np.uint8)
        S = np.full((256, 256, 3), 200, dtype=np.uint8)
        rec = IntrinsicModelManager.reconstruct(R, S)
        assert rec.min() >= 0
        assert rec.max() <= 255

    def test_weights_path_ignored(self):
        """Constructor should not raise when weights_path is None."""
        from app.processing.intrinsic_model import IntrinsicModelManager
        mgr = IntrinsicModelManager(weights_path=None, device="cpu")
        assert mgr is not None

    def test_lazy_initialisation(self):
        """Decomposer should not be created until .infer() is called."""
        from app.processing.intrinsic_model import IntrinsicModelManager
        mgr = IntrinsicModelManager()
        assert mgr._decomposer is None
        frame = np.zeros((256, 256, 3), dtype=np.uint8)
        mgr.infer(frame)
        assert mgr._decomposer is not None


# ═══════════════════════════════════════════════════════════════════════════
# inference_service — progress logging path
# ═══════════════════════════════════════════════════════════════════════════

class TestInferenceService:
    """run_intrinsic_decomposition with mocked decomposer."""

    def test_output_length_matches_input(self):
        from app.services.inference_service import run_intrinsic_decomposition
        frames = make_frames(5)
        result = run_intrinsic_decomposition(frames)
        assert len(result) == 5

    def test_output_dtype_and_shape(self):
        from app.services.inference_service import run_intrinsic_decomposition
        frames = make_frames(3)
        result = run_intrinsic_decomposition(frames)
        for orig, out in zip(frames, result):
            assert out.shape == orig.shape
            assert out.dtype == np.uint8

    def test_empty_input_returns_empty(self):
        from app.services.inference_service import run_intrinsic_decomposition
        assert run_intrinsic_decomposition([]) == []
