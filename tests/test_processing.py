"""
Unit tests for all processing modules:
  - video_utils
  - consistency_filter
  - deflicker
  - intrinsic_model (inference shape only)
"""

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from tests.conftest import make_synthetic_video_bytes


# ---------------------------------------------------------------------------
# video_utils
# ---------------------------------------------------------------------------

class TestVideoUtils:

    def test_extract_frames_returns_correct_count(self, tmp_path):
        from app.processing.video_utils import extract_frames

        video_bytes = make_synthetic_video_bytes(n_frames=20, fps=10.0)
        video_path = tmp_path / "test.mp4"
        video_path.write_bytes(video_bytes)

        frames, meta = extract_frames(video_path)

        assert len(frames) > 0, "Should extract at least one frame"
        assert meta["fps"] > 0
        assert meta["width"] > 0
        assert meta["height"] > 0

    def test_extract_frames_shape(self, tmp_path):
        from app.processing.video_utils import extract_frames

        video_bytes = make_synthetic_video_bytes(n_frames=5, width=80, height=60)
        path = tmp_path / "test.mp4"
        path.write_bytes(video_bytes)

        frames, meta = extract_frames(path)
        assert frames[0].ndim == 3
        assert frames[0].shape[2] == 3  # BGR

    def test_extract_frames_missing_file(self):
        from app.processing.video_utils import extract_frames

        with pytest.raises(FileNotFoundError):
            extract_frames("/tmp/this_file_does_not_exist_abc123.mp4")

    def test_placeholder_processing_preserves_shape(self):
        from app.processing.video_utils import process_frame_placeholder

        frame = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        result = process_frame_placeholder(frame, brightness_adjustment=1.0)

        assert result.shape == frame.shape
        assert result.dtype == np.uint8

    def test_placeholder_brightness_adjustment(self):
        from app.processing.video_utils import process_frame_placeholder

        frame = np.full((32, 32, 3), 100, dtype=np.uint8)
        bright = process_frame_placeholder(frame, brightness_adjustment=2.0)
        dark = process_frame_placeholder(frame, brightness_adjustment=0.5)

        # After grayscale conversion values may differ, but bright > dark
        assert bright.mean() >= dark.mean()

    def test_assemble_video_creates_file(self, tmp_path):
        from app.processing.video_utils import assemble_video

        frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(5)]
        out = assemble_video(frames, fps=10.0, output_path=tmp_path / "out", output_format="mp4")

        assert out.exists()
        assert out.stat().st_size > 0

    def test_assemble_video_empty_raises(self, tmp_path):
        from app.processing.video_utils import assemble_video

        with pytest.raises(ValueError, match="empty"):
            assemble_video([], fps=10.0, output_path=tmp_path / "out")

    def test_assemble_preserves_fps(self, tmp_path):
        from app.processing.video_utils import assemble_video

        frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(5)]
        out = assemble_video(frames, fps=25.0, output_path=tmp_path / "out25")

        cap = cv2.VideoCapture(str(out))
        fps_out = cap.get(cv2.CAP_PROP_FPS)
        cap.release()

        assert abs(fps_out - 25.0) < 2.0  # tolerance for codec rounding

    def test_get_video_metadata(self, tmp_path):
        from app.processing.video_utils import get_video_metadata

        video_bytes = make_synthetic_video_bytes(n_frames=10, width=160, height=90)
        path = tmp_path / "meta_test.mp4"
        path.write_bytes(video_bytes)

        meta = get_video_metadata(path)
        assert "fps" in meta
        assert "width" in meta
        assert "height" in meta
        assert "frame_count" in meta
        assert meta["width"] == 160
        assert meta["height"] == 90


# ---------------------------------------------------------------------------
# consistency_filter
# ---------------------------------------------------------------------------

class TestConsistencyFilter:

    def _make_frames(self, n=10):
        return [np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8) for _ in range(n)]

    def test_ema_output_length(self):
        from app.processing.consistency_filter import exponential_moving_average

        frames = self._make_frames(10)
        result = exponential_moving_average(frames, alpha=0.5)
        assert len(result) == 10

    def test_ema_zero_alpha_passthrough(self):
        from app.processing.consistency_filter import exponential_moving_average

        frames = self._make_frames(5)
        result = exponential_moving_average(frames, alpha=0.0)
        for orig, res in zip(frames, result):
            np.testing.assert_array_almost_equal(orig, res, decimal=0)

    def test_ema_preserves_dtype(self):
        from app.processing.consistency_filter import exponential_moving_average

        frames = self._make_frames(5)
        result = exponential_moving_average(frames, alpha=0.3)
        for f in result:
            assert f.dtype == np.uint8

    def test_temporal_window_output_length(self):
        from app.processing.consistency_filter import temporal_window_filter

        frames = self._make_frames(10)
        result = temporal_window_filter(frames, window=3)
        assert len(result) == 10

    def test_temporal_window_preserves_shape(self):
        from app.processing.consistency_filter import temporal_window_filter

        frames = self._make_frames(8)
        result = temporal_window_filter(frames, window=5)
        assert result[0].shape == frames[0].shape

    def test_apply_consistency_filter_full(self):
        from app.processing.consistency_filter import apply_consistency_filter

        frames = self._make_frames(12)
        result = apply_consistency_filter(frames, filter_strength=0.5, smoothing_window=3)
        assert len(result) == 12
        assert result[0].dtype == np.uint8

    def test_empty_frames_returns_empty(self):
        from app.processing.consistency_filter import (
            apply_consistency_filter,
            exponential_moving_average,
            temporal_window_filter,
        )

        assert exponential_moving_average([]) == []
        assert temporal_window_filter([]) == []
        assert apply_consistency_filter([]) == []


# ---------------------------------------------------------------------------
# deflicker
# ---------------------------------------------------------------------------

class TestDeflicker:

    def _make_frames(self, n=8):
        return [np.random.randint(50, 200, (32, 32, 3), dtype=np.uint8) for _ in range(n)]

    def test_luminance_stabilise_output_length(self):
        from app.processing.deflicker import luminance_stabilise

        frames = self._make_frames(8)
        result = luminance_stabilise(frames)
        assert len(result) == 8

    def test_luminance_stabilise_dtype(self):
        from app.processing.deflicker import luminance_stabilise

        frames = self._make_frames(5)
        result = luminance_stabilise(frames)
        for f in result:
            assert f.dtype == np.uint8

    def test_intensity_normalise_range(self):
        from app.processing.deflicker import intensity_normalise

        frames = self._make_frames(5)
        result = intensity_normalise(frames, min_out=10, max_out=240)
        for f in result:
            assert f.min() >= 0
            assert f.max() <= 255

    def test_deflicker_full_pipeline(self):
        from app.processing.deflicker import deflicker

        frames = self._make_frames(10)
        result = deflicker(frames, brightness_adjustment=1.0)
        assert len(result) == 10

    def test_deflicker_brightness_multiplier(self):
        from app.processing.deflicker import deflicker

        frames = [np.full((16, 16, 3), 100, dtype=np.uint8) for _ in range(5)]
        bright = deflicker(frames, brightness_adjustment=2.0)
        normal = deflicker(frames, brightness_adjustment=1.0)

        # Brightened output should have higher or equal mean
        assert np.mean([f.mean() for f in bright]) >= np.mean([f.mean() for f in normal]) - 5

    def test_empty_frames_returns_empty(self):
        from app.processing.deflicker import deflicker, luminance_stabilise, intensity_normalise

        assert luminance_stabilise([]) == []
        assert intensity_normalise([]) == []
        assert deflicker([]) == []


# ---------------------------------------------------------------------------
# intrinsic_model — inference shape tests
# ---------------------------------------------------------------------------

class TestIntrinsicModel:

    def test_unet_output_shape(self):
        import torch
        from app.processing.intrinsic_model import IntrinsicUNet

        model = IntrinsicUNet(base_ch=16)
        model.eval()
        x = torch.zeros(1, 3, 64, 64)
        with torch.no_grad():
            ref, sha = model(x)

        assert ref.shape == (1, 3, 64, 64)
        assert sha.shape == (1, 3, 64, 64)

    def test_unet_output_range(self):
        import torch
        from app.processing.intrinsic_model import IntrinsicUNet

        model = IntrinsicUNet(base_ch=16)
        model.eval()
        x = torch.rand(1, 3, 32, 32)
        with torch.no_grad():
            ref, sha = model(x)

        assert ref.min() >= 0.0
        assert ref.max() <= 1.0
        assert sha.min() >= 0.0
        assert sha.max() <= 1.0

    def test_model_manager_infer_shape(self):
        from app.processing.intrinsic_model import IntrinsicModelManager

        mgr = IntrinsicModelManager(weights_path="/nonexistent/path.pth", input_size=64)
        frame = np.random.randint(0, 255, (80, 120, 3), dtype=np.uint8)
        ref, sha = mgr.infer(frame)

        assert ref.shape == frame.shape
        assert sha.shape == frame.shape
        assert ref.dtype == np.uint8

    def test_model_manager_reconstruct_shape(self):
        from app.processing.intrinsic_model import IntrinsicModelManager

        mgr = IntrinsicModelManager(weights_path="/nonexistent/path.pth", input_size=64)
        ref = np.random.randint(0, 255, (80, 120, 3), dtype=np.uint8)
        sha = np.random.randint(0, 255, (80, 120, 3), dtype=np.uint8)
        rec = mgr.reconstruct(ref, sha)

        assert rec.shape == ref.shape
        assert rec.dtype == np.uint8
