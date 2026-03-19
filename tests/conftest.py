"""
Pytest configuration and shared fixtures.

NO MOCKING — all tests run through the real compphoto/Intrinsic pipeline
using your locally cached pretrained weights (~/.cache/torch/hub).

Performance strategy
--------------------
- The IntrinsicDecomposer (and its underlying models) is loaded exactly
  ONCE per pytest session via the `real_decomposer` session-scoped fixture.
  Every test that needs a decomposer receives the same already-loaded
  instance — no repeated weight loading.
- Synthetic videos and frames are tiny (5 frames, 256×256 px) so real
  inference per test is fast (a few seconds total for the whole suite).
- The FastAPI TestClient is also session-scoped; the singleton
  IntrinsicModelManager inside inference_service is initialised on the
  first endpoint call and reused for all subsequent ones.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app


# ---------------------------------------------------------------------------
# Synthetic video / frame builders
# ---------------------------------------------------------------------------

def make_synthetic_video_bytes(
    n_frames: int = 5,
    fps: float = 10.0,
    width: int = 256,
    height: int = 256,
) -> bytes:
    """
    Create a minimal in-memory MP4 and return its raw bytes.
    Default dimensions (256×256, 5 frames) keep real-model inference fast.
    """
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        path = Path(f.name)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    for i in range(n_frames):
        t = i / max(n_frames - 1, 1)
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, 0] = int(255 * t)
        frame[:, :, 1] = int(255 * (1 - t))
        frame[:, :, 2] = 128
        writer.write(frame)
    writer.release()

    data = path.read_bytes()
    path.unlink(missing_ok=True)
    return data


def make_frames(n: int = 5, h: int = 256, w: int = 256) -> List[np.ndarray]:
    """Return a list of random BGR uint8 frames."""
    return [np.random.randint(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(n)]


# ---------------------------------------------------------------------------
# Real model — loaded once for the entire session
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def real_decomposer():
    """
    Load IntrinsicDecomposer with real pretrained weights exactly once.
    All tests that inject this fixture share the same loaded instance,
    so weights are fetched from torch cache only on the very first call.
    """
    from models.intrinsic_decomposer import IntrinsicDecomposer
    decomposer = IntrinsicDecomposer(device="cpu", weights_path=None, model_version="v2")
    # Eagerly trigger model loading now (before any test timer starts)
    _ = decomposer.models
    return decomposer


# ---------------------------------------------------------------------------
# HTTP client — session-scoped, open (no auth)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def client() -> TestClient:
    """
    Single TestClient reused across all tests.
    The internal IntrinsicModelManager singleton is initialised on the first
    endpoint call and reused for every subsequent request in the session.
    """
    return TestClient(app)


# ---------------------------------------------------------------------------
# Convenience fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def synthetic_video_bytes() -> bytes:
    return make_synthetic_video_bytes()


@pytest.fixture(scope="session")
def synthetic_frames() -> List[np.ndarray]:
    return make_frames(n=5)
