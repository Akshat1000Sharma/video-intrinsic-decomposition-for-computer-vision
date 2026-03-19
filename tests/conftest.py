"""
Pytest configuration and shared fixtures.
"""

import io
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.config import settings


# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def client() -> TestClient:
    """TestClient with a valid API key injected into every request."""
    valid_key = settings.valid_api_keys[0]
    return TestClient(app, headers={"X-API-Key": valid_key})


@pytest.fixture(scope="session")
def unauthed_client() -> TestClient:
    """TestClient without API key (for auth rejection tests)."""
    return TestClient(app)


# ---------------------------------------------------------------------------
# Synthetic video helpers
# ---------------------------------------------------------------------------

def make_synthetic_video_bytes(
    n_frames: int = 15,
    fps: float = 10.0,
    width: int = 64,
    height: int = 64,
) -> bytes:
    """Create a minimal in-memory MP4 video and return raw bytes."""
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


@pytest.fixture(scope="session")
def synthetic_video_bytes() -> bytes:
    return make_synthetic_video_bytes()


@pytest.fixture(scope="session")
def synthetic_frames():
    """Return a list of small BGR numpy frames."""
    return [
        np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        for _ in range(10)
    ]
