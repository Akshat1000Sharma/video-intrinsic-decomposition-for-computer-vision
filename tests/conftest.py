from __future__ import annotations

import tempfile
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app


def make_synthetic_video_bytes(
    n_frames: int = 5,
    fps: float = 10.0,
    width: int = 256,
    height: int = 256,
) -> bytes:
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
    return [np.random.randint(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(n)]


@pytest.fixture(scope="session")
def real_decomposer():
    from models.intrinsic_decomposer import IntrinsicDecomposer
    decomposer = IntrinsicDecomposer(device="cpu", weights_path=None, model_version="v2")
    _ = decomposer.models
    return decomposer


@pytest.fixture(scope="session")
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture(scope="session")
def synthetic_video_bytes() -> bytes:
    return make_synthetic_video_bytes()


@pytest.fixture(scope="session")
def synthetic_frames() -> List[np.ndarray]:
    return make_frames(n=5)
