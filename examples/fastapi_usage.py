"""
FastAPI endpoint usage example
===============================
Demonstrates how IntrinsicDecomposer integrates into the FastAPI application.

This file is DOCUMENTATION / EXAMPLE ONLY.
It is not imported by the running application.

Three usage patterns are shown:

  1. Minimal         – decompose a single frame, return both layers.
  2. Full pipeline   – frame → R,S → EMA → deflicker → video.
  3. Singleton route – sharing one decomposer across all requests (recommended).
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import List

# ---------------------------------------------------------------------------
# Pattern 1 — Minimal single-frame decomposition
# ---------------------------------------------------------------------------
# Typical call site in any service or script:

from models.intrinsic_decomposer import IntrinsicDecomposer

# Instantiate once. Weights are lazy-loaded on the first .decompose() call.
decomposer = IntrinsicDecomposer(device="cpu")

def decompose_single_frame(bgr_frame: np.ndarray):
    """
    Decompose one OpenCV BGR frame into reflectance and shading.

    bgr_frame : (H, W, 3) uint8 BGR  — direct from cv2.VideoCapture.read()
    returns   : R (H,W,3 uint8 BGR), S (H,W,3 uint8 BGR)
    """
    R, S = decomposer.decompose(bgr_frame)
    return R, S


# ---------------------------------------------------------------------------
# Pattern 2 — Full pipeline (mirrors video_service.process_full_pipeline)
# ---------------------------------------------------------------------------

from app.processing.consistency_filter import apply_consistency_filter
from app.processing.deflicker import deflicker


def full_pipeline_example(frames: List[np.ndarray]) -> List[np.ndarray]:
    """
    frame list → decomposition → reconstruct → EMA filter → deflicker
    """
    # Stage 1: intrinsic decomposition + reconstruction
    processed: List[np.ndarray] = []
    for frame in frames:
        R, S = decomposer.decompose(frame)
        rec = IntrinsicDecomposer.reconstruct(R, S)   # R ⊗ S → uint8 BGR
        processed.append(rec)

    # Stage 2: EMA temporal consistency filter
    processed = apply_consistency_filter(
        processed,
        filter_strength=0.5,
        smoothing_window=5,
    )

    # Stage 3: deflicker
    processed = deflicker(processed, brightness_adjustment=1.0)

    return processed


# ---------------------------------------------------------------------------
# Pattern 3 — FastAPI endpoint with module-level singleton (recommended)
# ---------------------------------------------------------------------------

from fastapi import APIRouter, UploadFile, File
from fastapi.responses import JSONResponse

router = APIRouter()

# One shared decomposer per worker process.  Lazy-loaded on first request.
_decomposer: IntrinsicDecomposer | None = None


def _get_decomposer() -> IntrinsicDecomposer:
    global _decomposer
    if _decomposer is None:
        _decomposer = IntrinsicDecomposer(
            device="cpu",
            # Point at the locally bundled checkpoint when it exists;
            # omit or set to None to auto-download from GitHub releases.
            weights_path="models/weights/intrinsic_v2.pth",
        )
    return _decomposer


@router.post("/decompose-frame")
async def decompose_frame_endpoint(file: UploadFile = File(...)):
    """
    Accept a JPEG/PNG image upload and return decomposition layer statistics.

    In production you would encode R and S as image bytes and stream them
    back; this example returns shape/mean metadata to keep the snippet short.
    """
    data = await file.read()
    arr  = np.frombuffer(data, dtype=np.uint8)
    bgr  = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if bgr is None:
        return JSONResponse({"error": "Could not decode image"}, status_code=400)

    decomp = _get_decomposer()
    R, S = decomp.decompose(bgr)          # both are BGR uint8, same size as input

    return JSONResponse({
        "input_shape":       list(bgr.shape),
        "reflectance_shape": list(R.shape),
        "shading_shape":     list(S.shape),
        "reflectance_mean":  float(R.mean()),
        "shading_mean":      float(S.mean()),
    })
