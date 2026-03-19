from __future__ import annotations

import cv2
import numpy as np
from typing import List

from models.intrinsic_decomposer import IntrinsicDecomposer

decomposer = IntrinsicDecomposer(device="cpu")

def decompose_single_frame(bgr_frame: np.ndarray):
    R, S = decomposer.decompose(bgr_frame)
    return R, S


from app.processing.consistency_filter import apply_consistency_filter
from app.processing.deflicker import deflicker


def full_pipeline_example(frames: List[np.ndarray]) -> List[np.ndarray]:
    processed: List[np.ndarray] = []
    for frame in frames:
        R, S = decomposer.decompose(frame)
        rec = IntrinsicDecomposer.reconstruct(R, S)
        processed.append(rec)

    processed = apply_consistency_filter(
        processed,
        filter_strength=0.5,
        smoothing_window=5,
    )

    processed = deflicker(processed, brightness_adjustment=1.0)

    return processed


from fastapi import APIRouter, UploadFile, File
from fastapi.responses import JSONResponse

router = APIRouter()

_decomposer: IntrinsicDecomposer | None = None


def _get_decomposer() -> IntrinsicDecomposer:
    global _decomposer
    if _decomposer is None:
        _decomposer = IntrinsicDecomposer(
            device="cpu",
            weights_path="models/weights/intrinsic_v2.pth",
        )
    return _decomposer


@router.post("/decompose-frame")
async def decompose_frame_endpoint(file: UploadFile = File(...)):
    data = await file.read()
    arr  = np.frombuffer(data, dtype=np.uint8)
    bgr  = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if bgr is None:
        return JSONResponse({"error": "Could not decode image"}, status_code=400)

    decomp = _get_decomposer()
    R, S = decomp.decompose(bgr)

    return JSONResponse({
        "input_shape":       list(bgr.shape),
        "reflectance_shape": list(R.shape),
        "shading_shape":     list(S.shape),
        "reflectance_mean":  float(R.mean()),
        "shading_mean":      float(S.mean()),
    })
