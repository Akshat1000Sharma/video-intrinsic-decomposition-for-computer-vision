"""
FastAPI route definitions — inference-only, no authentication required.

Endpoints
---------
GET  /health            — liveness probe
GET  /info              — API info
POST /upload_video      — decompose frames and reassemble video
POST /process_video     — full pipeline: decompose → EMA → deflicker
POST /placeholder_video — dev: fast placeholder processing (no model needed)
"""

from __future__ import annotations

import logging
from typing import Literal

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.config import settings
from app.services.video_service import (
    placeholder_pipeline,
    process_full_pipeline,
    upload_and_decompose,
)

logger = logging.getLogger(__name__)
router = APIRouter()
limiter = Limiter(key_func=get_remote_address)

MAX_BYTES = settings.max_upload_size_mb * 1024 * 1024
SUPPORTED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _read_upload(file: UploadFile) -> bytes:
    """Read upload bytes with size enforcement."""
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Upload exceeds {settings.max_upload_size_mb} MB limit.",
        )
    if len(data) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    return data


def _check_extension(filename: str) -> None:
    import pathlib
    ext = pathlib.Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
        )


# ---------------------------------------------------------------------------
# Meta routes
# ---------------------------------------------------------------------------

@router.get("/health", tags=["Meta"])
async def health():
    """Liveness probe — returns 200 if the server is running."""
    return {"status": "ok"}


@router.get("/info", tags=["Meta"])
async def info():
    """Return API name and version."""
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
    }


# ---------------------------------------------------------------------------
# Processing routes
# ---------------------------------------------------------------------------

@router.post(
    "/upload_video",
    tags=["Processing"],
    summary="Upload video and run intrinsic decomposition",
    response_description="Processed video file (mp4/avi)",
)
@limiter.limit(settings.rate_limit)
async def upload_video(
    request: Request,
    file: UploadFile = File(..., description="Video file to process"),
    brightness_adjustment: float = Form(
        default=1.0, ge=0.1, le=5.0, description="Brightness multiplier"
    ),
    output_format: Literal["mp4", "avi"] = Form(
        default="mp4", description="Output container format"
    ),
):
    """
    **Upload a video** and run intrinsic decomposition
    (reflectance × shading reconstruction) using the compphoto/Intrinsic
    pretrained pipeline.

    - Extracts frames from the uploaded video
    - Runs the ordinal-shading decomposition pipeline per-frame (CPU)
    - Reassembles and returns the processed video
    """
    _check_extension(file.filename or "video.mp4")
    logger.info("POST /upload_video | file=%s format=%s", file.filename, output_format)

    data = await _read_upload(file)

    try:
        out_path = upload_and_decompose(
            upload_bytes=data,
            original_filename=file.filename or "upload.mp4",
            brightness_adjustment=brightness_adjustment,
            output_format=output_format,
        )
    except ValueError as exc:
        logger.error("upload_video error: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        logger.exception("Unexpected error in upload_video")
        raise HTTPException(status_code=500, detail="Internal processing error.")

    return FileResponse(
        path=str(out_path),
        media_type="video/mp4" if output_format == "mp4" else "video/x-msvideo",
        filename=out_path.name,
    )


@router.post(
    "/process_video",
    tags=["Processing"],
    summary="Full intrinsic decomposition + filtering pipeline",
    response_description="Fully processed and filtered video file",
)
@limiter.limit(settings.rate_limit)
async def process_video(
    request: Request,
    file: UploadFile = File(..., description="Video file to process"),
    filter_strength: float = Form(
        default=0.5, ge=0.0, le=1.0,
        description="Temporal consistency filter strength (EMA alpha)",
    ),
    brightness_adjustment: float = Form(
        default=1.0, ge=0.1, le=5.0, description="Brightness multiplier"
    ),
    smoothing_window: int = Form(
        default=5, ge=1, le=31,
        description="Temporal averaging window size (odd number)",
    ),
    output_format: Literal["mp4", "avi"] = Form(
        default="mp4", description="Output container format"
    ),
):
    """
    **Full pipeline**: intrinsic decomposition → temporal consistency
    filtering → deflickering.

    - **filter_strength**: EMA alpha [0 = no smoothing, 1 = max smoothing]
    - **brightness_adjustment**: multiplier applied to output brightness
    - **smoothing_window**: number of frames in temporal averaging window
    - **output_format**: mp4 or avi
    """
    _check_extension(file.filename or "video.mp4")
    logger.info(
        "POST /process_video | file=%s filter=%.2f brightness=%.2f window=%d format=%s",
        file.filename, filter_strength, brightness_adjustment, smoothing_window, output_format,
    )

    data = await _read_upload(file)

    try:
        out_path = process_full_pipeline(
            upload_bytes=data,
            original_filename=file.filename or "upload.mp4",
            filter_strength=filter_strength,
            brightness_adjustment=brightness_adjustment,
            smoothing_window=smoothing_window,
            output_format=output_format,
        )
    except ValueError as exc:
        logger.error("process_video error: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        logger.exception("Unexpected error in process_video")
        raise HTTPException(status_code=500, detail="Internal processing error.")

    return FileResponse(
        path=str(out_path),
        media_type="video/mp4" if output_format == "mp4" else "video/x-msvideo",
        filename=out_path.name,
    )


@router.post(
    "/placeholder_video",
    tags=["Development"],
    summary="Placeholder pipeline (no model weights required)",
)
@limiter.limit(settings.rate_limit)
async def placeholder_video(
    request: Request,
    file: UploadFile = File(...),
    brightness_adjustment: float = Form(default=1.0, ge=0.1, le=5.0),
    output_format: Literal["mp4", "avi"] = Form(default="mp4"),
):
    """
    **Development endpoint**: grayscale + brightness adjustment only.
    Does not require model weights — useful for testing the full HTTP stack
    without waiting for real inference.
    """
    _check_extension(file.filename or "video.mp4")
    data = await _read_upload(file)

    try:
        out_path = placeholder_pipeline(
            upload_bytes=data,
            original_filename=file.filename or "upload.mp4",
            brightness_adjustment=brightness_adjustment,
            output_format=output_format,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception:
        logger.exception("Unexpected error in placeholder_video")
        raise HTTPException(status_code=500, detail="Internal processing error.")

    return FileResponse(
        path=str(out_path),
        media_type="video/mp4",
        filename=out_path.name,
    )
