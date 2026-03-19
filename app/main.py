"""
FastAPI application factory — inference-only, no authentication.

Run with:
    uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
or:
    python scripts/run_server.py
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.api.routes import router
from app.config import settings
from app.logging_config import setup_logging

setup_logging()

import logging
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup / shutdown hooks."""
    logger.info("=== %s v%s starting ===", settings.app_name, settings.app_version)
    logger.info("Inference mode: compphoto/Intrinsic v%s (pretrained weights)", settings.model_version)
    logger.info("Device: %s", settings.device)
    logger.info("No authentication required — open development mode")
    yield
    logger.info("=== Application shutting down ===")


limiter = Limiter(key_func=get_remote_address, default_limits=[settings.rate_limit])

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Video intrinsic decomposition API — inference only.\n\n"
        "Decomposes video frames into reflectance and shading layers using the "
        "**compphoto/Intrinsic** pretrained ordinal-shading pipeline "
        "(Careaga & Aksoy, TOG 2023/2024), then applies temporal consistency "
        "filtering and deflickering before reassembling the output video.\n\n"
        "No API key required."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_tags=[
        {"name": "Meta",        "description": "Health and info endpoints"},
        {"name": "Processing",  "description": "Video processing pipeline endpoints"},
        {"name": "Development", "description": "Dev / test endpoints (no model weights needed)"},
    ],
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(router)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled exception for %s %s", request.method, request.url)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected internal error occurred."},
    )
