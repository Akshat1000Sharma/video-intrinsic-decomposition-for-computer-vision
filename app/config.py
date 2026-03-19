"""
Application configuration using Pydantic Settings.
All settings can be overridden via environment variables.
"""

from pydantic_settings import BaseSettings
from pydantic import Field, field_validator
from pathlib import Path
from typing import List

# Resolve .env path from project root so it's found regardless of CWD
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_FILE = _PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    # --- App Info ---
    app_name: str = "Video Intrinsic Decomposition API"
    app_version: str = "2.0.0"
    debug: bool = False

    # --- Paths ---
    base_dir: Path = Path(__file__).resolve().parent.parent
    temp_dir: Path = base_dir / "temp"
    uploads_dir: Path = base_dir / "temp" / "uploads"
    frames_dir: Path = base_dir / "temp" / "frames"
    outputs_dir: Path = base_dir / "temp" / "outputs"

    # Weights: local bundle takes priority; if absent, auto-download occurs.
    weights_path: Path = base_dir / "models" / "weights" / "intrinsic_v2.pth"

    # --- Model ---
    model_version: str = "v2"          # passed to load_models()
    model_input_size: int = 256        # kept for API compat; pipeline resizes internally
    batch_size: int = 1
    device: str = "cpu"

    # --- API Auth ---
    valid_api_keys: List[str] = Field(
        default=["dev-key-12345", "prod-key-99999"],
        description="List of valid API keys for X-API-Key header",
    )

    @field_validator("valid_api_keys", mode="after")
    @classmethod
    def ensure_api_keys(cls, v: List[str]) -> List[str]:
        """Fallback to default keys if env parsing yields an empty list."""
        if not v:
            return ["dev-key-12345", "prod-key-99999"]
        return v

    # --- Rate Limiting ---
    rate_limit: str = "10/minute"

    # --- Video Processing Defaults ---
    default_filter_strength: float = 0.5
    default_brightness_adjustment: float = 1.0
    default_smoothing_window: int = 5
    default_output_format: str = "mp4"
    max_upload_size_mb: int = 500
    max_frames: int = 3000

    class Config:
        env_file = str(_ENV_FILE)
        env_file_encoding = "utf-8"


settings = Settings()

# Ensure temp directories exist on import
for d in [settings.uploads_dir, settings.frames_dir, settings.outputs_dir]:
    d.mkdir(parents=True, exist_ok=True)
