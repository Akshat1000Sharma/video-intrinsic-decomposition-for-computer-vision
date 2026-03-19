"""
Application configuration — inference-only build.
All settings can be overridden via environment variables or a .env file.
"""

from pydantic_settings import BaseSettings
from pydantic import Field, field_validator
import json
from pathlib import Path
from typing import List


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

    # --- Model (inference-only, no local weights file required) ---
    model_version: str = "v2"          # passed to load_models()
    model_input_size: int = 256        # retained for API compat; pipeline resizes internally
    device: str = "cpu"

    # --- Rate Limiting ---
    rate_limit: str = "10/minute"

    # --- Video Processing Defaults ---
    default_filter_strength: float = 0.5
    default_brightness_adjustment: float = 1.0
    default_smoothing_window: int = 5
    default_output_format: str = "mp4"
    max_upload_size_mb: int = 500
    max_frames: int = 3000
    valid_api_keys: List[str] = []
    @field_validator("valid_api_keys", mode="before")
    @classmethod
    def parse_keys(cls, v):
        if isinstance(v, str):
            return json.loads(v)
        return v
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()

for d in [settings.uploads_dir, settings.frames_dir, settings.outputs_dir]:
    d.mkdir(parents=True, exist_ok=True)
