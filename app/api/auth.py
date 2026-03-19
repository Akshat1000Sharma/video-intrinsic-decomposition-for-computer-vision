"""
API Key authentication middleware.

Clients must supply:
    X-API-Key: <key>

Valid keys are defined in settings.valid_api_keys.
"""

from fastapi import Security, HTTPException, status
from fastapi.security.api_key import APIKeyHeader
from app.config import settings
from app.logging_config import get_logger

logger = get_logger(__name__)

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)


async def require_api_key(api_key: str = Security(API_KEY_HEADER)) -> str:
    """
    Dependency that validates the X-API-Key header.
    Raises HTTP 403 if the key is missing or invalid.
    """
    if api_key and api_key in settings.valid_api_keys:
        logger.debug("API key authenticated successfully.")
        return api_key

    logger.warning("Rejected request: invalid or missing API key.")
    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Invalid or missing API key. Pass X-API-Key header.",
    )
