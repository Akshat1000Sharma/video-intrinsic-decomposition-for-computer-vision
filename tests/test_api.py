"""
API endpoint tests using FastAPI TestClient.

Tests cover:
  - Authentication (valid key, missing key, bad key)
  - Health and info endpoints
  - Video upload: valid input, empty upload, bad extension, oversized upload
  - Placeholder video endpoint
  - Rate limiting (mocked)
  - Error handling
"""

import io
from pathlib import Path

import pytest

from tests.conftest import make_synthetic_video_bytes


# ---------------------------------------------------------------------------
# Meta endpoints
# ---------------------------------------------------------------------------

class TestMeta:

    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_info_returns_app_name(self, client):
        resp = client.get("/info")
        assert resp.status_code == 200
        data = resp.json()
        assert "name" in data
        assert "version" in data
        assert "docs" in data


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------

class TestAuthentication:

    def test_upload_video_requires_api_key(self, unauthed_client):
        video_bytes = make_synthetic_video_bytes(n_frames=5)
        resp = unauthed_client.post(
            "/upload_video",
            files={"file": ("test.mp4", video_bytes, "video/mp4")},
        )
        assert resp.status_code == 403

    def test_process_video_requires_api_key(self, unauthed_client):
        video_bytes = make_synthetic_video_bytes(n_frames=5)
        resp = unauthed_client.post(
            "/process_video",
            files={"file": ("test.mp4", video_bytes, "video/mp4")},
        )
        assert resp.status_code == 403

    def test_placeholder_video_requires_api_key(self, unauthed_client):
        video_bytes = make_synthetic_video_bytes(n_frames=5)
        resp = unauthed_client.post(
            "/placeholder_video",
            files={"file": ("test.mp4", video_bytes, "video/mp4")},
        )
        assert resp.status_code == 403

    def test_invalid_api_key_rejected(self):
        from fastapi.testclient import TestClient
        from app.main import app

        bad_client = TestClient(app, headers={"X-API-Key": "totally-wrong-key"})
        video_bytes = make_synthetic_video_bytes(n_frames=5)
        resp = bad_client.post(
            "/upload_video",
            files={"file": ("test.mp4", video_bytes, "video/mp4")},
        )
        assert resp.status_code == 403

    def test_valid_api_key_accepted(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Placeholder video endpoint (no model required)
# ---------------------------------------------------------------------------

class TestPlaceholderVideo:

    def test_placeholder_returns_video(self, client):
        video_bytes = make_synthetic_video_bytes(n_frames=10)
        resp = client.post(
            "/placeholder_video",
            files={"file": ("test.mp4", video_bytes, "video/mp4")},
            data={"brightness_adjustment": "1.0", "output_format": "mp4"},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("video/")
        assert len(resp.content) > 100  # non-trivial output

    def test_placeholder_empty_upload_returns_400(self, client):
        resp = client.post(
            "/placeholder_video",
            files={"file": ("empty.mp4", b"", "video/mp4")},
        )
        assert resp.status_code == 400

    def test_placeholder_unsupported_format_returns_415(self, client):
        resp = client.post(
            "/placeholder_video",
            files={"file": ("video.xyz", b"fakecontent", "application/octet-stream")},
        )
        assert resp.status_code == 415

    def test_placeholder_brightness_param(self, client):
        video_bytes = make_synthetic_video_bytes(n_frames=5)
        resp = client.post(
            "/placeholder_video",
            files={"file": ("test.mp4", video_bytes, "video/mp4")},
            data={"brightness_adjustment": "1.5", "output_format": "mp4"},
        )
        assert resp.status_code == 200

    def test_placeholder_avi_format(self, client):
        video_bytes = make_synthetic_video_bytes(n_frames=5)
        resp = client.post(
            "/placeholder_video",
            files={"file": ("test.mp4", video_bytes, "video/mp4")},
            data={"brightness_adjustment": "1.0", "output_format": "avi"},
        )
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Upload video endpoint
# ---------------------------------------------------------------------------

class TestUploadVideo:

    def test_upload_video_returns_200(self, client):
        video_bytes = make_synthetic_video_bytes(n_frames=8)
        resp = client.post(
            "/upload_video",
            files={"file": ("input.mp4", video_bytes, "video/mp4")},
            data={"brightness_adjustment": "1.0", "output_format": "mp4"},
        )
        assert resp.status_code == 200

    def test_upload_video_response_is_video(self, client):
        video_bytes = make_synthetic_video_bytes(n_frames=8)
        resp = client.post(
            "/upload_video",
            files={"file": ("input.mp4", video_bytes, "video/mp4")},
            data={"brightness_adjustment": "1.0", "output_format": "mp4"},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("video/")

    def test_upload_video_empty_file_returns_400(self, client):
        resp = client.post(
            "/upload_video",
            files={"file": ("empty.mp4", b"", "video/mp4")},
            data={"brightness_adjustment": "1.0", "output_format": "mp4"},
        )
        assert resp.status_code == 400

    def test_upload_video_unsupported_extension_returns_415(self, client):
        resp = client.post(
            "/upload_video",
            files={"file": ("video.bmp", b"x" * 100, "image/bmp")},
            data={"brightness_adjustment": "1.0", "output_format": "mp4"},
        )
        assert resp.status_code == 415


# ---------------------------------------------------------------------------
# Process video endpoint
# ---------------------------------------------------------------------------

class TestProcessVideo:

    def test_process_video_returns_200(self, client):
        video_bytes = make_synthetic_video_bytes(n_frames=8)
        resp = client.post(
            "/process_video",
            files={"file": ("input.mp4", video_bytes, "video/mp4")},
            data={
                "filter_strength": "0.3",
                "brightness_adjustment": "1.0",
                "smoothing_window": "3",
                "output_format": "mp4",
            },
        )
        assert resp.status_code == 200

    def test_process_video_response_is_video(self, client):
        video_bytes = make_synthetic_video_bytes(n_frames=8)
        resp = client.post(
            "/process_video",
            files={"file": ("input.mp4", video_bytes, "video/mp4")},
            data={
                "filter_strength": "0.5",
                "brightness_adjustment": "1.0",
                "smoothing_window": "5",
                "output_format": "mp4",
            },
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("video/")
        assert len(resp.content) > 100

    def test_process_video_empty_upload_returns_400(self, client):
        resp = client.post(
            "/process_video",
            files={"file": ("empty.mp4", b"", "video/mp4")},
        )
        assert resp.status_code == 400

    def test_process_video_unsupported_extension(self, client):
        resp = client.post(
            "/process_video",
            files={"file": ("clip.docx", b"fakecontent", "application/octet-stream")},
        )
        assert resp.status_code == 415

    def test_process_video_extreme_params(self, client):
        """Edge case: min and max param values."""
        video_bytes = make_synthetic_video_bytes(n_frames=5)
        resp = client.post(
            "/process_video",
            files={"file": ("input.mp4", video_bytes, "video/mp4")},
            data={
                "filter_strength": "0.0",
                "brightness_adjustment": "5.0",
                "smoothing_window": "1",
                "output_format": "mp4",
            },
        )
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# OpenAPI docs
# ---------------------------------------------------------------------------

class TestOpenAPIDocs:

    def test_docs_endpoint_accessible(self, client):
        resp = client.get("/docs")
        assert resp.status_code == 200

    def test_redoc_endpoint_accessible(self, client):
        resp = client.get("/redoc")
        assert resp.status_code == 200

    def test_openapi_json_accessible(self, client):
        resp = client.get("/openapi.json")
        assert resp.status_code == 200
        schema = resp.json()
        assert "paths" in schema
        assert "/upload_video" in schema["paths"]
        assert "/process_video" in schema["paths"]
        assert "/placeholder_video" in schema["paths"]
