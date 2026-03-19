"""
API endpoint tests — no authentication required.

Coverage
--------
  Meta          : /health, /info
  Placeholder   : happy path, empty upload, bad extension, params
  Upload video  : happy path, empty upload, bad extension
  Process video : happy path, empty upload, bad extension, edge params
  OpenAPI docs  : /docs, /redoc, /openapi.json schema

All video endpoints use tiny 5-frame 256×256 synthetic MP4s so the suite
runs in seconds even with the real HTTP stack.
"""

from __future__ import annotations

import pytest
from tests.conftest import make_synthetic_video_bytes


# ═══════════════════════════════════════════════════════════════════════════
# Meta
# ═══════════════════════════════════════════════════════════════════════════

class TestMeta:
    """Health-check and info endpoints."""

    def test_health_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200, resp.text
        assert resp.json()["status"] == "ok"

    def test_info_has_required_keys(self, client):
        resp = client.get("/info")
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert "name" in data
        assert "version" in data
        assert "docs" in data

    def test_info_version_is_string(self, client):
        resp = client.get("/info")
        assert isinstance(resp.json()["version"], str)


# ═══════════════════════════════════════════════════════════════════════════
# No authentication — all endpoints open
# ═══════════════════════════════════════════════════════════════════════════

class TestNoAuthentication:
    """Verify endpoints are accessible without any headers."""

    def test_upload_video_no_headers(self, client):
        """Endpoint must not return 401 or 403 without auth headers."""
        video = make_synthetic_video_bytes(n_frames=5)
        resp = client.post(
            "/upload_video",
            files={"file": ("t.mp4", video, "video/mp4")},
        )
        assert resp.status_code not in (401, 403), (
            f"Expected open access, got {resp.status_code}: {resp.text}"
        )

    def test_process_video_no_headers(self, client):
        video = make_synthetic_video_bytes(n_frames=5)
        resp = client.post(
            "/process_video",
            files={"file": ("t.mp4", video, "video/mp4")},
        )
        assert resp.status_code not in (401, 403)

    def test_placeholder_no_headers(self, client):
        video = make_synthetic_video_bytes(n_frames=5)
        resp = client.post(
            "/placeholder_video",
            files={"file": ("t.mp4", video, "video/mp4")},
        )
        assert resp.status_code not in (401, 403)


# ═══════════════════════════════════════════════════════════════════════════
# Placeholder endpoint
# ═══════════════════════════════════════════════════════════════════════════

class TestPlaceholderVideo:
    """Placeholder pipeline — fast, no model weights required."""

    def test_returns_200_and_video_content_type(self, client):
        video = make_synthetic_video_bytes(n_frames=5)
        resp = client.post(
            "/placeholder_video",
            files={"file": ("t.mp4", video, "video/mp4")},
            data={"brightness_adjustment": "1.0", "output_format": "mp4"},
        )
        assert resp.status_code == 200, resp.text
        assert resp.headers["content-type"].startswith("video/")

    def test_returns_non_empty_body(self, client):
        video = make_synthetic_video_bytes(n_frames=5)
        resp = client.post(
            "/placeholder_video",
            files={"file": ("t.mp4", video, "video/mp4")},
        )
        assert resp.status_code == 200
        assert len(resp.content) > 100

    def test_empty_upload_returns_400(self, client):
        resp = client.post(
            "/placeholder_video",
            files={"file": ("empty.mp4", b"", "video/mp4")},
        )
        assert resp.status_code == 400

    def test_unsupported_extension_returns_415(self, client):
        resp = client.post(
            "/placeholder_video",
            files={"file": ("clip.xyz", b"fake", "application/octet-stream")},
        )
        assert resp.status_code == 415

    def test_brightness_param_accepted(self, client):
        video = make_synthetic_video_bytes(n_frames=5)
        resp = client.post(
            "/placeholder_video",
            files={"file": ("t.mp4", video, "video/mp4")},
            data={"brightness_adjustment": "1.5"},
        )
        assert resp.status_code == 200

    def test_avi_output_format(self, client):
        video = make_synthetic_video_bytes(n_frames=5)
        resp = client.post(
            "/placeholder_video",
            files={"file": ("t.mp4", video, "video/mp4")},
            data={"output_format": "avi"},
        )
        assert resp.status_code == 200


# ═══════════════════════════════════════════════════════════════════════════
# Upload video endpoint
# ═══════════════════════════════════════════════════════════════════════════

class TestUploadVideo:
    """/upload_video — decompose-only endpoint."""

    def test_returns_200(self, client):
        video = make_synthetic_video_bytes(n_frames=5)
        resp = client.post(
            "/upload_video",
            files={"file": ("input.mp4", video, "video/mp4")},
            data={"brightness_adjustment": "1.0", "output_format": "mp4"},
        )
        assert resp.status_code == 200, resp.text

    def test_response_is_video(self, client):
        video = make_synthetic_video_bytes(n_frames=5)
        resp = client.post(
            "/upload_video",
            files={"file": ("input.mp4", video, "video/mp4")},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("video/")
        assert len(resp.content) > 100

    def test_empty_file_returns_400(self, client):
        resp = client.post(
            "/upload_video",
            files={"file": ("empty.mp4", b"", "video/mp4")},
        )
        assert resp.status_code == 400

    def test_unsupported_extension_returns_415(self, client):
        resp = client.post(
            "/upload_video",
            files={"file": ("video.bmp", b"x" * 50, "image/bmp")},
        )
        assert resp.status_code == 415

    def test_mov_extension_accepted(self, client):
        video = make_synthetic_video_bytes(n_frames=5)
        resp = client.post(
            "/upload_video",
            files={"file": ("input.mov", video, "video/mp4")},
        )
        # Should reach processing (not 415)
        assert resp.status_code != 415


# ═══════════════════════════════════════════════════════════════════════════
# Process video endpoint
# ═══════════════════════════════════════════════════════════════════════════

class TestProcessVideo:
    """/process_video — full pipeline endpoint."""

    def test_returns_200(self, client):
        video = make_synthetic_video_bytes(n_frames=5)
        resp = client.post(
            "/process_video",
            files={"file": ("input.mp4", video, "video/mp4")},
            data={
                "filter_strength": "0.3",
                "brightness_adjustment": "1.0",
                "smoothing_window": "3",
                "output_format": "mp4",
            },
        )
        assert resp.status_code == 200, resp.text

    def test_response_is_video_with_content(self, client):
        video = make_synthetic_video_bytes(n_frames=5)
        resp = client.post(
            "/process_video",
            files={"file": ("input.mp4", video, "video/mp4")},
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("video/")
        assert len(resp.content) > 100

    def test_empty_upload_returns_400(self, client):
        resp = client.post(
            "/process_video",
            files={"file": ("empty.mp4", b"", "video/mp4")},
        )
        assert resp.status_code == 400

    def test_unsupported_extension_returns_415(self, client):
        resp = client.post(
            "/process_video",
            files={"file": ("clip.docx", b"fake", "application/octet-stream")},
        )
        assert resp.status_code == 415

    def test_edge_params_min_values(self, client):
        video = make_synthetic_video_bytes(n_frames=5)
        resp = client.post(
            "/process_video",
            files={"file": ("input.mp4", video, "video/mp4")},
            data={
                "filter_strength": "0.0",
                "brightness_adjustment": "0.1",
                "smoothing_window": "1",
            },
        )
        assert resp.status_code == 200

    def test_edge_params_max_values(self, client):
        video = make_synthetic_video_bytes(n_frames=5)
        resp = client.post(
            "/process_video",
            files={"file": ("input.mp4", video, "video/mp4")},
            data={
                "filter_strength": "1.0",
                "brightness_adjustment": "5.0",
                "smoothing_window": "31",
            },
        )
        assert resp.status_code == 200

    def test_avi_output_format(self, client):
        video = make_synthetic_video_bytes(n_frames=5)
        resp = client.post(
            "/process_video",
            files={"file": ("input.mp4", video, "video/mp4")},
            data={"output_format": "avi"},
        )
        assert resp.status_code == 200


# ═══════════════════════════════════════════════════════════════════════════
# OpenAPI docs
# ═══════════════════════════════════════════════════════════════════════════

class TestOpenAPIDocs:
    """Swagger UI, ReDoc, and OpenAPI schema."""

    def test_docs_accessible(self, client):
        assert client.get("/docs").status_code == 200

    def test_redoc_accessible(self, client):
        assert client.get("/redoc").status_code == 200

    def test_openapi_json_has_all_paths(self, client):
        resp = client.get("/openapi.json")
        assert resp.status_code == 200
        schema = resp.json()
        assert "paths" in schema
        for path in ("/upload_video", "/process_video", "/placeholder_video"):
            assert path in schema["paths"], f"Missing path: {path}"

    def test_openapi_no_security_schemes(self, client):
        """Confirm auth has been fully removed from the schema."""
        schema = client.get("/openapi.json").json()
        components = schema.get("components", {})
        security_schemes = components.get("securitySchemes", {})
        assert "APIKeyHeader" not in security_schemes, (
            "APIKeyHeader security scheme still present in OpenAPI schema"
        )
