# Video Intrinsic Decomposition API

A FastAPI backend for decomposing video frames into **reflectance** (albedo) and **shading** layers using the pretrained **compphoto/Intrinsic** ordinal-shading pipeline, with temporal consistency filtering and deflickering applied to the output.

> **Version 2.0.0** — Inference-only. No training. No API key required.

---

## Architecture overview

```
Video upload
    │
    ▼
Frame extraction          (OpenCV VideoCapture)
    │
    ▼
Intrinsic decomposition   (compphoto/Intrinsic v2 pretrained model)
    │  per frame: BGR uint8 → RGB linear float32 → run_pipeline()
    │             → hr_alb (reflectance) + dif_shd (shading)
    │             → sRGB encode → BGR uint8
    ▼
Reconstruct               reflectance ⊗ shading → output frame
    │
    ▼  [/process_video only]
EMA temporal filter       reduce flicker between adjacent frames
    │
    ▼  [/process_video only]
Deflicker                 luminance stabilisation + intensity normalisation
    │
    ▼
Video assembly            (OpenCV VideoWriter → mp4 / avi)
    │
    ▼
FileResponse              streamed back to client
```

---

## Setup

### 1. Python environment

```bash
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Install the compphoto/Intrinsic pipeline

```bash
bash install_intrinsic.sh
```

This installs:
- `chrislib` — helper library required by the pipeline
- `compphoto/Intrinsic` — the multi-stage ordinal-shading decomposition package

On first inference the pipeline downloads pretrained weights (~500 MB) from GitHub releases into `~/.cache/torch/hub`. Subsequent runs use the cache — no internet required.

### 3. Run the server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Swagger UI: http://localhost:8000/docs

---

## Endpoints

All endpoints are open — no authentication required.

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/health` | Liveness probe |
| `GET`  | `/info` | API name and version |
| `POST` | `/upload_video` | Decompose frames, reassemble video |
| `POST` | `/process_video` | Full pipeline: decompose → EMA → deflicker |
| `POST` | `/placeholder_video` | Dev only: grayscale + brightness, no model |

### POST /upload_video

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `file` | `UploadFile` | — | — | Video file (.mp4 .avi .mov .mkv .webm) |
| `brightness_adjustment` | `float` | `1.0` | 0.1–5.0 | Output brightness multiplier |
| `output_format` | `string` | `mp4` | mp4/avi | Output container |

### POST /process_video

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `file` | `UploadFile` | — | — | Video file |
| `filter_strength` | `float` | `0.5` | 0.0–1.0 | EMA alpha (0 = off, 1 = max smoothing) |
| `brightness_adjustment` | `float` | `1.0` | 0.1–5.0 | Output brightness multiplier |
| `smoothing_window` | `int` | `5` | 1–31 | Temporal averaging window size |
| `output_format` | `string` | `mp4` | mp4/avi | Output container |

---

## Progress logging

Long-running inference logs to the uvicorn console at every 10 frames:

```
INFO  ━━━ Decomposition started | total_frames=341 ━━━
INFO    Frame 10 / 341  (2.9%)  |  1850ms/frame  |  elapsed=18.5s  |  ETA=609.2s
INFO    Frame 20 / 341  (5.9%)  |  1830ms/frame  |  elapsed=37.1s  |  ETA=588.4s
...
INFO    Frame 341 / 341 (100%) |  elapsed=630.2s
INFO  ━━━ Decomposition complete | frames=341  total=630.2s  avg=1848ms/frame ━━━
```

Stage boundaries are also logged:

```
INFO  ── [c03a22fb] Frame extraction started ──
INFO    Frame extraction complete | frames=341  fps=30.00  size=1280x720
INFO  ── [c03a22fb] Decomposition started ──
INFO  ── [c03a22fb] Video assembly started ──
INFO  ✔ upload_and_decompose done | job=c03a22fb  total=632.4s
```

To see all per-frame logs (not just every 10), set `LOG_LEVEL=DEBUG` in your `.env`.

---

## Model integration

The pretrained model is accessed via a thin adapter stack:

```
FastAPI endpoint
    └── video_service.py
            └── inference_service.py
                    └── IntrinsicModelManager   (app/processing/intrinsic_model.py)
                            └── IntrinsicDecomposer  (models/intrinsic_decomposer.py)
                                    └── intrinsic.pipeline.run_pipeline()
```

### Using the decomposer directly

```python
import cv2
from models.intrinsic_decomposer import IntrinsicDecomposer

decomposer = IntrinsicDecomposer(device="cpu")          # lazy — loads on first call
frame = cv2.imread("frame.jpg")                         # BGR uint8

reflectance, shading = decomposer.decompose(frame)      # both BGR uint8, same size

# Reconstruct: R ⊗ S
reconstructed = IntrinsicDecomposer.reconstruct(reflectance, shading)
```

### Tensor conversion pipeline

```
OpenCV BGR uint8
  → cv2.COLOR_BGR2RGB + /255 + gamma expand (^2.2)  → RGB float32 linear [0,1]
      → run_pipeline(models, image)
          → results['hr_alb']   # high-res albedo,   float32 linear [0,1]
          → results['dif_shd']  # diffuse shading,   float32 linear [0,1]
      → gamma encode (^1/2.2) + *255
  → cv2.COLOR_RGB2BGR                                → BGR uint8
```

---

## Project structure

```
.
├── app/
│   ├── api/
│   │   └── routes.py              # FastAPI route definitions (no auth)
│   ├── processing/
│   │   ├── intrinsic_model.py     # IntrinsicModelManager adapter
│   │   ├── consistency_filter.py  # EMA + temporal window filter
│   │   ├── deflicker.py           # Luminance stabilisation + normalisation
│   │   └── video_utils.py         # Frame extraction / assembly
│   ├── services/
│   │   ├── inference_service.py   # Per-frame decomposition + progress logging
│   │   ├── video_service.py       # Stage-level orchestration + stage logs
│   │   └── filtering_service.py   # Filter + deflicker orchestration
│   ├── config.py                  # Pydantic settings (no auth fields)
│   ├── logging_config.py          # Logging setup
│   └── main.py                    # FastAPI app factory
├── models/
│   ├── intrinsic_decomposer.py    # IntrinsicDecomposer wrapper class
│   ├── download_weights.py        # Optional: pre-bundle weights offline
│   └── weights/                   # Place intrinsic_v2.pth here (optional)
├── tests/
│   ├── conftest.py                # Fixtures + autouse mock (no real model)
│   ├── test_api.py                # 25 API/HTTP tests
│   └── test_processing.py         # 25 processing unit tests
├── examples/
│   └── fastapi_usage.py           # Integration examples
├── scripts/
│   ├── run_server.py
│   └── test_pipeline.py
├── install_intrinsic.sh           # One-shot dependency installer
├── requirements.txt
└── pytest.ini
```

---

## Running tests

```bash
pytest
```

50 tests, all fast (mocked model, 5-frame 32×32 synthetic videos):

```
tests/test_api.py::TestMeta::test_health_returns_200                    PASSED
tests/test_api.py::TestMeta::test_info_has_required_keys                PASSED
tests/test_api.py::TestMeta::test_info_version_is_string                PASSED
tests/test_api.py::TestNoAuthentication::test_upload_video_no_headers   PASSED
...
50 passed in ~6s
```

Test categories:

| Module | Class | Tests |
|--------|-------|-------|
| test_api | TestMeta | 3 |
| test_api | TestNoAuthentication | 3 |
| test_api | TestPlaceholderVideo | 6 |
| test_api | TestUploadVideo | 5 |
| test_api | TestProcessVideo | 7 |
| test_api | TestOpenAPIDocs | 4 |
| test_processing | TestVideoUtils | 9 |
| test_processing | TestConsistencyFilter | 7 |
| test_processing | TestDeflicker | 6 |
| test_processing | TestIntrinsicModelManager | 6 |
| test_processing | TestInferenceService | 3 |
| **Total** | | **59** |

> **Note:** The `IntrinsicDecomposer.decompose` method is mocked globally via `autouse=True` in `conftest.py` so no real model is loaded during tests. Remove the mock to run end-to-end with real weights.

---

## Citation

```bibtex
@ARTICLE{careagaColorful,
  author={Chris Careaga and Yağız Aksoy},
  title={Colorful Diffuse Intrinsic Image Decomposition in the Wild},
  journal={ACM Trans. Graph.},
  year={2024}, volume={43}, number={6}, articleno={178},
}
@ARTICLE{careagaIntrinsic,
  author={Chris Careaga and Yağız Aksoy},
  title={Intrinsic Image Decomposition via Ordinal Shading},
  journal={ACM Trans. Graph.},
  year={2023}, volume={43}, number={1}, articleno={12},
}
```

---

## License

This project uses the compphoto/Intrinsic pipeline for academic purposes.
See https://github.com/compphoto/Intrinsic for their licensing terms.
