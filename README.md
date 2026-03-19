# Video Intrinsic Decomposition API

A production-quality FastAPI backend that decomposes video frames into
**reflectance** (material/colour) and **shading** (lighting) layers using a
lightweight U-Net model, then applies temporal consistency filtering and
deflickering before reassembling the output video.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Research Background](#research-background)
3. [Project Structure](#project-structure)
4. [Quick Start](#quick-start)
5. [Training on Kaggle](#training-on-kaggle)
6. [Placing Weights in the Backend](#placing-weights-in-the-backend)
7. [API Reference](#api-reference)
8. [Configuration](#configuration)
9. [Running Tests](#running-tests)
10. [Example curl Requests](#example-curl-requests)
11. [Performance Notes](#performance-notes)

---

## Architecture Overview

```
┌─────────────────────────────────────────┐
│           TRAINING (standalone)          │
│   training/train.py  (Kaggle GPU)        │
│   → model_weights.pth                   │
└─────────────┬───────────────────────────┘
              │  manual file copy
              ▼
┌─────────────────────────────────────────┐
│         BACKEND (FastAPI)               │
│                                         │
│  POST /process_video                    │
│    │                                    │
│    ├─ 1. Extract Frames                 │
│    ├─ 2. Intrinsic Decomposition        │
│    │      (IntrinsicUNet — CPU)         │
│    ├─ 3. Temporal Consistency Filter    │
│    ├─ 4. Deflickering                   │
│    ├─ 5. Frame Reconstruction           │
│    └─ 6. Assemble & Return Video        │
└─────────────────────────────────────────┘
```

**Critical separation**: The backend never imports training code.
The training script never imports backend code.

---

## Research Background

### Intrinsic Image Decomposition

Intrinsic image decomposition separates an image `I` into two components:

```
I = R ⊙ S
```

- **R** (Reflectance / Albedo): encodes the inherent surface colour and
  material properties of objects, invariant to illumination changes.
- **S** (Shading): encodes the lighting, shadows, and illumination variations.

Classic algorithms (Retinex, Weiss, Gehler et al.) used hand-crafted priors.
Modern deep approaches (direct and intrinsic networks, USI3D) use CNNs trained
on rendered or real paired data to learn the decomposition end-to-end.

This project uses a lightweight U-Net style encoder-decoder trained with a
reconstruction consistency loss:

```
L = L1(pred_R, gt_R) + L1(pred_S, gt_S) + λ · L1(pred_R ⊙ pred_S, I)
```

### Temporal Consistency Filtering

Applying per-frame decomposition independently produces temporally inconsistent
output ("flickering") because small appearance changes between frames lead to
different decompositions. Two complementary strategies are applied:

**Exponential Moving Average (EMA)**
```
output[t] = α · output[t-1] + (1-α) · frame[t]
```
High α smooths aggressively; α=0 disables smoothing.

**Temporal Window Averaging**
Each frame is replaced by the mean of a symmetric neighbourhood:
```
output[t] = mean(frames[t-w/2 : t+w/2])
```

Both methods reduce flickering at the cost of slight temporal blurring.

### Video Stream Stability and Deflickering

Flickering arises from:
- Frame-to-frame exposure variation (camera AGC)
- Compression artefacts
- Inconsistent model predictions

This system applies two deflickering passes:

**Luminance Stabilisation**: scales each frame so its mean luminance (Y channel
in YUV) matches a global target, suppressing exposure drift.

**Intensity Normalisation**: stretches per-frame pixel ranges into a consistent
band `[min_out, max_out]`, preventing outlier frames from dominating the output.

---

## Project Structure

```
video_intrinsic_backend/
│
├── app/
│   ├── main.py                  # FastAPI app factory, lifespan, middleware
│   ├── config.py                # Pydantic Settings (env-overridable)
│   ├── logging_config.py        # Structured logging (console + file)
│   │
│   ├── api/
│   │   ├── auth.py              # X-API-Key header validation dependency
│   │   └── routes.py            # All route definitions + SlowAPI rate limits
│   │
│   ├── services/
│   │   ├── video_service.py     # High-level pipeline orchestrators
│   │   ├── inference_service.py # Singleton model manager + batch inference
│   │   └── filtering_service.py # Consistency filter + deflicker orchestrator
│   │
│   └── processing/
│       ├── video_utils.py       # Frame extraction, assembly, placeholder
│       ├── intrinsic_model.py   # U-Net definition + IntrinsicModelManager
│       ├── consistency_filter.py# EMA + temporal window filtering
│       └── deflicker.py         # Luminance stabilisation + normalisation
│
├── models/
│   └── weights/
│       └── model_weights.pth    # ← Place downloaded weights here
│
├── training/
│   └── train.py                 # STANDALONE training script (Kaggle-ready)
│
├── scripts/
│   ├── run_server.py            # Convenience server launcher
│   └── test_pipeline.py        # Local integration test (no HTTP)
│
├── tests/
│   ├── conftest.py              # Shared fixtures, synthetic video helpers
│   ├── test_api.py              # HTTP endpoint tests (TestClient)
│   └── test_processing.py       # Unit tests for all processing modules
│
├── temp/
│   ├── uploads/                 # Temporary video uploads (auto-cleaned)
│   ├── frames/                  # (reserved for future disk buffering)
│   └── outputs/                 # Processed output videos
│
├── logs/
│   └── app.log                  # Rotating structured log file
│
├── .env.example                 # Template for environment configuration
├── .gitignore
├── pytest.ini
└── requirements.txt
```

---

## Quick Start

### 1. Clone and set up environment

```bash
git clone https://github.com/Akshat1000Sharma/video-intrinsic-decomposition-for-computer-vision

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure (optional)

```bash
cp .env.example .env
# Edit .env to change API keys, rate limits, etc.
```

### 3. Start the server

```bash
# Option A — via convenience script
python scripts/run_server.py

# Option B — via uvicorn directly
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Option C — dev mode with auto-reload
python scripts/run_server.py --reload
```

The server starts at **http://localhost:8000**

Interactive docs: **http://localhost:8000/docs**

> **Note**: If `models/weights/model_weights.pth` is absent, the backend starts
> in *placeholder mode* using random model weights and emits a warning. All
> endpoints remain functional — only inference quality is affected.

---

## Training on Kaggle

The training system is **completely independent** from the backend.

### Step 1 — Open Kaggle

Go to [kaggle.com](https://kaggle.com) → New Notebook → GPU accelerator.

### Step 2 — Upload training script

Upload `training/train.py` to the notebook or paste it into a code cell.

### Step 3 — Prepare dataset (choose one)

**Option A — Use SyntheticDataset** (no extra data needed, for prototyping):
```python
# The script auto-detects if DATA_ROOT/images is missing and falls back
# to synthetic data automatically. Just run train.py as-is.
```

**Option B — Use real paired data**:
Upload your dataset so that it appears at `/kaggle/input/your-dataset/`:
```
/kaggle/input/your-dataset/
    images/       ← input RGB frames
    reflectance/  ← ground truth reflectance
    shading/      ← ground truth shading
```

Then set the environment variable:
```python
import os
os.environ["DATA_ROOT"] = "/kaggle/input/your-dataset"
```

### Step 4 — Configure and run

```python
import os
os.environ["EPOCHS"] = "50"
os.environ["BATCH_SIZE"] = "16"
os.environ["LR"] = "0.001"
os.environ["IMG_SIZE"] = "256"
os.environ["OUTPUT_DIR"] = "/kaggle/working"

exec(open("train.py").read())
# or: %run train.py
```

### Step 5 — Download weights

After training completes, download `model_weights.pth` from the Kaggle output
panel (right sidebar → Output → Download).

---

## Placing Weights in the Backend

After downloading `model_weights.pth` from Kaggle:

```bash
# From your local machine, copy the file to:
cp ~/Downloads/model_weights.pth models/weights/model_weights.pth
```

Verify placement:
```bash
ls -lh models/weights/
# Should show: model_weights.pth
```

Restart the server — it will automatically detect and load the weights:
```
INFO | Loading IntrinsicUNet on CPU …
INFO | Model weights loaded from models/weights/model_weights.pth
```

---

## API Reference

All endpoints require the `X-API-Key` header.

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Liveness probe |
| `/info` | GET | API name + version |
| `/upload_video` | POST | Decompose only (no filtering) |
| `/process_video` | POST | Full pipeline |
| `/placeholder_video` | POST | Dev: grayscale + brightness (no model) |
| `/docs` | GET | Swagger UI |
| `/redoc` | GET | ReDoc UI |

### POST /process_video Parameters

| Field | Type | Default | Range | Description |
|---|---|---|---|---|
| `file` | file | — | — | Video file (mp4, avi, mov, mkv, webm) |
| `filter_strength` | float | 0.5 | 0.0–1.0 | EMA alpha for temporal smoothing |
| `brightness_adjustment` | float | 1.0 | 0.1–5.0 | Output brightness multiplier |
| `smoothing_window` | int | 5 | 1–31 | Temporal averaging window size |
| `output_format` | string | mp4 | mp4/avi | Output container |

---

## Configuration

All settings live in `app/config.py` and can be overridden via environment
variables or a `.env` file:

| Variable | Default | Description |
|---|---|---|
| `VALID_API_KEYS` | `["dev-key-12345","prod-key-99999"]` | JSON array of valid keys |
| `RATE_LIMIT` | `10/minute` | SlowAPI rate limit string |
| `MODEL_INPUT_SIZE` | `256` | Model input resolution (px) |
| `MAX_UPLOAD_SIZE_MB` | `500` | Upload size cap |
| `MAX_FRAMES` | `3000` | Frame extraction safety cap |
| `DEBUG` | `false` | Enable debug logging |

---

## Running Tests

```bash
# All tests
pytest

# Verbose output
pytest -v

# Processing unit tests only
pytest tests/test_processing.py -v

# API tests only
pytest tests/test_api.py -v

# Local pipeline integration test (no HTTP server)
python scripts/test_pipeline.py

# Full pipeline mode
python scripts/test_pipeline.py --mode full

# Placeholder mode only
python scripts/test_pipeline.py --mode placeholder
```

---

## Example curl Requests

### Health check
```bash
curl http://localhost:8000/health
```

### Placeholder video (dev, no model weights needed)
```bash
curl -X POST http://localhost:8000/placeholder_video \
  -H "X-API-Key: dev-key-12345" \
  -F "file=@my_video.mp4" \
  -F "brightness_adjustment=1.2" \
  -F "output_format=mp4" \
  --output placeholder_output.mp4
```

### Upload and decompose (inference only)
```bash
curl -X POST http://localhost:8000/upload_video \
  -H "X-API-Key: dev-key-12345" \
  -F "file=@my_video.mp4" \
  -F "brightness_adjustment=1.0" \
  -F "output_format=mp4" \
  --output decomposed_output.mp4
```

### Full pipeline (decompose + filter + deflicker)
```bash
curl -X POST http://localhost:8000/process_video \
  -H "X-API-Key: dev-key-12345" \
  -F "file=@my_video.mp4" \
  -F "filter_strength=0.4" \
  -F "brightness_adjustment=1.0" \
  -F "smoothing_window=5" \
  -F "output_format=mp4" \
  --output processed_output.mp4
```

### No API key (expect 403)
```bash
curl -X POST http://localhost:8000/process_video \
  -F "file=@my_video.mp4"
# → {"detail":"Invalid or missing API key. Pass X-API-Key header."}
```

---

## Performance Notes

- **Inference device**: CPU only. GPU is only used during training.
- **Lazy model loading**: The model is loaded on the first inference call and
  cached for the lifetime of the process.
- **Batch size**: Fixed at 1 for memory efficiency on CPU.
- **Max frames**: Capped at 3000 by default to prevent OOM on long videos.
- **Temp files**: Upload files are deleted immediately after processing.
  Output files persist in `temp/outputs/` until the next restart.
- **Workers**: Use `--workers 1` with uvicorn (model singleton is not
  process-safe across forked workers without additional synchronisation).
