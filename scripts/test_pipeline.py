import argparse
import logging
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.logging_config import setup_logging

setup_logging()
logger = logging.getLogger("test_pipeline")


def create_synthetic_video(output_path: Path, n_frames: int = 30, fps: float = 10.0) -> None:
    h, w = 120, 160
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

    for i in range(n_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        t = i / n_frames
        frame[:, :, 0] = int(255 * t)
        frame[:, :, 1] = int(255 * (1 - t))
        frame[:, :, 2] = int(128 + 127 * np.sin(2 * np.pi * t))
        cx = int(w * t)
        cy = h // 2
        cv2.circle(frame, (cx, cy), 15, (255, 255, 255), -1)
        writer.write(frame)

    writer.release()
    logger.info("Synthetic video created: %s (%d frames @ %.1f fps)", output_path, n_frames, fps)


def run_placeholder_pipeline(video_path: Path, output_path: Path) -> None:
    from app.processing.video_utils import (
        assemble_video,
        extract_frames,
        process_frame_placeholder,
    )

    logger.info("--- Placeholder Pipeline ---")
    frames, meta = extract_frames(video_path)
    logger.info("Extracted %d frames | fps=%.2f | %dx%d", len(frames), meta["fps"], meta["width"], meta["height"])

    processed = [process_frame_placeholder(f, brightness_adjustment=1.2) for f in frames]
    result = assemble_video(processed, meta["fps"], output_path, output_format="mp4")
    logger.info("Output written: %s", result)

    meta_out = {}
    cap = cv2.VideoCapture(str(result))
    meta_out["frame_count"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    meta_out["fps"] = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    assert meta_out["frame_count"] == len(processed), (
        f"Frame count mismatch: expected {len(processed)}, got {meta_out['frame_count']}"
    )
    logger.info("[OK] Placeholder pipeline passed | output_frames=%d", meta_out["frame_count"])


def run_full_pipeline(video_path: Path, output_path: Path) -> None:
    from app.processing.video_utils import assemble_video, extract_frames
    from app.services.filtering_service import apply_full_filter_pipeline
    from app.services.inference_service import run_intrinsic_decomposition

    logger.info("--- Full Pipeline ---")
    frames, meta = extract_frames(video_path)
    logger.info("Extracted %d frames | fps=%.2f", len(frames), meta["fps"])

    logger.info("Stage 1: Intrinsic decomposition ...")
    frames = run_intrinsic_decomposition(frames)

    logger.info("Stage 2: Filtering + deflickering ...")
    frames = apply_full_filter_pipeline(
        frames,
        filter_strength=0.4,
        smoothing_window=3,
        brightness_adjustment=1.0,
    )

    result = assemble_video(frames, meta["fps"], output_path, output_format="mp4")
    logger.info("Output written: %s", result)

    cap = cv2.VideoCapture(str(result))
    out_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    assert out_count == len(frames), f"Frame mismatch: expected {len(frames)}, got {out_count}"
    logger.info("[OK] Full pipeline passed | output_frames=%d", out_count)


def test_edge_cases() -> None:
    from app.processing.video_utils import extract_frames

    logger.info("--- Edge Case Tests ---")

    try:
        extract_frames("/tmp/this_does_not_exist_xyz.mp4")
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        logger.info("[OK] Non-existent file raises FileNotFoundError")

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        p = Path(f.name)

    h, w = 64, 64
    writer = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    writer.write(np.zeros((h, w, 3), dtype=np.uint8))
    writer.release()

    frames, meta = extract_frames(p)
    assert len(frames) >= 1, "Single-frame video should yield at least 1 frame"
    logger.info("[OK] Single-frame video: extracted %d frame(s)", len(frames))
    p.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["placeholder", "full", "both"],
        default="both",
        help="Which pipeline variant to test",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        video_path = tmp / "synthetic_input.mp4"
        create_synthetic_video(video_path, n_frames=30, fps=10.0)

        if args.mode in ("placeholder", "both"):
            run_placeholder_pipeline(video_path, tmp / "placeholder_output")

        if args.mode in ("full", "both"):
            run_full_pipeline(video_path, tmp / "full_output")

        test_edge_cases()

    logger.info("=== All pipeline tests passed ===")


if __name__ == "__main__":
    main()
