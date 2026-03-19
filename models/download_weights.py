"""
download_weights.py
===================
Helper script to pre-download and bundle the compphoto/Intrinsic pretrained
weights into models/weights/ so that IntrinsicDecomposer can run fully offline.

Run once before deploying:
    python models/download_weights.py

What this does
--------------
1. Installs / verifies that 'intrinsic' and 'chrislib' packages are present.
2. Calls the upstream load_models('v2') which downloads weights from GitHub
   releases into the torch cache directory.
3. Copies / re-exports the state-dicts into a single bundled file:
       models/weights/intrinsic_v2.pth
   This bundled file can be shipped with the project so that production
   servers never need outbound internet access.

Usage
-----
    # From the project root:
    python models/download_weights.py

    # Optional: specify a different output path
    python models/download_weights.py --output models/weights/custom.pth

Environment
-----------
Set INTRINSIC_WEIGHTS_DIR to override the cache directory used by load_models.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dependency check
# ---------------------------------------------------------------------------

REQUIRED_PACKAGES = {
    "intrinsic": "https://github.com/compphoto/Intrinsic/archive/main.zip",
    "chrislib": "git+https://github.com/ccareaga/chrislib.git",
}


def _ensure_dependencies() -> None:
    missing = []
    for pkg, install_url in REQUIRED_PACKAGES.items():
        try:
            __import__(pkg)
        except ImportError:
            missing.append((pkg, install_url))

    if missing:
        logger.error("Missing required packages:")
        for pkg, url in missing:
            logger.error("  pip install %s", url)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Main download logic
# ---------------------------------------------------------------------------

def download_and_bundle(output_path: Path, model_version: str = "v2") -> None:
    """Download upstream weights and save as a bundled .pth file."""
    import torch
    from intrinsic.pipeline import load_models  # type: ignore

    logger.info("Downloading compphoto/Intrinsic weights (version=%s) …", model_version)
    models = load_models(model_version)

    # Bundle: save each sub-model's state_dict under its key
    bundle: dict = {}
    for name, obj in models.items():
        if hasattr(obj, "state_dict"):
            bundle[name] = obj.state_dict()
            logger.info("  Bundling sub-model: %s", name)
        else:
            logger.info("  Skipping non-module entry: %s (%s)", name, type(obj).__name__)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, output_path)
    logger.info("Bundled weights saved → %s  (%.1f MB)", output_path,
                output_path.stat().st_size / 1_048_576)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Download compphoto/Intrinsic weights")
    parser.add_argument(
        "--output",
        default=str(Path(__file__).parent / "weights" / "intrinsic_v2.pth"),
        help="Output path for the bundled checkpoint",
    )
    parser.add_argument(
        "--version",
        default="v2",
        help="Model version to download (default: v2)",
    )
    args = parser.parse_args()

    _ensure_dependencies()
    download_and_bundle(Path(args.output), model_version=args.version)
    logger.info("Done.  Set weights_path='%s' in IntrinsicDecomposer to use offline.", args.output)


if __name__ == "__main__":
    main()
