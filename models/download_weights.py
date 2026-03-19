from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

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


def download_and_bundle(output_path: Path, model_version: str = "v2") -> None:
    import torch
    from intrinsic.pipeline import load_models

    logger.info("Downloading compphoto/Intrinsic weights (version=%s) ...", model_version)
    models = load_models(model_version)

    bundle: dict = {}
    for name, obj in models.items():
        if hasattr(obj, "state_dict"):
            bundle[name] = obj.state_dict()
            logger.info("  Bundling sub-model: %s", name)
        else:
            logger.info("  Skipping non-module entry: %s (%s)", name, type(obj).__name__)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, output_path)
    logger.info("Bundled weights saved -> %s  (%.1f MB)", output_path,
                output_path.stat().st_size / 1_048_576)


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
