#!/usr/bin/env bash
# install_intrinsic.sh
# ---------------------
# Install the compphoto/Intrinsic pipeline and its helper library.
# Run this AFTER installing requirements.txt:
#
#   pip install -r requirements.txt
#   bash install_intrinsic.sh
#
# Optional: pre-download and bundle weights locally so production servers
# never need outbound access:
#
#   python models/download_weights.py

set -euo pipefail

echo "==> Installing chrislib (helper library for compphoto/Intrinsic) ..."
pip install git+https://github.com/ccareaga/chrislib.git

echo "==> Installing compphoto/Intrinsic pipeline ..."
pip install https://github.com/compphoto/Intrinsic/archive/main.zip

echo ""
echo "==> Installation complete."
echo ""
echo "To pre-download and bundle model weights locally, run:"
echo "    python models/download_weights.py"
echo ""
echo "To verify the integration, run:"
echo "    python -c \"from models.intrinsic_decomposer import IntrinsicDecomposer; print('OK')\""
