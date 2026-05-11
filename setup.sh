#!/usr/bin/env bash
# GPU environment helper (e.g. Ubuntu + CUDA). Adjust PyTorch index for your CUDA version.
set -euo pipefail

apt-get update -q && apt-get install -y ffmpeg -q
pip install torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124 -q
pip install -r requirements.txt -q
pip install git+https://github.com/facebookresearch/tribev2.git -q
echo "✓ Dependencies ready — ensure HF_TOKEN is set for Llama TRIBE dependencies."
