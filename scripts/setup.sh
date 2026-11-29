#!/usr/bin/env bash
set -euo pipefail

echo "=== AI Video Factory: Environment Setup ==="

# 1. System packages (espeak-ng for Kokoro-82M phonemizer, ffmpeg for media processing)
if command -v apt-get >/dev/null 2>&1; then
    echo "[1/4] Installing system dependencies (ffmpeg, espeak-ng, libsndfile1)..."
    sudo apt-get update -qq || apt-get update -qq
    sudo apt-get install -y -qq ffmpeg espeak-ng libsndfile1 || apt-get install -y -qq ffmpeg espeak-ng libsndfile1
else
    echo "[1/4] apt-get not found; assuming ffmpeg and espeak-ng are pre-installed."
fi

# 2. Verify NVIDIA GPU & Driver (if present)
echo "[2/4] Checking GPU & NVIDIA driver..."
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
    echo "WARNING: nvidia-smi not found. Running in CPU-only mode."
fi

# 3. Install Python dependencies
echo "[3/4] Installing Python dependencies from requirements.txt..."
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
python3 -m pip install --no-cache-dir --disable-pip-version-check -r "$REPO_ROOT/requirements.txt"
# Remove incompatible pre-installed bitsandbytes if present (triggers triton.ops error with Triton 3.x)
python3 -m pip uninstall -y -q bitsandbytes >/dev/null 2>&1 || true

# On Python >=3.13 (e.g. Kaggle), kokoro==0.9.2 requires <3.13, so install it in an isolated Python 3.11 venv via uv.
if ! python3 -c "import kokoro" >/dev/null 2>&1; then
    echo "[3b/4] Installing Kokoro-82M in Python 3.11 venv (/tmp/kokoro_venv)..."
    python3 -m pip install -q --no-cache-dir uv
    uv venv --seed --clear --python 3.11 /tmp/kokoro_venv
    uv pip install --python /tmp/kokoro_venv/bin/python kokoro==0.9.2 soundfile==0.13.0 numpy==1.26.4
    /tmp/kokoro_venv/bin/python -m spacy download en_core_web_sm -q
fi

# 4. Verify PyTorch CUDA, key packages, and FFmpeg
echo "[4/4] Verifying PyTorch CUDA, Kokoro, Diffusers, and FFmpeg..."
python3 - << 'EOF'
import shutil
import torch
import soundfile
import diffusers
from diffusers import StableDiffusionPipeline
import transformers
import googleapiclient

print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {props.name} ({props.total_memory / (1024**3):.2f} GB VRAM)")
print(f"FFmpeg path: {shutil.which('ffmpeg')}")
print(f"FFprobe path: {shutil.which('ffprobe')}")
EOF
if python3 -c "import kokoro" >/dev/null 2>&1; then
    echo "Kokoro: available in primary Python"
else
    /tmp/kokoro_venv/bin/python -c "import kokoro, soundfile, spacy; spacy.load('en_core_web_sm'); print('Kokoro + spaCy: available in /tmp/kokoro_venv')"
fi

echo "=== Setup complete ==="
