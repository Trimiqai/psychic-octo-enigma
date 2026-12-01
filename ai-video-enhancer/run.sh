#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

RUNTIME_BIN="$PWD/runtime_bundle/bin"
export LD_LIBRARY_PATH="$PWD/runtime_bundle/lib:${LD_LIBRARY_PATH:-}"
if [[ -x "$RUNTIME_BIN/ai-video-enhancer" ]]; then
    export PATH="$RUNTIME_BIN:$PATH"
    exec "$RUNTIME_BIN/ai-video-enhancer"
fi

if [[ -x "$RUNTIME_BIN/python" ]]; then
    PYTHON="$RUNTIME_BIN/python"
elif [[ -x ".venv/bin/python" ]]; then
    PYTHON=".venv/bin/python"
else
    echo "Error: no pre-packaged Python runtime is present in runtime_bundle/ or .venv/."
    echo "This launcher never installs dependencies. Use a platform-built application bundle."
    exit 1
fi

if [[ ! -x "$RUNTIME_BIN/ffmpeg" || ! -x "$RUNTIME_BIN/ffprobe" ]]; then
    echo "Error: the platform bundle must include runtime_bundle/bin/ffmpeg and ffprobe."
    exit 1
fi

export PATH="$RUNTIME_BIN:$PATH"
if ! "$PYTHON" -c "import importlib.util,sys; names=('fastapi','httpx','torch','torchvision','cv2','basicsr','realesrgan','dotenv','psutil'); sys.exit(any(importlib.util.find_spec(name) is None for name in names))"; then
    echo "Error: the Python runtime is missing required pre-packaged application dependencies."
    exit 1
fi
if ! "$PYTHON" -c "from ai.realesrgan_engine import RealESRGANEngine" >/dev/null 2>&1; then
    echo "Error: the packaged Python dependencies or native libraries cannot initialize the enhancement engine."
    exit 1
fi
if [[ ! -s "weights/RealESRGAN_x2plus.pth" || ! -s "weights/RealESRGAN_x2plus.pth.sha256" ]]; then
    echo "Error: the verified RealESRGAN_x2plus model is missing from weights/."
    exit 1
fi
exec "$PYTHON" main.py
