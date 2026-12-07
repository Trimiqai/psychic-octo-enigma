#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ "${PREFIX:-}" != "/data/data/com.termux/files/usr" ]] ||
   [[ -z "${ANDROID_ROOT:-}${ANDROID_DATA:-}" ]] ||
   [[ "$(uname -m)" != "aarch64" ]]; then
    echo "Error: install this dependency set on Android ARM64 inside Termux." >&2
    exit 1
fi

export DEVICE=cpu
export TERMUX_ARM64=1
export CC=clang
export CXX=clang++

pkg update
pkg install -y x11-repo=8.4-1
pkg update
pkg install -y \
    python=3.14.10-2 \
    python-pip=26.3-1 \
    python-torch=2.15.0 \
    python-torchvision=0.29.2-1 \
    python-numpy=2.5.5 \
    python-scipy=1.18.1-1 \
    python-pillow=13.0.0 \
    python-psutil=7.2.2-2 \
    ffmpeg=9.1-3 \
    python-opencv-python=95 \
    clang=21.1.8-3 \
    git=2.56.1-1 \
    make=4.4.1-1

python3 -m pip install --no-deps --no-build-isolation \
    --no-binary=:all: -r requirements-termux-build.txt
python3 -m pip install --no-deps --no-build-isolation \
    --no-binary=basicsr,realesrgan,pydantic,pyyaml \
    -r requirements-termux-pip.txt

if ! python3 runtime/termux_preflight.py; then
    echo "Error: dependency preflight failed; application was not started." >&2
    exit 1
fi

python3 -c 'from ai.realesrgan_engine import RealESRGANEngine; engine = RealESRGANEngine(); engine.load(); assert engine.device == "cpu"; assert engine.model_loaded and engine.model_load_verified and engine.inference_validated; print("Real-ESRGAN x2plus CPU model-load and inference probe passed on this device.")'
