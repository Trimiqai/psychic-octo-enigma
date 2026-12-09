# Termux ARM64 Prebuilt Dependency Bundle

This directory is an offline dependency-only bundle for the existing
`ai-video-enhancer` application. It does not modify application code or
Termux package state.

## Status

**NOT VERIFIED as Termux-ready.** The environment used to create this bundle
was Linux x86_64 with Python 3.14.2. No Android ARM64/Termux runtime or
packaged x2plus model weights were available.

## Included wheel status

Universal wheels are in `wheels/`. They must be installed only with a local
offline index and `--no-index --no-deps`. Pydantic 1.10.26 is included as the
upstream `py3-none-any` wheel; its Python 3.14.2 Linux import and basic model
construction were verified.

## BasicSR and Real-ESRGAN

`vendor/basicsr/` contains exact upstream files for the inference import chain,
plus minimal package initializers and an explicitly marked inference-only
`arch_util.py` subset. DCN/DCNv2 is not vendored and is not required by
RRDBNet x2plus inference.

`vendor/realesrgan/` contains the exact upstream `realesrgan/utils.py` and a
minimal package initializer. It preserves `RealESRGANer` model loading and
tile/enhance behavior for a local model path.

## HTTPcore Python 3.14 compatibility

The original `httpcore==1.0.7` wheel remains unchanged in `wheels/`. The
matching pure-Python package sources are also vendored under `vendor/httpcore/`
so the bundle vendor path takes precedence. Only the upstream Python 3.14 fix
from [HTTPcore PR #1005](https://github.com/encode/httpcore/pull/1005) is
applied: `SOCKET_OPTION` is excluded from the `__module__` metadata assignment.
The public export remains available. This override was tested with HTTPX
0.28.1 on Linux x86_64/Python 3.14.2; Android ARM64/Termux remains unverified.

## PyYAML

PyYAML 6.0.2 was not available as a binary distribution through the configured
package index. `vendor/yaml/` contains the exact upstream pure-Python package
from the 6.0.2 source archive. No extension was compiled and no version change
was made.

## Protected packages

Do not bundle or replace torch, torchvision, NumPy, SciPy, Pillow,
opencv-python, psutil, or typing-extensions. The bundle has no installer and
does not access a package index.
