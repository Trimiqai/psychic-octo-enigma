# Termux ARM64 Compatibility Report

## Honest status

- **Wheel collection:** PARTIALLY VERIFIED
- **Python 3.14.2 Linux isolated imports:** VERIFIED for the three required imports
- **Python 3.14.10 Termux:** NOT VERIFIED
- **Android ARM64:** NOT VERIFIED
- **BasicSR RRDBNet vendor import:** VERIFIED on isolated Linux x86_64
- **RealESRGANer vendor import:** VERIFIED on isolated Linux x86_64
- **Vendored HTTPcore 1.0.7 + HTTPX 0.28.1:** VERIFIED on isolated Linux x86_64/Python 3.14.2, including local HTTP 200 request
- **Real model loading/inference:** BLOCKED; no packaged x2plus `.pth` available

## Import isolation and tests

The stage-2 test environment was a new Python 3.14.2 venv at
`/tmp/termux-stage2-isolated`, created without `--system-site-packages`.
Tests were run from `/tmp` with `python -I`, no `PYTHONPATH`/`PYTHONHOME`,
and the test itself prepended only this bundle's `vendor/`. Each imported
BasicSR, Real-ESRGAN, and YAML module's resolved `__file__` was asserted to
be under that vendor directory.

Command:

```sh
cd /tmp
unset PYTHONPATH PYTHONHOME
/tmp/termux-stage2-isolated/bin/python -I -B -m pytest -s -q \
  /workspaces/psychic-octo-enigma/ai-video-enhancer/termux-arm64-prebuilt/tests/test_imports.py \
  /workspaces/psychic-octo-enigma/ai-video-enhancer/termux-arm64-prebuilt/tests/test_dependencies.py \
  /workspaces/psychic-octo-enigma/ai-video-enhancer/termux-arm64-prebuilt/tests/test_rrdbnet.py
```

Result: **5 passed**. Required imports resolved from:

- `vendor/basicsr/archs/rrdbnet_arch.py` (`RRDBNet`)
- `vendor/realesrgan/utils.py` (`RealESRGANer`)
- `vendor/yaml/__init__.py` (`yaml`, version 6.0.2)

The previous four-test run counted two weak wheel-metadata/checksum tests, one
import test, and one RRDBNet construction test. Its import test added the
vendor path but did not assert each imported `__file__`; its checksum test
computed a digest without comparing it to the recorded digest. It did not
perform Real-ESRGAN inference or load model weights. The stage-2 tests now
assert vendor origins, wheel hashes and pinned metadata.

## Pydantic

PyPI publishes the exact pinned `pydantic-1.10.26-py3-none-any.whl`, SHA256
`c43ad70dc3ce7787543d563792426a16fd7895e14be4b194b5665e36459dd917`.
The earlier audit selected the platform-specific cp314 Linux wheel and missed
the universal wheel. The included pure-Python wheel was imported on Linux
Python 3.14.2 and a simple `BaseModel` plus FastAPI import passed. This does
not replace an Android Termux runtime check.

## HTTPcore

The original HTTPcore 1.0.7 wheel remains unchanged. Its exact source package
was extracted under `vendor/httpcore/`, and only the export metadata loop in
`__init__.py` was modified using the official [PR #1005](https://github.com/encode/httpcore/pull/1005)
fix. This skips assigning `__module__` to `SOCKET_OPTION`; the name remains
exported in `__all__` and accessible.

An isolated Linux x86_64/Python 3.14.2 test confirmed:

- `httpcore.__version__ == "1.0.7"` and its package/modules resolve from
  `vendor/httpcore/`.
- Every `httpcore.__all__` export, including `SOCKET_OPTION`, is present.
- HTTPX 0.28.1 imports from the isolated venv and completes a local HTTP
  request returning status 200.
- The original wheel SHA256 remains
  `a3fff8f43dc260d5bd363d9f9cf1830fa3a458b332856f34282de498ed420edd`.

This validates the Linux/Python 3.14.2 bundle overlay only. It does not verify
Android ARM64/Termux Python 3.14.10.

The stage-3 HTTPcore test was run in a fresh isolated venv at
`/tmp/termux-stage2-isolated`, from `/tmp`, with `python -I -B`, no
`PYTHONPATH`/`PYTHONHOME`, bundle `vendor/` explicitly inserted by the test,
and third-party packages installed into that venv from bundle wheels plus
binary-only Linux test artifacts.

```sh
cd /tmp
unset PYTHONPATH PYTHONHOME
/tmp/termux-stage2-isolated/bin/python -I -B -m pytest -s -q \
  /workspaces/psychic-octo-enigma/ai-video-enhancer/termux-arm64-prebuilt/tests/test_httpcore_compat.py \
  /workspaces/psychic-octo-enigma/ai-video-enhancer/termux-arm64-prebuilt/tests/test_dependencies.py \
  /workspaces/psychic-octo-enigma/ai-video-enhancer/termux-arm64-prebuilt/tests/test_imports.py \
  /workspaces/psychic-octo-enigma/ai-video-enhancer/termux-arm64-prebuilt/tests/test_rrdbnet.py
```

Result: **6 passed**. The test output reports the resolved HTTPcore/HTTPX
paths and local HTTP request status. The HTTPcore wheel hash is also asserted
against its original SHA256 in the test.

## PyYAML

PyYAML 6.0.2 was not returned by the configured package index. The exact
upstream pure-Python package was copied from the 6.0.2 source archive. Native
extension use was not added. Android Termux import/runtime verification is
still required.

## BasicSR

`rrdbnet_arch.py` and `registry.py` are copied exactly from BasicSR 1.4.2.
The `arch_util.py` vendored file is a compatibility subset containing only
`default_init_weights`, `make_layer`, and `pixel_unshuffle`. DCNv2 and native
DCN operations are not needed by the normal x2plus RRDBNet path. Its
BatchNorm initialization preserves upstream bias-fill behavior.

## Real-ESRGAN

`realesrgan/utils.py` is copied exactly from Real-ESRGAN 0.3.0. The existing
application uses a local model path, `scale=2`, tile size, and CPU device. No
dummy inference implementation is included.

## Remaining blockers

1. Actual Android ARM64/Termux environment unavailable.
2. Target Termux Python 3.14.10 unavailable; local Python is 3.14.2.
3. Genuine RealESRGAN_x2plus weights unavailable.
4. PyYAML 6.0.2 binary artifact unavailable; pure-Python source only.
