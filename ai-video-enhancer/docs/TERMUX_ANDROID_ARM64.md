# Termux Android ARM64 CPU runtime

This is a separate, CPU-only Termux path. It does not reuse or modify the
Linux x86_64 release bundle. Android installation and inference are not
verified; repository metadata and Linux tests are not device validation.

## Verified Termux package routes

The package names and exact versions below were checked against the official
Termux AArch64 apt indexes on 2026-12-07:

- Main: `https://packages.termux.dev/apt/termux-main`, suite `stable`,
  component `main`, architecture `aarch64`.
- X11: `https://packages.termux.dev/apt/termux-x11`, suite `x11`,
  component `main`, architecture `aarch64`.

The current indexes contain these binary package records: `python=3.14.10-2`,
`python-pip=26.3-1`, `python-torch=2.15.0`, `python-torchvision=0.29.2-1`,
`python-numpy=2.5.5`, `python-scipy=1.18.1-1`, `python-pillow=13.0.0`,
`python-psutil=7.2.2-2`, `ffmpeg=9.1-3`, `x11-repo=8.4-1`,
`python-opencv-python=95`, `clang=21.1.8-3`, `git=2.56.1-1`, and
`make=4.4.1-1`. OpenCV is in X11 and requires enabling that repository. The
SciPy recipe disallows on-device builds, but its AArch64 binary is in the
official package index. These are repository records, not successful
installation on a device; exact pins may stop working if a live repository
removes an older version.

## Installation order

On Android ARM64 inside Termux, run:

```sh
./install-termux-deps.sh
```

The installer checks Android/Termux/AArch64 before changing packages, updates
the Termux package indexes, enables only `x11-repo` for OpenCV, installs the
exact package versions above, installs the pinned build/runtime Python sets,
runs dependency preflight, then loads the genuine x2plus checkpoint and runs
the production CPU inference probe. It stops on the first failure.

The dependency lists are:

- [`requirements-termux-build.txt`](../requirements-termux-build.txt):
  pinned setuptools, wheel and Cython source-build tools.
- [`requirements-termux-pip.txt`](../requirements-termux-pip.txt): pinned
  application/runtime package closure. The installer uses `--no-deps`,
  disables build isolation, and forces BasicSR, Real-ESRGAN, Pydantic and
  PyYAML to install from source where possible. Termux may use Python universal
  artifacts for pure-Python packages; Linux wheels are not downloaded or
  treated as Android-compatible.
- [`requirements-termux-arm64.txt`](../requirements-termux-arm64.txt):
  OS package pins, method and verification limitations.

Do not install PyTorch, Torchvision, NumPy, SciPy, Pillow or OpenCV with pip:
they are supplied by Termux `pkg`. `--no-deps` deliberately avoids upstream
training and face-restoration packages not imported by this application's
Real-ESRGAN inference path. That import-path exclusion was exercised on Linux
only. Python 3.14 and native source builds still require device validation.

## Dependency verification matrix

`PARTIALLY VERIFIED` means an official AArch64 repository binary exists, but
actual installation and runtime compatibility on Termux hardware remain
untested. `UNVERIFIED` means a pinned source/universal Python package is
specified, but Termux installation/runtime compatibility is not demonstrated.

| Dependency | Installation method | ARM64 availability | Python 3.14 compatibility | Status |
|---|---|---|---|---|
| Python 3.14.10, pip 26.3 | Termux `pkg` exact pins | Main AArch64/all-architecture package records | Repository package targets this interpreter; application compatibility not tested | PARTIALLY VERIFIED |
| PyTorch 2.15.0, Torchvision 0.29.2 | Termux `pkg` exact pins | Main/X11 AArch64 package records | Termux recipe builds Torchvision against Termux Torch; target-device import/inference not tested | PARTIALLY VERIFIED |
| NumPy 2.5.5, SciPy 1.18.1, Pillow 13.0.0 | Termux `pkg` exact pins | Main AArch64 package records; SciPy cross-built | Built for Termux's Python package; combined application runtime not tested | PARTIALLY VERIFIED |
| OpenCV Python bindings | Enable `x11-repo`; `pkg` exact pin `python-opencv-python=95` | X11 AArch64 package record | Target-device module import not tested | PARTIALLY VERIFIED |
| FFmpeg 9.1 / FFprobe | Termux `pkg` exact pin `ffmpeg=9.1-3` | Main AArch64 package provides both executables | Not Python packages | PARTIALLY VERIFIED |
| FastAPI 0.115.6, Starlette 0.41.3, Pydantic 1.10.26 | Pinned PyPI set; Pydantic v1; no pydantic-core | Universal/source route specified; no Android installation run | Pydantic 1.10.26 metadata includes Python 3.14, but FastAPI/Pydantic runtime on Termux is untested | UNVERIFIED |
| Uvicorn 0.34.0, Click 8.1.8, h11 0.14.0 | Pinned PyPI set; no optional `standard` extras | Universal/source artifacts, not Linux wheels | Termux runtime not tested | UNVERIFIED |
| Multipart 0.0.20, dotenv 1.0.1, HTTPX and pinned HTTPcore/AnyIO closure | Pinned PyPI set | Python source/universal route specified; install not run | Termux runtime not tested | UNVERIFIED |
| HTTPX 0.28.1, httpcore, AnyIO, certifi, idna and sniffio | Pinned PyPI set; see requirements-termux-pip.txt | Python source/universal route specified; install not run | Termux runtime not tested | UNVERIFIED |
| BasicSR 1.4.2, Real-ESRGAN 0.3.0, PyYAML, Requests, tqdm, Cython | Pinned PyPI source build; upstream dependencies not auto-installed | `pkg` supplies numerical core; source build uses Termux clang; no Android build run | Python 3.14 imports/build/inference remain untested | UNVERIFIED |
| `scikit-image`, lmdb, Numba, llvmlite, facexlib, GFPGAN, TensorBoard | Excluded from this app's inference install; retained as optional upstream features | Not required by the tested production import path on Linux | Android-specific import behavior not tested | NOT REQUIRED for this application path |

Important dependency evidence:

- FastAPI 0.115.6 supports its Pydantic v1 compatibility path. This set pins
  Pydantic 1.10.26 (whose release metadata includes Python 3.14) and therefore
  does not install Pydantic 2's native `pydantic-core`. The actual Termux
  FastAPI/Pydantic runtime remains untested.
- Uvicorn 0.34.0 requires Click and h11. HTTPX 0.28.1 requires AnyIO,
  certifi, httpcore 1.x and idna; httpcore also requires h11 and AnyIO.
- Upstream Real-ESRGAN/BasicSR metadata declares training and face-restoration
  extras. This application imports `RealESRGANer` and `RRDBNet`, not GFPGAN,
  facexlib, training datasets, LMDB backends or TensorBoard. On the available
  Linux runtime, the production engine import succeeded while each of
  scikit-image, lmdb, numba, facexlib, GFPGAN, TensorBoard, grpc and filterpy
  was individually blocked. The Termux installer therefore uses `--no-deps`
  and preflight checks the actual required import closure. This is Linux
  import-path evidence, not proof that Android behaves identically.
- BasicSR's package initializer imports SciPy, YAML, Requests and tqdm; these
  are included as runtime dependencies. Cython is included only for
  BasicSR's setup requirement. The installer uses pinned versions and
  source-build tools; a successful Termux build remains unverified.
- Numba 0.68.1 metadata permits NumPy 2.5.5 and llvmlite 0.50.0, correcting
  the broader earlier claim of a necessary NumPy conflict. These are not
  installed because the app's production import path does not require Numba.
- The complete runtime import-name mapping, exact expected versions,
  mandatory/optional status and installation route are in
  `TERMUX_PYTHON_DEPENDENCIES` in `runtime/termux_adapter.py`; preflight
  performs actual imports and rejects version mismatches. `psutil` remains
  optional because resource detection falls back to proc/sysconf.
  FFmpeg and FFprobe are checked as executables with their pinned `pkg`
  route. No manylinux or musllinux wheel is considered Android-compatible.
- BasicSR 1.4.2 imports
  `torchvision.transforms.functional_tensor.rgb_to_grayscale`, which is not
  present in the Torchvision 0.29.2 module layout. The existing Linux shim is
  not proof that the Termux combination imports or runs.

Status values distinguish metadata from device testing. No Python stack
package has been installed or tested on an Android device during this stage.
Python 3.14 support is demonstrated only as the version targeted by current
Termux package recipes, not as successful app/model execution.

## Preflight and genuine CPU validation

After installation, run the preflight directly with:

```sh
cd /path/to/psychic-octo-enigma/ai-video-enhancer
DEVICE=cpu python3 runtime/termux_preflight.py
```

The preflight imports the existing `ai.realesrgan_engine` production module
before BasicSR/Real-ESRGAN checks, invoking the original compatibility shim
without starting the API or Telegram. It imports the pinned runtime closure,
reports missing packages separately from broken native imports, checks exact
versions, Python 3.14.10, CPU tensor allocation, model checksum and RRDBNet
architecture, and requires FFmpeg/FFprobe. `psutil` remains optional. It
rejects non-Android/non-Termux/non-AArch64 hosts and non-CPU `DEVICE` settings.
`find_spec` alone is not treated as proof that an import works.

The preflight and launcher use the existing `runtime.memory_policy` policy.
`start-termux.sh` reads one preflight result and exports the selected
`TILE_SIZE`, `CPU_THREADS` and `MAX_CONCURRENT_JOBS` before `main.py` imports
configuration. The production engine also reapplies a fresh Termux-only
memory/thread/tile cap at model load and per image. The Termux marker is
validated against Android, Termux and ARM64 before those settings are used;
Linux behavior is unchanged.

Only after preflight passes, run the real model-load/startup-inference probe:

```sh
DEVICE=cpu TERMUX_ARM64=1 python3 -c \
  'from ai.realesrgan_engine import RealESRGANEngine; engine = RealESRGANEngine(); engine.load(); print({"device": engine.device, "model_loaded": engine.model_loaded, "model_load_verified": engine.model_load_verified, "inference_validated": engine.inference_validated})'
```

The installer runs this production engine probe after preflight. It loads the
packaged checkpoint and runs a small CPU inference. A successful preflight or
Linux test is not a successful Android model-load/inference result. This
implementation session did not run the installer or probe on Android.

## Launch and limitations

```sh
./start-termux.sh
```

The launcher forces `DEVICE=cpu`; CUDA, MPS, DirectML, Vulkan, NNAPI, QNN and
ExecuTorch are unsupported by this path. Android memory limits, LMKD behavior,
storage pressure, source builds, model loading, image/video enhancement, audio
restoration and cleanup remain device-validation items. The installer and
inference probe have not been run on an Android device during this
implementation.
