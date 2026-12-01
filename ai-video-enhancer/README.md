# AI Image and Video Enhancer

The existing FastAPI/Real-ESRGAN video pipeline is preserved. The app now also
has a web image endpoint and a Telegram polling bot. Both use the same
Real-ESRGAN model; videos continue through FFmpeg with audio restoration.

## Prepared runtime and supported platform

This workspace now contains a prepared **Linux x86_64 CPU** release at
`dist/linux-x86_64-cpu/ai-video-enhancer-linux-x86_64-cpu.tar.gz`. It bundles
CPython 3.12.3, pinned Python dependencies, CPU-only PyTorch 2.5.1, the
Real-ESRGAN model and checksum, and FFmpeg/FFprobe 7.0.2. The archive is a
local release artifact and is excluded from Git because of its size.
The installed dependency versions are listed in
`runtime_bundle/BUNDLE-PACKAGES.txt`; Python and model license texts are
included in `runtime_bundle/licenses/`.

The bundle is specifically for x86_64 Linux with glibc. It is not a Windows,
macOS, Android/Termux, CUDA, MPS, or DirectML bundle. Those targets require
native builds and hardware/runtime validation; this release makes no support
claim for them. It does not install drivers or use the host's Python/pip.

FFmpeg is a GPLv3 static build. Its license and upstream build notice are in
`runtime_bundle/licenses/`. Review the corresponding-source obligations and
provide the matching source materials before redistributing this bundle.

## Launch

Extract the Linux x86_64 CPU archive, enter its `ai-video-enhancer` directory,
and run:

```bash
./start.sh
```

On first startup, enter the Telegram Bot API token at the hidden prompt. It is
stored in `.env` with restrictive file permissions and is not returned by the
API or logged. The launcher performs offline runtime, native-library, binary,
and model preflights; it never installs packages. With a valid token and
network access to Telegram, startup verifies the model and engine before
starting the bot and web app. The web UI is at `http://127.0.0.1:8000`.

## Implemented inference paths and limitations

- This prepared release contains CPU-only PyTorch and uses CPU inference.
- CUDA, Apple MPS, Windows DirectML, Android/Termux, and ONNX are not part of
  this bundle and have not been validated as release targets.

The source code's other device-selection branches do not imply that this
CPU-only bundle includes or supports those accelerator runtimes.

## Telegram and web features

The Telegram bot supports `/start`, image uploads, video uploads, processing
status, video frame progress/ETA, and result delivery. Telegram cloud Bot API
limits this integration to 20 MB downloads and 50 MB result uploads. Processing
jobs use the same job manager and video pipeline as the web app.

The web app supports image enhancement at `POST /api/image/enhance` and its
existing chunked video upload/enhancement workflow. The video progress/ETA is
computed from processed frames and elapsed time.

Other API routes:

- `GET /health`
- `GET /api/status`
- `POST /api/upload/init`, `/api/upload/chunk`, `/api/upload/complete`
- `GET /api/upload/{upload_id}/status`
- `POST /api/enhance`
- `GET /api/jobs/{job_id}`, `/api/jobs/{job_id}/result`
- `POST /api/jobs/{job_id}/cancel`
- `GET /api/download/{job_id}`

## Current validation

- **PASS:** 10 automated tests under the bundled Python runtime (including CPU
  fallback, Telegram API handling,
  model verification, and secure local token storage).
- **PASS:** the bundled Python runtime imports the application and native
  dependencies; CPU Real-ESRGAN produced a verified 2x image from the bundled
  model.
- **PASS:** the packaged FastAPI image endpoint returned an enhanced 2x image
  and identified the CPU engine.
- **PASS:** the bundled FFmpeg and CPU pipeline enhanced a 3-frame video,
  preserved audio, and reported all frame completions.
- **PASS:** launcher preflight and packaged assets were verified locally; no
  dependency installation is performed at launch.
- **NOT TESTED:** a real Telegram bot token/API session and end-to-end Telegram
  upload/delivery. A valid token was not available in the secure environment.
- **NOT TESTED:** Windows, macOS, Android/Termux, CUDA, MPS, or DirectML bundles
  and hardware inference.
- **NOT TESTED:** end-to-end application startup with a real Telegram token.

The prepared artifact is limited to the Linux x86_64 CPU target; it is not a
cross-platform release.
