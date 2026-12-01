@echo off
setlocal
cd /d "%~dp0"
set "RUNTIME_BIN=%CD%\runtime_bundle\bin"
if exist "%RUNTIME_BIN%\ai-video-enhancer.exe" (
  set "PATH=%RUNTIME_BIN%;%PATH%"
  "%RUNTIME_BIN%\ai-video-enhancer.exe"
  exit /b %errorlevel%
)
if not exist "%RUNTIME_BIN%\ffmpeg.exe" (
  echo Error: platform bundle must include runtime_bundle\bin\ffmpeg.exe and ffprobe.exe.
  exit /b 1
)
if not exist "%RUNTIME_BIN%\ffprobe.exe" (
  echo Error: platform bundle must include runtime_bundle\bin\ffmpeg.exe and ffprobe.exe.
  exit /b 1
)
set "PATH=%RUNTIME_BIN%;%PATH%"
if exist "%RUNTIME_BIN%\python.exe" (
  set "PYTHON=%RUNTIME_BIN%\python.exe"
) else if exist ".venv\Scripts\python.exe" (
  set "PYTHON=.venv\Scripts\python.exe"
) else (
  echo Error: no pre-packaged Python runtime is present.
  exit /b 1
)
"%PYTHON%" -c "import importlib.util,sys; names=('fastapi','httpx','torch','torchvision','cv2','basicsr','realesrgan','dotenv','psutil'); sys.exit(any(importlib.util.find_spec(name) is None for name in names))" >nul 2>nul
if errorlevel 1 (
  echo Error: the Python runtime is missing required pre-packaged application dependencies.
  exit /b 1
)
"%PYTHON%" -c "from ai.realesrgan_engine import RealESRGANEngine" >nul 2>nul
if errorlevel 1 (
  echo Error: the packaged Python dependencies or native libraries cannot initialize the enhancement engine.
  exit /b 1
)
if not exist "weights\RealESRGAN_x2plus.pth" (
  echo Error: the verified RealESRGAN_x2plus model is missing from weights.
  exit /b 1
)
if not exist "weights\RealESRGAN_x2plus.pth.sha256" (
  echo Error: the verified RealESRGAN_x2plus model checksum is missing from weights.
  exit /b 1
)
"%PYTHON%" main.py
