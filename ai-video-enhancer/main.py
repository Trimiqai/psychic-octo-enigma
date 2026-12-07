import asyncio
import logging
import os
import shutil
from logging.handlers import RotatingFileHandler
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from config import APP_HOST, APP_PORT, LOG_DIR, MAX_VIDEO_DURATION, ROOT, TILE_PAD, TILE_SIZE
from api import router as api_router
from runtime.device_detector import detect_device
from runtime.termux_adapter import should_prepend_linux_runtime_bundle
from runtime.telegram_bot import TelegramEnhancerBot


def configure_logging() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            RotatingFileHandler(LOG_DIR / "app.log", maxBytes=5 * 1024 * 1024, backupCount=3),
            logging.StreamHandler(),
        ],
    )


configure_logging()

PACKAGED_BIN_DIR = ROOT / "runtime_bundle" / "bin"
if (
    PACKAGED_BIN_DIR.is_dir()
    and should_prepend_linux_runtime_bundle()
):
    os.environ["PATH"] = str(PACKAGED_BIN_DIR) + os.pathsep + os.environ.get("PATH", "")

bot_instance = None
bot_task = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global bot_instance, bot_task
    from config import TELEGRAM_BOT_TOKEN

    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("Telegram Bot API token is required; run the application launcher")
    missing_tools = [name for name in ("ffmpeg", "ffprobe") if shutil.which(name) is None]
    if missing_tools:
        raise RuntimeError(
            "The packaged runtime is missing required binaries: " + ", ".join(missing_tools)
        )

    from ai.realesrgan_engine import RealESRGANEngine

    engine = RealESRGANEngine()
    engine.load()
    bot_instance = TelegramEnhancerBot(TELEGRAM_BOT_TOKEN)
    try:
        await bot_instance.start()
    except Exception:
        await bot_instance.close()
        bot_instance = None
        raise
    bot_task = asyncio.create_task(bot_instance.run())
    log = logging.getLogger(__name__)
    log.info("Application ready; selected Real-ESRGAN engine: %s", engine.device)
    try:
        yield
    finally:
        bot_task.cancel()
        with suppress(asyncio.CancelledError):
            await bot_task
        await bot_instance.close()
        bot_instance = None
        bot_task = None


app = FastAPI(title="AI Video Enhancer", version="1.0.0", lifespan=lifespan)
app.include_router(api_router)


@app.get("/health")
def health():
    ready = bot_instance is not None and bot_task is not None and not bot_task.done()
    return {"status": "ok" if ready else "starting", "ready": ready}


@app.get("/api/status")
def status():
    from ai.realesrgan_engine import RealESRGANEngine
    from runtime.capabilities import detect_capabilities
    from runtime.engine_discovery import get_discovery_snapshot
    from runtime.model_compatibility import (
        model_compatibility_for_engine,
        validate_pytorch_model,
    )
    from runtime.memory_policy import recommended_processing_policy
    from runtime.runtime_catalog import catalog_status, find_runtime_candidates

    engine = RealESRGANEngine()
    report = detect_device()
    try:
        capabilities = detect_capabilities()
        capabilities["runtime_candidates"] = find_runtime_candidates(capabilities)
        capabilities["catalog"] = catalog_status()
        capabilities["processing_policy"] = recommended_processing_policy(capabilities)
    except Exception:
        capabilities = {
            "detection_error": "Capability reporting is unavailable",
            "runtime_candidates": [],
            "catalog": catalog_status(),
            "processing_policy": {"tile_size": 128, "max_concurrency": 1, "cpu_threads": 1, "memory_constraint": "unknown"},
        }
    try:
        engine_discovery = get_discovery_snapshot()
        if engine is not None and engine.device:
            for record in engine_discovery.get("engines", []):
                if record["name"].lower().startswith("pytorch") and record["provider"].lower() == engine.device:
                    record["initialized"] = True
                    record["compatible"] = True
                    record["inference_verified"] = True
        for record in engine_discovery.get("engines", []):
            record["model_compatibility"] = model_compatibility_for_engine(
                record["name"],
                record["provider"] or "unknown",
                engine_discovery.get("architecture", "unknown"),
            )
    except Exception as exc:
        engine_discovery = {
            "architecture": "unknown",
            "operating_system": "unknown",
            "engines": [],
            "detection_error": f"{type(exc).__name__}: engine discovery unavailable",
        }
    try:
        model_verification = validate_pytorch_model(
            engine_name="PyTorch CPU",
            provider="CPU",
            architecture=capabilities.get("architecture"),
            operating_system=capabilities.get("operating_system"),
        )
    except Exception as exc:
        model_verification = {
            "model": "RealESRGAN_x2plus",
            "file_exists": False,
            "checksum_verified": False,
            "architecture_compatible": False,
            "model_loaded": False,
            "model_load_verified": False,
            "inference_validated": False,
            "error": f"{type(exc).__name__}: model verification unavailable",
        }
    if engine is not None:
        model_verification["model_loaded"] = bool(
            getattr(engine, "model_loaded", False)
        )
        model_verification["model_load_verified"] = bool(
            getattr(engine, "model_load_verified", False)
        )
        model_verification["inference_validated"] = bool(
            getattr(engine, "inference_validated", False)
        )
    device = engine.device or "not-loaded"
    try:
        import torch
        cuda_available = torch.cuda.is_available()
    except ImportError:
        cuda_available = False
    return {
        "status": "ok",
        "model": "RealESRGAN_x2plus",
        "scale": 2,
        "device": device,
        "cuda_available": cuda_available,
        "telegram_bot": "running" if bot_task and not bot_task.done() else "stopped",
        "device_report": report,
        "capabilities": capabilities,
        "engine_discovery": engine_discovery,
        "model_verification": model_verification,
        "max_video_duration": MAX_VIDEO_DURATION,
        "tile_size": TILE_SIZE,
        "tile_pad": TILE_PAD,
    }


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")


if __name__ == "__main__":
    import sys

    import uvicorn
    from runtime.bootstrap import ensure_telegram_token

    try:
        ensure_telegram_token()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
    uvicorn.run("main:app", host=APP_HOST, port=APP_PORT)
