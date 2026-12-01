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
if PACKAGED_BIN_DIR.is_dir():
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

    engine = RealESRGANEngine()
    report = detect_device()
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
        "max_video_duration": MAX_VIDEO_DURATION,
        "tile_size": TILE_SIZE,
        "tile_pad": TILE_PAD,
    }


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    from runtime.bootstrap import ensure_telegram_token

    ensure_telegram_token()
    uvicorn.run("main:app", host=APP_HOST, port=APP_PORT)
