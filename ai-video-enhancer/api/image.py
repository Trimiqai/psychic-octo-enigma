import asyncio
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from config import TEMP_DIR
from services.cleanup import cleanup_directory
from services.image_pipeline import enhance_image

router = APIRouter(tags=["image"])
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


@router.post("/api/image/enhance")
async def enhance_uploaded_image(
    image: UploadFile = File(...),
    x_session_id: str = Header(..., alias="X-Session-ID"),
):
    del x_session_id
    extension = Path(image.filename or "").suffix.lower()
    if extension not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported image format")
    work_dir = TEMP_DIR / "images" / uuid.uuid4().hex
    work_dir.mkdir(parents=True, exist_ok=False)
    input_path = work_dir / f"input{extension}"
    output_path = work_dir / f"enhanced{extension}"
    try:
        with input_path.open("wb") as target:
            while chunk := await image.read(1024 * 1024):
                target.write(chunk)
        await asyncio.to_thread(enhance_image, input_path, output_path)
    except ValueError as exc:
        cleanup_directory(work_dir)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        cleanup_directory(work_dir)
        raise
    finally:
        await image.close()
    from ai.realesrgan_engine import RealESRGANEngine

    engine = RealESRGANEngine()
    media_type = image.content_type or "application/octet-stream"
    return FileResponse(
        output_path,
        media_type=media_type,
        filename=f"enhanced{extension}",
        headers={
            "X-Compute-Engine": engine.device,
            "X-Compute-Fallback": engine.fallback_from or "",
        },
        background=BackgroundTask(cleanup_directory, work_dir),
    )
