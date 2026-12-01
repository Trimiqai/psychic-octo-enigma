import asyncio
import logging
import mimetypes
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from config import TELEGRAM_BOT_TOKEN, TEMP_DIR
from services.cleanup import cleanup_directory

log = logging.getLogger(__name__)
MAX_TELEGRAM_FILE_BYTES = 20 * 1024 * 1024
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class TelegramEnhancerBot:
    def __init__(self, token: str):
        if not token:
            raise RuntimeError("TELEGRAM_BOT_TOKEN is required to start the application")
        self._base_url = f"https://api.telegram.org/bot{token}"
        self._file_url = f"https://api.telegram.org/file/bot{token}"
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(45, connect=15))
        self._offset = 0
        self._tasks: set[asyncio.Task] = set()
        self._stopping = asyncio.Event()

    async def start(self) -> None:
        identity = await self._call("getMe")
        log.info("Telegram bot authenticated as @%s", identity.get("username", "unknown"))

    async def close(self) -> None:
        self._stopping.set()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        await self._client.aclose()

    async def run(self) -> None:
        delay = 1
        while not self._stopping.is_set():
            try:
                updates = await self._call(
                    "getUpdates",
                    {"offset": self._offset, "timeout": 30, "allowed_updates": ["message"]},
                    timeout=35,
                )
                delay = 1
                for update in updates:
                    self._offset = max(self._offset, int(update["update_id"]) + 1)
                    task = asyncio.create_task(self._handle_update(update))
                    self._tasks.add(task)
                    task.add_done_callback(self._tasks.discard)
            except asyncio.CancelledError:
                raise
            except (httpx.HTTPError, RuntimeError, ValueError):
                log.exception("Telegram polling request failed; retrying")
                await asyncio.sleep(delay)
                delay = min(delay * 2, 30)

    async def _call(
        self,
        method: str,
        data: dict[str, Any] | None = None,
        *,
        timeout: float = 45,
    ) -> Any:
        try:
            response = await self._client.post(
                f"{self._base_url}/{method}",
                json=data or {},
                timeout=timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError):
            raise RuntimeError(f"Telegram {method} request failed") from None
        if not payload.get("ok"):
            raise RuntimeError(f"Telegram {method} failed: {payload.get('description', 'unknown API error')}")
        return payload.get("result")

    async def _send_message(self, chat_id: int, text: str) -> dict[str, Any]:
        return await self._call("sendMessage", {"chat_id": chat_id, "text": text})

    async def _edit_message(self, chat_id: int, message_id: int, text: str) -> None:
        await self._call(
            "editMessageText",
            {"chat_id": chat_id, "message_id": message_id, "text": text},
        )

    async def _handle_update(self, update: dict[str, Any]) -> None:
        message = update.get("message") or {}
        chat = message.get("chat") or {}
        chat_id = chat.get("id")
        if chat_id is None:
            return
        text = message.get("text", "")
        if text.startswith(("/start", "/help")):
            await self._send_message(
                chat_id,
                "Send me an image or video and I will enhance it 2x with Real-ESRGAN. "
                "The bot accepts files up to 20 MB.",
            )
            return
        media = self._get_media(message)
        if media is None:
            await self._send_message(chat_id, "Please send a supported image or video file.")
            return
        file_id, filename, kind, file_size = media
        if file_size is not None and file_size > MAX_TELEGRAM_FILE_BYTES:
            await self._send_message(chat_id, "This file exceeds the Telegram bot download limit of 20 MB.")
            return
        await self._process_media(chat_id, file_id, filename, kind)

    @staticmethod
    def _get_media(message: dict[str, Any]) -> tuple[str, str, str, int | None] | None:
        if message.get("photo"):
            photo = message["photo"][-1]
            return photo["file_id"], "telegram-photo.jpg", "image", photo.get("file_size")
        if message.get("video"):
            video = message["video"]
            return (
                video["file_id"],
                video.get("file_name") or "telegram-video.mp4",
                "video",
                video.get("file_size"),
            )
        document = message.get("document")
        if document:
            filename = document.get("file_name") or "upload"
            extension = Path(filename).suffix.lower()
            mime = document.get("mime_type", "")
            if extension in IMAGE_EXTENSIONS or mime.startswith("image/"):
                return document["file_id"], filename, "image", document.get("file_size")
            if extension in VIDEO_EXTENSIONS or mime.startswith("video/"):
                return document["file_id"], filename, "video", document.get("file_size")
        return None

    async def _download(self, file_id: str, destination: Path) -> None:
        details = await self._call("getFile", {"file_id": file_id})
        file_path = details.get("file_path")
        if not file_path:
            raise RuntimeError("Telegram did not provide a file path")
        if details.get("file_size", 0) > MAX_TELEGRAM_FILE_BYTES:
            raise RuntimeError("The uploaded file exceeds the 20 MB bot download limit")
        total = 0
        try:
            async with self._client.stream("GET", f"{self._file_url}/{file_path}") as response:
                response.raise_for_status()
                with destination.open("wb") as target:
                    async for chunk in response.aiter_bytes(1024 * 1024):
                        total += len(chunk)
                        if total > MAX_TELEGRAM_FILE_BYTES:
                            raise RuntimeError("The uploaded file exceeds the 20 MB bot download limit")
                        target.write(chunk)
        except httpx.HTTPError:
            raise RuntimeError("Could not download the Telegram upload") from None
        if total == 0:
            raise RuntimeError("Telegram returned an empty upload")

    async def _send_result(self, chat_id: int, path: Path, caption: str) -> None:
        if path.stat().st_size > 50 * 1024 * 1024:
            raise RuntimeError("The enhanced result exceeds Telegram's 50 MB upload limit")
        endpoint = "sendVideo" if path.suffix.lower() == ".mp4" else "sendDocument"
        field = "video" if endpoint == "sendVideo" else "document"
        mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        try:
            with path.open("rb") as file:
                response = await self._client.post(
                    f"{self._base_url}/{endpoint}",
                    data={"chat_id": str(chat_id), "caption": caption},
                    files={field: (path.name, file, mime_type)},
                    timeout=120,
                )
            response.raise_for_status()
            if not response.json().get("ok"):
                raise RuntimeError("Telegram rejected the enhanced result")
        except httpx.HTTPError:
            raise RuntimeError("Could not deliver the enhanced result through Telegram") from None

    async def _process_media(self, chat_id: int, file_id: str, filename: str, kind: str) -> None:
        from api.enhancement import jobs

        work_dir = TEMP_DIR / "telegram" / uuid.uuid4().hex
        work_dir.mkdir(parents=True, exist_ok=False)
        status = None
        job_id = None
        try:
            status = await self._send_message(chat_id, "Downloading upload...")
            extension = Path(filename).suffix.lower()
            if kind == "image" and extension not in IMAGE_EXTENSIONS:
                extension = ".jpg"
            if kind == "video" and extension not in VIDEO_EXTENSIONS:
                extension = ".mp4"
            input_path = work_dir / f"input{extension}"
            await self._download(file_id, input_path)
            if kind == "image":
                from services.image_pipeline import enhance_image

                job = jobs.create(f"telegram-{uuid.uuid4().hex}", f"telegram:{chat_id}", work_dir)
                job_id = job["job_id"]
                jobs.update(job_id, status="Enhancing", stage="Loading AI model and enhancing image")
                await self._edit_message(
                    chat_id,
                    status["message_id"],
                    "Loading the AI model and enhancing image...",
                )
                await asyncio.to_thread(enhance_image, input_path, work_dir / f"enhanced{extension}")
                result_path = work_dir / f"enhanced{extension}"
                from ai.realesrgan_engine import RealESRGANEngine
                engine = RealESRGANEngine()
                caption = f"Image enhanced 2x using {engine.device.upper()}."
                jobs.update(
                    job_id,
                    status="Completed",
                    stage="Completed",
                    progress=100,
                    compute_engine=engine.device,
                    fallback=engine.fallback_from,
                    output_path=str(result_path),
                )
            else:
                if status is None:
                    raise RuntimeError("Telegram status message was not created")
                result_path, caption = await self._process_video(chat_id, input_path, work_dir, status)
            await self._send_result(chat_id, result_path, caption)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if job_id is not None:
                jobs.update(job_id, status="Failed", stage="Processing failed", error=str(exc))
            log.exception("Telegram media processing failed")
            try:
                await self._send_message(chat_id, f"Enhancement failed: {exc}")
            except (RuntimeError, httpx.HTTPError):
                log.exception("Could not send Telegram failure message")
        finally:
            cleanup_directory(work_dir)

    async def _process_video(
        self,
        chat_id: int,
        input_path: Path,
        work_dir: Path,
        status: dict[str, Any],
    ) -> tuple[Path, str]:
        from api.enhancement import jobs, semaphore
        from services.pipeline import process_video

        upload_id = f"telegram-{uuid.uuid4().hex}"
        owner = f"telegram:{chat_id}"
        job = jobs.create(upload_id, owner, work_dir)
        job_id = job["job_id"]
        jobs.update(job_id, status="Processing", stage="Starting video enhancement")
        cancel_event = threading.Event()
        started = time.monotonic()
        last_frame_at = started
        last_completed = 0
        current_stage = "Starting video enhancement"

        def stage_callback(stage: str, _force: bool) -> None:
            nonlocal current_stage
            current_stage = stage
            jobs.update(job_id, status=stage, stage=stage)

        def frame_callback(done: int, total: int) -> None:
            nonlocal last_frame_at, last_completed
            now = time.monotonic()
            elapsed = max(time.monotonic() - started, 1e-6)
            fps = done / elapsed
            current_fps = (done - last_completed) / max(now - last_frame_at, 1e-6)
            last_frame_at = now
            last_completed = done
            remaining = total - done
            jobs.update(
                job_id,
                status="Enhancing",
                stage=f"Enhancing frame {done} of {total}",
                completed_frames=done,
                total_frames=total,
                progress=int(done * 100 / total) if total else 0,
                elapsed_seconds=int(elapsed),
                average_fps=round(fps, 2),
                current_fps=round(current_fps, 2),
                remaining_seconds=int(remaining / fps) if fps else None,
            )
            from ai.realesrgan_engine import RealESRGANEngine
            engine = RealESRGANEngine()
            jobs.update(job_id, compute_engine=engine.device, fallback=engine.fallback_from)

        await semaphore.acquire()
        try:
            process_task = asyncio.create_task(
                asyncio.to_thread(
                    process_video,
                    input_path,
                    work_dir,
                    cancel_event,
                    stage_callback,
                    frame_callback,
                )
            )
            last_status = ""
            while not process_task.done():
                await asyncio.sleep(5)
                state = jobs.get(job_id)
                progress = state["progress"] if state else 0
                frames = (
                    f"\nFrames: {state['completed_frames']}/{state['total_frames']}"
                    if state and state["total_frames"]
                    else ""
                )
                eta = (
                    f"\nETA: {state['remaining_seconds']}s"
                    if state and state["remaining_seconds"] is not None
                    else ""
                )
                rate = (
                    f"\nAverage: {state['average_fps']:.2f} FPS"
                    if state and state["average_fps"] is not None
                    else ""
                )
                update_text = f"{current_stage} ({progress}%){frames}{rate}{eta}"
                if update_text != last_status:
                    try:
                        await self._edit_message(chat_id, status["message_id"], update_text)
                        last_status = update_text
                    except RuntimeError as exc:
                        log.warning("Could not update Telegram processing status: %s", exc)
            output, result = await process_task
        except Exception as exc:
            jobs.update(job_id, status="Failed", stage="Processing failed", error=str(exc))
            raise
        finally:
            semaphore.release()
        jobs.update(
            job_id,
            status="Completed",
            stage="Completed",
            progress=100,
            result=result,
            output_path=str(output),
        )
        from ai.realesrgan_engine import RealESRGANEngine
        engine = RealESRGANEngine()
        return output, f"Video enhanced 2x using {engine.device.upper()}."
