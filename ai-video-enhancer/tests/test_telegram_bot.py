import asyncio

import httpx
import pytest

from runtime.telegram_bot import TelegramEnhancerBot


def test_extracts_highest_resolution_telegram_photo():
    media = TelegramEnhancerBot._get_media(
        {
            "photo": [
                {"file_id": "small", "file_size": 100},
                {"file_id": "large", "file_size": 500},
            ]
        }
    )

    assert media == ("large", "telegram-photo.jpg", "image", 500)


def test_extracts_video_document():
    media = TelegramEnhancerBot._get_media(
        {
            "document": {
                "file_id": "video-id",
                "file_name": "clip.mp4",
                "mime_type": "video/mp4",
                "file_size": 1024,
            }
        }
    )

    assert media == ("video-id", "clip.mp4", "video", 1024)


def test_bot_authentication_uses_api_without_leaking_token():
    async def verify():
        token = "123456:private_test_token"

        async def handler(request):
            assert token in str(request.url)
            return httpx.Response(200, json={"ok": True, "result": {"username": "test_bot"}})

        bot = TelegramEnhancerBot(token)
        await bot._client.aclose()
        bot._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            await bot.start()
        finally:
            await bot.close()

    asyncio.run(verify())


def test_bot_http_errors_are_sanitized():
    async def verify():
        token = "123456:private_test_token"
        bot = TelegramEnhancerBot(token)
        await bot._client.aclose()
        bot._client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _request: httpx.Response(500))
        )
        try:
            with pytest.raises(RuntimeError) as error:
                await bot._call("getMe")
            assert token not in str(error.value)
            assert error.value.__suppress_context__ is True
        finally:
            await bot.close()

    asyncio.run(verify())
