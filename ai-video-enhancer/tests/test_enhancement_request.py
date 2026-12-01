import asyncio

import pytest
from fastapi import HTTPException

from api import enhancement


def test_invalid_tile_size_is_rejected_before_creating_job(monkeypatch):
    monkeypatch.setattr(enhancement.uploads, "get", lambda *_args: {"completed": True})
    monkeypatch.setattr(
        enhancement.jobs,
        "create",
        lambda *_args: pytest.fail("invalid request must not create a job"),
    )

    async def request():
        with pytest.raises(HTTPException) as error:
            await enhancement.enhance(
                enhancement.EnhanceRequest(upload_id="upload-id", tile_size=1),
                x_session_id="session-id",
            )
        return error.value

    error = asyncio.run(request())

    assert error.status_code == 400
