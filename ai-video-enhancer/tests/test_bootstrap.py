import os
import stat

import pytest

import config
import runtime.bootstrap as bootstrap


@pytest.mark.skipif(os.name == "nt", reason="POSIX mode bits are not portable to Windows")
def test_bot_token_is_saved_with_restrictive_permissions(tmp_path, monkeypatch):
    token = "123456:temporary_test_token"
    monkeypatch.setattr(bootstrap, "ROOT", tmp_path)
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.setattr(bootstrap.getpass, "getpass", lambda _prompt: token)

    assert bootstrap.ensure_telegram_token() == token

    env_file = tmp_path / ".env"
    assert "TELEGRAM_BOT_TOKEN=" + token in env_file.read_text(encoding="utf-8")
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
