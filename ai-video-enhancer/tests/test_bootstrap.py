import os
import stat

import pytest

import config
import runtime.bootstrap as bootstrap


def test_bot_token_prompt_handles_unavailable_stdin(tmp_path, monkeypatch):
    monkeypatch.setattr(bootstrap, "ROOT", tmp_path)
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)

    def unavailable_input(_prompt):
        raise EOFError

    monkeypatch.setattr(bootstrap.getpass, "getpass", unavailable_input)

    with pytest.raises(RuntimeError, match="Set TELEGRAM_BOT_TOKEN") as error:
        bootstrap.ensure_telegram_token()

    assert "interactive terminal" in str(error.value)


def test_empty_bot_token_prompt_is_actionable(tmp_path, monkeypatch):
    monkeypatch.setattr(bootstrap, "ROOT", tmp_path)
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "")
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.setattr(bootstrap.getpass, "getpass", lambda _prompt: "  ")

    with pytest.raises(RuntimeError, match="Set TELEGRAM_BOT_TOKEN") as error:
        bootstrap.ensure_telegram_token()

    assert "enter a valid token" in str(error.value)


def test_bot_token_environment_variable_skips_prompt(tmp_path, monkeypatch, capsys):
    token = "123456:temporary_environment_test_token"
    monkeypatch.setattr(bootstrap, "ROOT", tmp_path)
    monkeypatch.setattr(config, "TELEGRAM_BOT_TOKEN", "")
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", token)
    monkeypatch.setattr(
        bootstrap.getpass,
        "getpass",
        lambda _prompt: pytest.fail("environment token should skip the prompt"),
    )

    assert bootstrap.ensure_telegram_token() == token
    captured = capsys.readouterr()
    assert token not in captured.out
    assert token not in captured.err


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
