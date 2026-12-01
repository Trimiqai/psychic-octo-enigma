import getpass
import os
import re
import tempfile
from pathlib import Path

from config import ROOT

TOKEN_PATTERN = re.compile(r"^\d+:[A-Za-z0-9_-]+$")


def ensure_telegram_token() -> str:
    import config

    token = os.environ.get("TELEGRAM_BOT_TOKEN", config.TELEGRAM_BOT_TOKEN).strip()
    if not token:
        token = getpass.getpass("Telegram Bot API token (input hidden): ").strip()
    if not TOKEN_PATTERN.fullmatch(token):
        raise RuntimeError("A valid Telegram Bot API token is required")

    env_path = ROOT / ".env"
    if env_path.is_symlink():
        raise RuntimeError("Refusing to store the Telegram token through a symbolic link")
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    updated = False
    for index, line in enumerate(lines):
        if line.startswith("TELEGRAM_BOT_TOKEN="):
            lines[index] = f"TELEGRAM_BOT_TOKEN={token}"
            updated = True
            break
    if not updated:
        lines.append(f"TELEGRAM_BOT_TOKEN={token}")

    fd, temporary_name = tempfile.mkstemp(prefix=".env-", dir=ROOT, text=True)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as target:
            target.write("\n".join(lines) + "\n")
        os.chmod(temporary_path, 0o600)
        os.replace(temporary_path, env_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    os.environ["TELEGRAM_BOT_TOKEN"] = token
    config.TELEGRAM_BOT_TOKEN = token
    return token
