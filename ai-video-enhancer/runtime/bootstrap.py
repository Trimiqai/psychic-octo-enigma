import getpass
import os
import re
import tempfile
from pathlib import Path

from config import ROOT

TOKEN_PATTERN = re.compile(r"^\d+:[A-Za-z0-9_-]+$")
TOKEN_REQUIRED_MESSAGE = (
    "Telegram Bot API token is required. Set TELEGRAM_BOT_TOKEN or rerun "
    "from an interactive terminal."
)
TOKEN_INVALID_MESSAGE = (
    "A valid Telegram Bot API token is required. Set TELEGRAM_BOT_TOKEN or "
    "enter a valid token at the prompt."
)


def ensure_telegram_token() -> str:
    import config

    token = os.environ.get("TELEGRAM_BOT_TOKEN", config.TELEGRAM_BOT_TOKEN).strip()
    if not token:
        try:
            token = getpass.getpass("Telegram Bot API token (input hidden): ").strip()
        except EOFError:
            raise RuntimeError(TOKEN_REQUIRED_MESSAGE) from None
    if not TOKEN_PATTERN.fullmatch(token):
        raise RuntimeError(TOKEN_INVALID_MESSAGE)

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
