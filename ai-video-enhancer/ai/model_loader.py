import hashlib
import logging
from pathlib import Path

from config import WEIGHTS_DIR

log = logging.getLogger(__name__)

WEIGHTS_PATH = WEIGHTS_DIR / "RealESRGAN_x2plus.pth"
CHECKSUM_PATH = WEIGHTS_DIR / "RealESRGAN_x2plus.pth.sha256"
MODEL_SHA256 = "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb"


def load_packaged_weights() -> Path:
    if not WEIGHTS_PATH.is_file():
        raise RuntimeError(
            "Packaged RealESRGAN_x2plus weights are missing. "
            "This runtime bundle is incomplete; startup will not download models."
        )
    if WEIGHTS_PATH.stat().st_size <= 1_000_000 or not CHECKSUM_PATH.is_file():
        raise RuntimeError("Packaged RealESRGAN_x2plus weights failed verification")

    checksum_contents = CHECKSUM_PATH.read_text(encoding="ascii").strip().split()
    expected_hash = checksum_contents[0].lower() if checksum_contents else ""
    digest = hashlib.sha256()
    with WEIGHTS_PATH.open("rb") as weights:
        for chunk in iter(lambda: weights.read(1024 * 1024), b""):
            digest.update(chunk)
    actual_hash = digest.hexdigest()
    if expected_hash != MODEL_SHA256 or actual_hash != MODEL_SHA256:
        raise RuntimeError("Packaged RealESRGAN_x2plus SHA-256 verification failed")
    log.info("Verified packaged Real-ESRGAN weights: %s", WEIGHTS_PATH)
    return WEIGHTS_PATH
