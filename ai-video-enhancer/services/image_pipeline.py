import logging
from pathlib import Path

import cv2

log = logging.getLogger(__name__)


def enhance_image(input_path: Path, output_path: Path) -> Path:
    from ai.realesrgan_engine import RealESRGANEngine

    image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("The uploaded file is not a supported image")
    engine = RealESRGANEngine()
    engine.load()
    result = engine.enhance_image(image)
    suffix = output_path.suffix.lower() or ".png"
    success, encoded = cv2.imencode(suffix, result)
    if not success:
        raise RuntimeError(f"Could not encode enhanced image as {suffix}")
    output_path.write_bytes(encoded.tobytes())
    del image, result, encoded
    log.info("Enhanced image with %s", engine.device)
    return output_path
