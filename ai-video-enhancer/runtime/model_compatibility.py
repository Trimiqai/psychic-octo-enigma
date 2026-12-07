from pathlib import Path
from typing import Callable, Any
import time

from ai.model_loader import MODEL_SHA256, WEIGHTS_PATH

MODEL_VERIFICATION_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
MODEL_VERIFICATION_TTL_SECONDS = 30.0


def _cache_metadata(
    cache_key: str,
    path: Path,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    try:
        fingerprint = (path.stat().st_mtime_ns, path.stat().st_size)
    except OSError:
        fingerprint = None
    cached = dict(metadata)
    cached["_fingerprint"] = fingerprint
    MODEL_VERIFICATION_CACHE[cache_key] = (time.time(), cached)
    result = dict(metadata)
    return result


def validate_pytorch_model(
    *,
    weights_path: Path | None = None,
    model_load_validate: Callable[[Path], bool] | None = None,
    infer_validate: Callable[[Path], bool] | None = None,
    engine_name: str | None = None,
    provider: str | None = None,
    architecture: str | None = None,
    operating_system: str | None = None,
) -> dict[str, Any]:
    path = weights_path or WEIGHTS_PATH
    cache_key = "|".join((
        str(path),
        engine_name or "",
        provider or "",
        architecture or "",
        operating_system or "",
    ))
    if model_load_validate is None and infer_validate is None:
        cached = MODEL_VERIFICATION_CACHE.get(cache_key)
        if cached is not None:
            cached_at, cached_metadata = cached
            try:
                fingerprint = (path.stat().st_mtime_ns, path.stat().st_size)
            except OSError:
                fingerprint = None
            if time.time() - cached_at < MODEL_VERIFICATION_TTL_SECONDS:
                if cached_metadata.get("_fingerprint") == fingerprint:
                    result = dict(cached_metadata)
                    result.pop("_fingerprint", None)
                    return result
    metadata = {
        "model": "RealESRGAN_x2plus",
        "format": "pytorch-checkpoint",
        "scale": 2,
        "weights": str(path),
        "sha256": MODEL_SHA256,
        "file_exists": path.is_file(),
        "checksum_verified": False,
        "architecture_compatible": False,
        "model_load_verified": False,
        "model_loaded": False,
        "inference_validated": False,
    }
    if not metadata["file_exists"]:
        return _cache_metadata(cache_key, path, metadata)
    metadata["architecture_compatible"] = validate_architecture_compatibility(
        engine_name or "PyTorch CPU",
        provider or "CPU",
        architecture,
        operating_system,
    )
    checksum = Path(str(path) + ".sha256")
    if not path.is_file() or not checksum.is_file():
        return _cache_metadata(cache_key, path, metadata)
    import hashlib
    digest = hashlib.sha256()
    try:
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        expected = checksum.read_text(encoding="ascii").strip().split()[0].lower()
    except (OSError, UnicodeDecodeError) as exc:
        metadata["checksum_error"] = f"{type(exc).__name__}: {exc}"
        return _cache_metadata(cache_key, path, metadata)
    metadata["checksum_verified"] = digest.hexdigest() == MODEL_SHA256 and expected == MODEL_SHA256
    if not metadata["checksum_verified"]:
        return _cache_metadata(cache_key, path, metadata)
    if model_load_validate is not None:
        try:
            metadata["model_loaded"] = model_load_validate(path) is True
            metadata["model_load_verified"] = metadata["model_loaded"]
            if not metadata["model_loaded"]:
                metadata["model_load_error"] = "model load validation returned false"
        except Exception as exc:
            metadata["model_load_error"] = f"{type(exc).__name__}: {exc}"
    elif infer_validate is not None:
        metadata["model_load_error"] = "model load validation was not provided"

    if metadata["model_loaded"] and infer_validate is not None:
        try:
            metadata["inference_validated"] = infer_validate(path) is True
            if not metadata["inference_validated"]:
                metadata["inference_error"] = "inference validation returned false"
        except Exception as exc:
            metadata["inference_error"] = f"{type(exc).__name__}: {exc}"
    elif metadata["model_loaded"] and infer_validate is None:
        metadata["inference_error"] = "inference validation was not provided"
    elif infer_validate is not None and "model_load_error" not in metadata:
        metadata["model_load_error"] = "model load validation was not provided"

    if model_load_validate is None and infer_validate is None:
        return _cache_metadata(cache_key, path, metadata)
    return metadata


def validate_architecture_compatibility(
    engine_name: str,
    provider: str,
    architecture: str | None,
    operating_system: str | None = None,
) -> bool:
    del provider
    name = (engine_name or "").lower()
    platform_arch = (architecture or "").lower()
    system = (operating_system or "").lower()
    if name not in {"pytorch cpu", "pytorch cuda", "pytorch mps"}:
        return False
    if platform_arch not in {"x86_64", "arm64", "aarch64"}:
        return False
    if name == "pytorch mps":
        return system in {"", "macos", "darwin"}
    if name == "pytorch cuda":
        return system in {"", "linux", "windows"}
    if name == "pytorch cpu":
        return system in {"", "linux", "windows", "macos", "android"}
    return False


def model_compatibility_for_engine(
    engine_name: str,
    provider: str,
    architecture: str,
) -> dict[str, Any]:
    name = (engine_name or "").lower()
    supported = name in {"pytorch cpu", "pytorch cuda", "pytorch mps"}
    return {
        "model": "RealESRGAN_x2plus",
        "source_format": "pytorch-checkpoint",
        "engine": engine_name,
        "provider": provider,
        "architecture": architecture,
        "compatible": supported,
        "conversion_required": not supported,
        "conversion_status": "not-supported-in-stage-2" if not supported else "not-required",
        "reason": (
            "Existing .pth model is directly compatible only with the tested PyTorch architecture"
            if supported else
            "Existing .pth model requires a separate validated conversion for this engine"
        ),
    }
