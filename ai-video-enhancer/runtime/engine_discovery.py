import importlib.metadata
import importlib.util
import platform
import time
from typing import Any


def _package_version(names: tuple[str, ...]) -> str | None:
    for name in names:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return None


def _record(
    name: str,
    *,
    version: str | None = None,
    provider: str | None = None,
    installed: bool = False,
    available: bool = False,
    compatible: bool = False,
    initialized: bool = False,
    inference_verified: bool = False,
    device: str = "unknown",
    failure_reason: str | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "version": version,
        "provider": provider,
        "installed": installed,
        "available": available,
        "compatible": compatible,
        "initialized": initialized,
        "inference_verified": inference_verified,
        "device": device,
        "architecture": platform.machine(),
        "failure_reason": failure_reason,
    }


def _probe_torch(torch_module: Any | None = None) -> list[dict[str, Any]]:
    try:
        if torch_module is None:
            import torch as torch_module
    except ImportError:
        return [_record("PyTorch CPU", installed=False, device="cpu", failure_reason="torch is not installed")]

    version = getattr(torch_module, "__version__", None)
    engines = []
    try:
        tensor = torch_module.ones((1,), device="cpu")
        usable = bool((tensor + tensor).item() == 2)
        del tensor
        engines.append(_record(
            "PyTorch CPU", version=version, provider="CPU", installed=True,
            available=usable, compatible=usable, initialized=usable,
            device="cpu", failure_reason=None if usable else "CPU tensor probe failed",
        ))
    except (AttributeError, RuntimeError, AssertionError) as exc:
        engines.append(_record(
            "PyTorch CPU", version=version, provider="CPU", installed=True,
            available=False, device="cpu",
            failure_reason=f"{type(exc).__name__}: {exc}",
        ))

    try:
        if torch_module.cuda.is_available():
            index = torch_module.cuda.current_device()
            tensor = torch_module.ones((1,), device="cuda")
            usable = bool((tensor + tensor).item() == 2)
            del tensor
            device_name = torch_module.cuda.get_device_name(index)
            engines.append(_record(
                "PyTorch CUDA", version=version, provider="CUDA", installed=True,
                available=usable, compatible=usable, initialized=usable,
                device=device_name, failure_reason=None if usable else "CUDA tensor probe failed",
            ))
        else:
            engines.append(_record(
                "PyTorch CUDA", version=version, provider="CUDA", installed=True,
                available=False, device="cuda", failure_reason="CUDA is not available",
            ))
    except (AttributeError, RuntimeError, AssertionError) as exc:
        engines.append(_record(
            "PyTorch CUDA", version=version, provider="CUDA", installed=True,
            available=False, device="cuda",
            failure_reason=f"{type(exc).__name__}: {exc}",
        ))

    try:
        mps = getattr(torch_module, "backends", None).mps
        if getattr(mps, "is_available", lambda: False)():
            tensor = torch_module.ones((1,), device="mps")
            usable = bool((tensor + tensor).item() == 2)
            del tensor
            engines.append(_record(
                "PyTorch MPS", version=version, provider="MPS", installed=True,
                available=usable, compatible=usable, initialized=usable,
                device="mps", failure_reason=None if usable else "MPS tensor probe failed",
            ))
        else:
            engines.append(_record(
                "PyTorch MPS", version=version, provider="MPS", installed=True,
                available=False, device="mps", failure_reason="MPS is not available",
            ))
    except (AttributeError, RuntimeError, AssertionError) as exc:
        engines.append(_record(
            "PyTorch MPS", version=version, provider="MPS", installed=True,
            available=False, device="mps",
            failure_reason=f"{type(exc).__name__}: {exc}",
        ))
    return engines


def _probe_onnxruntime() -> list[dict[str, Any]]:
    if importlib.util.find_spec("onnxruntime") is None:
        return [_record("ONNX Runtime", installed=False, failure_reason="onnxruntime is not installed")]
    try:
        import onnxruntime as ort
        version = getattr(ort, "__version__", _package_version(("onnxruntime", "onnxruntime-gpu")))
        providers = list(ort.get_available_providers())
        mapping = {
            "CPUExecutionProvider": ("ONNX Runtime CPU", "CPU"),
            "CUDAExecutionProvider": ("ONNX Runtime CUDA", "CUDA"),
            "DmlExecutionProvider": ("ONNX Runtime DirectML", "DirectML"),
            "CoreMLExecutionProvider": ("ONNX Runtime CoreML", "CoreML"),
            "NnapiExecutionProvider": ("ONNX Runtime NNAPI", "NNAPI"),
        }
        engines = []
        for provider_name, (name, provider) in mapping.items():
            available = provider_name in providers
            engines.append(_record(
                name, version=version, provider=provider, installed=True,
                available=available, compatible=False,
                failure_reason=None if available else f"{provider_name} is not available",
            ))
        return engines
    except Exception as exc:
        return [_record(
            "ONNX Runtime", version=_package_version(("onnxruntime", "onnxruntime-gpu")),
            installed=True, available=False,
            failure_reason=f"{type(exc).__name__}: {exc}",
        )]


def _probe_optional_python_engine(package: str, display_name: str) -> dict[str, Any]:
    if importlib.util.find_spec(package) is None:
        return _record(display_name, installed=False, failure_reason=f"{package} is not installed")
    version = _package_version((package,))
    return _record(
        display_name, version=version, provider=display_name,
        installed=True, available=False, compatible=False,
        failure_reason="Package detected; provider/device and model compatibility are not validated",
    )


def discover_engines(torch_module: Any | None = None) -> dict[str, Any]:
    engines = _probe_torch(torch_module)
    engines.extend(_probe_onnxruntime())
    for package, display_name in (
        ("openvino", "OpenVINO"),
        ("tensorrt", "TensorRT"),
        ("torch_directml", "DirectML"),
        ("coremltools", "CoreML"),
        ("executorch", "ExecuTorch"),
        ("qnn", "Qualcomm QNN"),
        ("vulkan", "Vulkan"),
    ):
        engines.append(_probe_optional_python_engine(package, display_name))
    return {
        "architecture": platform.machine(),
        "operating_system": platform.system(),
        "engines": engines,
        "detected_at": time.time(),
    }


DISCOVERY_CACHE: dict[str, Any] | None = None
DISCOVERY_CACHE_AT = 0.0


def get_discovery_snapshot(*, ttl_seconds: float = 30.0) -> dict[str, Any]:
    global DISCOVERY_CACHE, DISCOVERY_CACHE_AT
    now = time.time()
    if DISCOVERY_CACHE is None or now - DISCOVERY_CACHE_AT >= ttl_seconds:
        try:
            DISCOVERY_CACHE = discover_engines()
        except Exception as exc:
            DISCOVERY_CACHE = {
                "architecture": platform.machine(),
                "operating_system": platform.system(),
                "engines": [],
                "detection_error": f"{type(exc).__name__}: {exc}",
                "detected_at": now,
            }
        DISCOVERY_CACHE_AT = now
    return DISCOVERY_CACHE


def rank_engine_candidates(discovery: dict[str, Any]) -> list[dict[str, Any]]:
    priority = {
        "PyTorch CUDA": 50,
        "PyTorch MPS": 45,
        "ONNX Runtime CUDA": 40,
        "ONNX Runtime DirectML": 35,
        "ONNX Runtime CoreML": 35,
        "ONNX Runtime NNAPI": 30,
        "PyTorch CPU": 10,
        "ONNX Runtime CPU": 5,
    }
    candidates = [
        record for record in discovery.get("engines", [])
        if record.get("compatible")
        and record.get("available")
        and record.get("inference_verified")
    ]
    return sorted(candidates, key=lambda record: (-priority.get(record["name"], 0), record["name"]))


def validate_pytorch_cpu_inference() -> dict[str, Any]:
    from pathlib import Path

    import numpy as np

    from ai.realesrgan_engine import RealESRGANEngine

    try:
        engine = RealESRGANEngine()
        engine.load()
        result = engine.enhance_array(np.zeros((16, 16, 3), dtype=np.uint8))
        valid = (
            hasattr(result, "shape")
            and result.shape == (32, 32, 3)
            and np.issubdtype(result.dtype, np.integer)
            and bool(np.isfinite(result).all())
        )
        if not valid:
            return {
                "inference_verified": False,
                "failure_reason": f"invalid output shape/dtype/value: {getattr(result, 'shape', None)}, {getattr(result, 'dtype', None)}",
            }
        return {
            "inference_verified": engine.device == "cpu",
            "device": engine.device,
            "output_shape": list(result.shape),
            "failure_reason": None if engine.device == "cpu" else f"engine selected {engine.device}, not cpu",
        }
    except Exception as exc:
        return {
            "inference_verified": False,
            "failure_reason": f"{type(exc).__name__}: {exc}",
        }
