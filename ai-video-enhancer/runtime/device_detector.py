import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

try:
    import psutil
except ImportError:
    psutil = None

try:
    import torch
except ImportError:
    torch = None


def _command_output(command: list[str]) -> str:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=5)
        return result.stdout.strip() if result.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _cpu_model() -> str:
    if platform.system() == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith(("model name", "hardware")):
                    return line.split(":", 1)[-1].strip()
        except OSError:
            pass
    return platform.processor() or _command_output(["uname", "-m"])


def _gpu_info() -> dict[str, Any]:
    if torch is None:
        return {
            "available": False,
            "manufacturer": None,
            "model": None,
            "memory_bytes": None,
            "driver": None,
            "api": None,
        }
    if torch.cuda.is_available():
        try:
            index = torch.cuda.current_device()
            properties = torch.cuda.get_device_properties(index)
            probe = torch.ones((1,), device="cuda")
            runtime_usable = bool((probe + probe).item() == 2)
            del probe
            if not runtime_usable:
                raise RuntimeError("CUDA runtime probe failed")
            return {
                "available": True,
                "manufacturer": "NVIDIA",
                "model": torch.cuda.get_device_name(index),
                "memory_bytes": int(properties.total_memory),
                "driver": _command_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
                "api": "CUDA",
            }
        except (RuntimeError, AssertionError):
            pass

    if platform.system() == "Darwin" and hasattr(torch.backends, "mps"):
        try:
            available = bool(torch.backends.mps.is_available())
            if available:
                probe = torch.ones((1,), device="mps")
                available = bool((probe + probe).item() == 2)
                del probe
        except (AttributeError, RuntimeError, AssertionError):
            available = False
        if available:
            return {
                "available": True,
                "manufacturer": "Apple",
                "model": "Metal-capable Apple GPU",
                "memory_bytes": None,
                "driver": "macOS MPS",
                "api": "MPS",
            }
    if platform.system() == "Windows":
        try:
            import torch_directml

            device = torch_directml.device()
            test_tensor = torch.ones((1,), device=device)
            usable = bool((test_tensor + test_tensor).item() == 2)
            del test_tensor
            if usable:
                get_name = getattr(torch_directml, "device_name", None)
                return {
                    "available": True,
                    "manufacturer": "Windows graphics adapter",
                    "model": get_name(0) if get_name else "DirectML-compatible adapter",
                    "memory_bytes": None,
                    "driver": None,
                    "api": "DirectML",
                }
        except (ImportError, AttributeError, RuntimeError):
            pass
    return {
        "available": False,
        "manufacturer": None,
        "model": None,
        "memory_bytes": None,
        "driver": None,
        "api": None,
    }


def detect_device() -> dict[str, Any]:
    disk = shutil.disk_usage(Path.cwd())
    ram_bytes = psutil.virtual_memory().total if psutil is not None else None
    native_libraries = {
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
    }
    gpu = _gpu_info()
    return {
        "operating_system": platform.system(),
        "os_version": platform.release(),
        "architecture": platform.machine(),
        "cpu_model": _cpu_model(),
        "cpu_cores": os.cpu_count() or 1,
        "ram_bytes": ram_bytes,
        "storage_bytes": disk.free,
        "gpu": gpu,
        "native_libraries": native_libraries,
        "acceleration_apis": [
            api for api in ("CUDA" if gpu["api"] == "CUDA" else None,
                            "MPS" if gpu["api"] == "MPS" else None,
                            "DirectML" if gpu["api"] == "DirectML" else None)
            if api
        ],
        "python": platform.python_version(),
        "pytorch": torch.__version__ if torch is not None else None,
    }
