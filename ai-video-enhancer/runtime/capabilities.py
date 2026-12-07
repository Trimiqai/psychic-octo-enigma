import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Any


def _command_output(command: list[str]) -> str:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=5)
        return result.stdout.strip() if result.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _instruction_sets() -> list[str]:
    sets = []
    if platform.system() == "Linux":
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8").lower()
            for flag in ("sse4_2", "avx", "avx2", "avx512f", "asimd", "neon"):
                if flag in cpuinfo.split():
                    sets.append(flag)
        except OSError:
            pass
    return sorted(sets)


def _cgroup_memory_limit() -> int | None:
    for path in (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")):
        try:
            value = path.read_text(encoding="ascii").strip()
            if value.lower() == "max":
                continue
            limit = int(value)
            if 0 < limit < (1 << 63):
                return limit
        except (OSError, ValueError):
            pass
    return None


def _cgroup_memory_usage() -> int | None:
    for path in (Path("/sys/fs/cgroup/memory.current"), Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            usage = int(path.read_text(encoding="ascii").strip())
            if usage >= 0:
                return usage
        except (OSError, ValueError):
            pass
    return None


def _usable_ram_bytes() -> int | None:
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except ImportError:
        try:
            pages = os.sysconf("SC_AVPHYS_PAGES")
            size = os.sysconf("SC_PAGE_SIZE")
            return int(pages * size)
        except (AttributeError, OSError, ValueError):
            return None


def detect_capabilities(
    *,
    platform_system: Callable[[], str] | None = None,
    platform_machine: Callable[[], str] | None = None,
    torch_module: Any = None,
    psutil_module: Any = None,
) -> dict[str, Any]:
    system = (platform_system or platform.system)()
    raw_machine = (platform_machine or platform.machine)().lower()
    architecture = "arm64" if raw_machine in {"aarch64", "arm64"} else "x86_64" if raw_machine in {"amd64", "x86_64", "x64"} else raw_machine

    android = bool(os.environ.get("ANDROID_ROOT") or os.environ.get("ANDROID_DATA"))
    termux = bool(os.environ.get("PREFIX", "").startswith("/data/data/com.termux"))
    if android:
        os_name = "android"
    elif system == "Darwin":
        os_name = "macos"
    elif system == "Windows":
        os_name = "windows"
    elif system == "Linux":
        os_name = "linux"
    else:
        os_name = system.lower() or "unknown"

    try:
        import psutil as detected_psutil
    except ImportError:
        detected_psutil = psutil_module
    if psutil_module is not None:
        detected_psutil = psutil_module

    try:
        total_ram = int(detected_psutil.virtual_memory().total) if detected_psutil else None
        available_ram = int(detected_psutil.virtual_memory().available) if detected_psutil else None
    except (AttributeError, RuntimeError):
        total_ram = None
        available_ram = _usable_ram_bytes()

    try:
        disk = shutil.disk_usage(Path.cwd())
        storage_free = int(disk.free)
        storage_total = int(disk.total)
    except OSError:
        storage_free = None
        storage_total = None
    cgroup_limit = _cgroup_memory_limit()
    cgroup_usage = _cgroup_memory_usage()
    effective_ram = available_ram
    if cgroup_limit is not None:
        cgroup_headroom = cgroup_limit - cgroup_usage if cgroup_usage is not None else cgroup_limit
        cgroup_headroom = max(0, cgroup_headroom)
        effective_ram = cgroup_headroom if effective_ram is None else min(effective_ram, cgroup_headroom)

    if torch_module is None:
        try:
            import torch as torch_module
        except ImportError:
            torch_module = None

    providers = []
    gpu = {"detected": False, "name": None, "memory_bytes": None, "driver": None, "validated": False}
    if torch_module is not None:
        try:
            if torch_module.cuda.is_available():
                gpu = {
                    "detected": True,
                    "name": torch_module.cuda.get_device_name(torch_module.cuda.current_device()),
                    "memory_bytes": int(torch_module.cuda.get_device_properties(torch_module.cuda.current_device()).total_memory),
                    "driver": _command_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]),
                    "validated": False,
                }
                providers.append("cuda")
        except (AttributeError, RuntimeError):
            pass
        try:
            if system == "Darwin" and torch_module.backends.mps.is_available():
                gpu = {"detected": True, "name": "Apple MPS device", "memory_bytes": None, "driver": "macOS MPS", "validated": False}
                providers.append("mps")
        except (AttributeError, RuntimeError):
            pass

    providers.append("cpu")
    return {
        "operating_system": os_name,
        "operating_system_version": platform.release(),
        "host_system": system,
        "architecture": architecture,
        "android": android,
        "termux": termux,
        "cpu_model": _cpu_model(),
        "cpu_cores": os.cpu_count() or 1,
        "instruction_sets": _instruction_sets(),
        "ram_total_bytes": total_ram,
        "ram_available_bytes": available_ram,
        "effective_ram_bytes": effective_ram,
        "cgroup_memory_limit_bytes": cgroup_limit,
        "cgroup_memory_usage_bytes": cgroup_usage,
        "cgroup_memory_headroom_bytes": max(0, cgroup_limit - cgroup_usage) if cgroup_limit is not None and cgroup_usage is not None else None,
        "storage_free_bytes": storage_free,
        "storage_total_bytes": storage_total,
        "gpu": gpu,
        "detected_acceleration_providers": sorted(set(providers)),
        "validated_acceleration_providers": [],
        "native_libraries": {
            "ffmpeg": shutil.which("ffmpeg"),
            "ffprobe": shutil.which("ffprobe"),
        },
        "python": platform.python_version(),
        "pytorch": getattr(torch_module, "__version__", None) if torch_module is not None else None,
    }


def _cpu_model() -> str:
    if platform.system() == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith(("model name", "hardware")):
                    return line.split(":", 1)[-1].strip()
        except OSError:
            pass
    return platform.processor() or _command_output(["uname", "-m"])
