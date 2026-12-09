import importlib
import importlib.metadata
import importlib.util
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any


TERMUX_PREFIXES = (
    "/data/data/com.termux/files/usr",
)


def _normalize_architecture(machine: str | None = None) -> str:
    raw = (machine or platform.machine()).lower()
    if raw in {"aarch64", "arm64", "arm64-v8a"}:
        return "arm64"
    if raw in {"x86_64", "amd64", "x64"}:
        return "x86_64"
    return raw


def get_android_api_level(
    *,
    environ: dict[str, str] | None = None,
    getprop: Any | None = None,
) -> int | None:
    env = os.environ if environ is None else environ
    for name in ("TERMUX_ANDROID_API_LEVEL", "ANDROID_API_LEVEL"):
        value = env.get(name)
        if value:
            try:
                return int(value)
            except ValueError:
                pass

    getprop = getprop or shutil.which("getprop")
    if getprop:
        import subprocess

        try:
            result = subprocess.run(
                [getprop, "ro.build.version.sdk"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if result.returncode == 0:
                return int(result.stdout.strip())
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return None


def detect_termux_environment(
    *,
    environ: dict[str, str] | None = None,
    machine: str | None = None,
    prefix_is_dir: bool | None = None,
) -> dict[str, Any]:
    env = os.environ if environ is None else environ
    prefix = env.get("PREFIX", "")
    termux_marker = bool(prefix) and prefix.startswith(TERMUX_PREFIXES)
    android_root = bool(env.get("ANDROID_ROOT"))
    android_data = bool(env.get("ANDROID_DATA"))
    android = android_root or android_data

    if prefix_is_dir is not None:
        prefix_exists = prefix_is_dir
    else:
        prefix_exists = bool(prefix) and Path(prefix).is_dir()

    termux = termux_marker and android and prefix_exists
    if not termux and env.get("TERMUX_VERSION"):
        termux = bool(prefix) and prefix.startswith(TERMUX_PREFIXES) and android

    return {
        "android": android,
        "termux": termux,
        "architecture": _normalize_architecture(machine),
        "arm64": _normalize_architecture(machine) == "arm64",
        "prefix": prefix or None,
        "prefix_exists": prefix_exists,
        "android_api_level": get_android_api_level(environ=env),
        "termux_version": env.get("TERMUX_VERSION"),
    }


def should_prepend_linux_runtime_bundle(
    *,
    environ: dict[str, str] | None = None,
    machine: str | None = None,
    prefix_is_dir: bool | None = None,
) -> bool:
    environment = detect_termux_environment(
        environ=environ,
        machine=machine,
        prefix_is_dir=prefix_is_dir,
    )
    return not environment["termux"]


def _cgroup_memory_bytes(path_names: tuple[str, str]) -> int | None:
    for path_name in path_names:
        path = Path(path_name)
        try:
            value = path.read_text(encoding="ascii").strip()
            if value.lower() == "max":
                continue
            limit = int(value)
            if 0 < limit < (1 << 63):
                return limit
        except (OSError, ValueError):
            continue
    return None


def detect_termux_resources(
    *,
    psutil_module: Any | None = None,
    temp_path: Path | None = None,
) -> dict[str, Any]:
    total = None
    available = None
    try:
        psutil = psutil_module
        if psutil is None:
            import psutil as psutil
        memory = psutil.virtual_memory()
        total = int(memory.total)
        available = int(memory.available)
    except (ImportError, AttributeError, OSError, RuntimeError):
        try:
            pages = os.sysconf("SC_AVPHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            available = int(pages * page_size)
            total = int(
                Path("/proc/meminfo").read_text(encoding="ascii")
                .split("MemTotal:", 1)[1]
                .split()[0]
            ) * 1024
        except (AttributeError, OSError, ValueError, IndexError):
            pass

    limit = _cgroup_memory_bytes(
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes")
    )
    usage = _cgroup_memory_bytes(
        ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes")
    )
    headroom = limit
    if limit is not None and usage is not None:
        headroom = max(0, limit - usage)
    effective = available
    if headroom is not None:
        effective = headroom if effective is None else min(effective, headroom)

    target = temp_path or Path(os.environ.get("TMPDIR", "/tmp"))
    try:
        disk = shutil.disk_usage(target)
        storage_free = int(disk.free)
        storage_total = int(disk.total)
    except OSError:
        storage_free = None
        storage_total = None

    instruction_sets = []
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="ascii").lower()
        for flag in ("asimd", "neon"):
            if flag in cpuinfo.split():
                instruction_sets.append(flag)
    except OSError:
        pass

    return {
        "cpu_cores": os.cpu_count() or 1,
        "instruction_sets": sorted(instruction_sets),
        "ram_total_bytes": total,
        "ram_available_bytes": available,
        "process_memory_limit_bytes": headroom,
        "effective_ram_bytes": effective,
        "storage_free_bytes": storage_free,
        "storage_total_bytes": storage_total,
        "temp_directory": str(target),
    }


def package_version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def get_termux_processing_policy(
    *,
    environ: dict[str, str] | None = None,
    environment: dict[str, Any] | None = None,
    resources: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    env = os.environ if environ is None else environ
    if env.get("TERMUX_ARM64") != "1":
        return None

    detected = (
        detect_termux_environment(environ=env)
        if environment is None
        else environment
    )
    if not (
        detected.get("android")
        and detected.get("termux")
        and detected.get("arm64")
    ):
        raise RuntimeError(
            "TERMUX_ARM64 is set, but Android ARM64 Termux was not detected"
        )

    detected_resources = (
        detect_termux_resources(
            temp_path=Path(__file__).resolve().parents[1] / "temp"
        )
        if resources is None
        else resources
    )
    return recommended_termux_processing_policy(detected_resources)


def recommended_termux_processing_policy(
    resources: dict[str, Any],
) -> dict[str, int]:
    from runtime.memory_policy import recommended_processing_policy

    policy = recommended_processing_policy(
        {
            "effective_ram_bytes": resources.get("effective_ram_bytes"),
            "ram_available_bytes": resources.get("ram_available_bytes"),
            "storage_free_bytes": resources.get("storage_free_bytes"),
            "cpu_cores": resources.get("cpu_cores"),
        }
    )
    if (
        resources.get("storage_free_bytes") is not None
        and resources["storage_free_bytes"] < 2 * 1024 * 1024 * 1024
    ):
        policy["tile_size"] = min(policy["tile_size"], 64)
    return {
        "tile_size": policy["tile_size"],
        "cpu_threads": policy["cpu_threads"],
        "max_concurrency": policy["max_concurrency"],
    }


def _dependency(
    import_name: str,
    distribution: str,
    component: str,
    installation_route: str,
    route_status: str,
    *,
    required: bool = True,
    engine_import: bool = False,
    expected_version: str | None = None,
    minimum_version: str | None = None,
) -> dict[str, Any]:
    return {
        "import_name": import_name,
        "distribution": distribution,
        "component": component,
        "installation_route": installation_route,
        "route_status": route_status,
        "required": required,
        "engine_import": engine_import,
        "expected_version": expected_version,
        "minimum_version": minimum_version,
    }


def _version_at_least(actual: str | None, minimum: str) -> bool:
    if not actual:
        return False
    actual_parts = tuple(int(x) for x in re.findall(r"\d+", actual))
    minimum_parts = tuple(int(x) for x in re.findall(r"\d+", minimum))
    if not actual_parts or not minimum_parts:
        return False
    width = max(len(actual_parts), len(minimum_parts))
    return (
        actual_parts + (0,) * (width - len(actual_parts))
        >= minimum_parts + (0,) * (width - len(minimum_parts))
    )


_TERMUX_PKG_ROUTE = "official Termux AArch64 binary package; device installation untested"
_PYPI_PINNED_ROUTE = "pinned PyPI source/universal artifact; Termux install untested"
_PYPI_SOURCE_ROUTE = "pinned PyPI source distribution; Android build untested"
_NOT_IN_INFERENCE_PATH = "excluded: not imported by the application inference path"

TERMUX_OS_PACKAGE_PINS = {
    "python": "3.14.10-2",
    "python-pip": "26.3-1",
    "python-torch": "2.15.0",
    "python-torchvision": "0.29.2-1",
    "python-numpy": "2.5.5",
    "python-scipy": "1.18.1-1",
    "python-pillow": "13.0.0",
    "python-psutil": "7.2.2-2",
    "ffmpeg": "9.1-3",
    "x11-repo": "8.4-1",
    "python-opencv-python": "95",
    "clang": "21.1.8-3",
    "git": "2.56.1-1",
    "make": "4.4.1-1",
}

TERMUX_PYTHON_DEPENDENCIES = {
    "python-torch": _dependency(
        "torch", "torch", "Real-ESRGAN inference",
        "pkg: python-torch=2.15.0", "PARTIALLY VERIFIED",
        engine_import=True, expected_version="2.15.0",
    ),
    "python-torchvision": _dependency(
        "torchvision", "torchvision", "BasicSR compatibility and inference",
        "pkg: python-torchvision=0.29.2-1", "PARTIALLY VERIFIED",
        engine_import=True, expected_version="0.29.2",
    ),
    "python-numpy": _dependency(
        "numpy", "numpy", "image tensors",
        "pkg: python-numpy=2.5.5", "PARTIALLY VERIFIED",
        engine_import=True, expected_version="2.5.5",
    ),
    "python-scipy": _dependency(
        "scipy", "scipy", "BasicSR package import",
        "pkg: python-scipy=1.18.1-1 (cross-built binary)",
        "PARTIALLY VERIFIED", engine_import=True, expected_version="1.18.1",
    ),
    "python-pillow": _dependency(
        "PIL", "Pillow", "BasicSR image utilities",
        "pkg: python-pillow=13.0.0", "PARTIALLY VERIFIED",
        engine_import=True, expected_version="13.0.0",
    ),
    "python-opencv-python": _dependency(
        "cv2", "opencv-python", "image/video processing",
        "pkg: x11-repo then python-opencv-python=95",
        "PARTIALLY VERIFIED", engine_import=True,
    ),
    "basicsr": _dependency(
        "basicsr", "basicsr", "RRDBNet architecture",
        "pip: basicsr==1.4.2 from source with --no-deps",
        "UNVERIFIED", engine_import=True, expected_version="1.4.2",
    ),
    "realesrgan": _dependency(
        "realesrgan", "realesrgan", "RealESRGANer",
        "pip: realesrgan==0.3.0 from source with --no-deps",
        "UNVERIFIED", engine_import=True, expected_version="0.3.0",
    ),
    "PyYAML": _dependency(
        "yaml", "PyYAML", "BasicSR options import",
        "pip: PyYAML==6.0.2 source build; C compiler required",
        "UNVERIFIED", engine_import=True, expected_version="6.0.2",
    ),
    "requests": _dependency(
        "requests", "requests", "BasicSR download utilities",
        "pip: requests==2.32.3", "UNVERIFIED",
        engine_import=True, expected_version="2.32.3",
    ),
    "tqdm": _dependency(
        "tqdm", "tqdm", "BasicSR import path",
        "pip: tqdm==4.67.1", "UNVERIFIED",
        engine_import=True, expected_version="4.67.1",
    ),
    "fastapi": _dependency(
        "fastapi", "fastapi", "HTTP API",
        "pip: fastapi==0.115.6", "UNVERIFIED",
        expected_version="0.115.6",
    ),
    "starlette": _dependency(
        "starlette", "starlette", "FastAPI",
        "pip: starlette==0.41.3", "UNVERIFIED",
        expected_version="0.41.3",
    ),
    "pydantic": _dependency(
        "pydantic", "pydantic", "API request models",
        "pip: pydantic==1.10.26 (Pydantic v1 compatibility route)",
        "UNVERIFIED", expected_version="1.10.26",
    ),
    "typing-extensions": _dependency(
        "typing_extensions", "typing-extensions", "FastAPI/Pydantic",
        "pip: typing-extensions==4.12.2", "UNVERIFIED",
        expected_version="4.12.2", minimum_version="4.8.0",
    ),
    "uvicorn": _dependency(
        "uvicorn", "uvicorn", "ASGI server",
        "pip: uvicorn==0.34.0 (without optional standard extras)",
        "UNVERIFIED", expected_version="0.34.0",
    ),
    "click": _dependency(
        "click", "click", "Uvicorn",
        "pip: click==8.1.8", "UNVERIFIED", expected_version="8.1.8",
    ),
    "h11": _dependency(
        "h11", "h11", "Uvicorn/HTTPcore",
        "pip: h11==0.14.0", "UNVERIFIED", expected_version="0.14.0",
    ),
    "python-multipart": _dependency(
        "multipart", "python-multipart", "API upload forms",
        "pip: python-multipart==0.0.20", "UNVERIFIED",
        expected_version="0.0.20",
    ),
    "python-dotenv": _dependency(
        "dotenv", "python-dotenv", "application configuration",
        "pip: python-dotenv==1.0.1", "UNVERIFIED",
        expected_version="1.0.1",
    ),
    "httpx": _dependency(
        "httpx", "httpx", "Telegram HTTP client",
        "pip: httpx==0.28.1", "UNVERIFIED", expected_version="0.28.1",
    ),
    "httpcore": _dependency(
        "httpcore", "httpcore", "HTTPX",
        "pip: httpcore==1.0.7", "UNVERIFIED",
        expected_version="1.0.7",
    ),
    "anyio": _dependency(
        "anyio", "anyio", "Starlette/HTTPX",
        "pip: anyio==4.7.0", "UNVERIFIED", expected_version="4.7.0",
    ),
    "certifi": _dependency(
        "certifi", "certifi", "HTTP clients",
        "pip: certifi==2024.12.14", "UNVERIFIED",
        expected_version="2024.12.14",
    ),
    "idna": _dependency(
        "idna", "idna", "HTTP clients",
        "pip: idna==3.10", "UNVERIFIED", expected_version="3.10",
    ),
    "sniffio": _dependency(
        "sniffio", "sniffio", "AnyIO",
        "pip: sniffio==1.3.1", "UNVERIFIED", expected_version="1.3.1",
    ),
    "charset-normalizer": _dependency(
        "charset_normalizer", "charset-normalizer", "Requests",
        "pip: charset-normalizer==3.4.1", "UNVERIFIED",
        expected_version="3.4.1",
    ),
    "urllib3": _dependency(
        "urllib3", "urllib3", "Requests",
        "pip: urllib3==2.3.0", "UNVERIFIED", expected_version="2.3.0",
    ),
    "python-psutil": _dependency(
        "psutil", "psutil", "optional resource detection",
        "pkg: python-psutil=7.2.2-2", "PARTIALLY VERIFIED",
        required=False, expected_version="7.2.2",
    ),
    "Cython": _dependency(
        "Cython", "Cython", "BasicSR setup-time requirement",
        "pip: Cython==3.1.3 source build with clang",
        "UNVERIFIED", required=False, expected_version="3.1.3",
    ),
    "setuptools": _dependency(
        "setuptools", "setuptools", "source build backend",
        "pip: setuptools==80.9.0", "UNVERIFIED",
        required=False, expected_version="80.9.0",
    ),
    "wheel": _dependency(
        "wheel", "wheel", "source build backend",
        "pip: wheel==0.45.1", "UNVERIFIED",
        required=False, expected_version="0.45.1",
    ),
    "addict": _dependency(
        "addict", "addict", "BasicSR declared training dependency",
        _NOT_IN_INFERENCE_PATH, "NOT REQUIRED", required=False,
    ),
    "future": _dependency(
        "future", "future", "BasicSR declared training dependency",
        _NOT_IN_INFERENCE_PATH, "NOT REQUIRED", required=False,
    ),
    "lmdb": _dependency(
        "lmdb", "lmdb", "BasicSR LMDB dataset backend",
        _NOT_IN_INFERENCE_PATH, "NOT REQUIRED", required=False,
    ),
    "scikit-image": _dependency(
        "skimage", "scikit-image", "BasicSR training/metrics",
        _NOT_IN_INFERENCE_PATH, "NOT REQUIRED", required=False,
    ),
    "tb-nightly": _dependency(
        "tensorboard", "tb-nightly", "training logging",
        _NOT_IN_INFERENCE_PATH, "NOT REQUIRED", required=False,
    ),
    "yapf": _dependency(
        "yapf", "yapf", "BasicSR formatter",
        _NOT_IN_INFERENCE_PATH, "NOT REQUIRED", required=False,
    ),
    "facexlib": _dependency(
        "facexlib", "facexlib", "face restoration (not used by this app)",
        _NOT_IN_INFERENCE_PATH, "NOT REQUIRED", required=False,
    ),
    "gfpgan": _dependency(
        "gfpgan", "gfpgan", "face restoration (not used by this app)",
        _NOT_IN_INFERENCE_PATH, "NOT REQUIRED", required=False,
    ),
    "filterpy": _dependency(
        "filterpy", "filterpy", "facexlib-only dependency",
        _NOT_IN_INFERENCE_PATH, "NOT REQUIRED", required=False,
    ),
    "numba": _dependency(
        "numba", "numba", "facexlib-only dependency",
        _NOT_IN_INFERENCE_PATH, "NOT REQUIRED", required=False,
    ),
    "llvmlite": _dependency(
        "llvmlite", "llvmlite", "Numba-only dependency",
        _NOT_IN_INFERENCE_PATH, "NOT REQUIRED", required=False,
    ),
    "pydantic-core": _dependency(
        "pydantic_core", "pydantic-core", "Pydantic v2 native dependency",
        "not installed: Pydantic v1 is pinned", "NOT REQUIRED",
        required=False,
    ),
}

TERMUX_ENGINE_DEPENDENCIES = frozenset(
    name
    for name, dependency in TERMUX_PYTHON_DEPENDENCIES.items()
    if dependency["engine_import"]
)
TERMUX_ENGINE_MODULE = "ai.realesrgan_engine"
TERMUX_EXECUTABLE_DEPENDENCIES = {
    "ffmpeg": {
        "executable": "ffmpeg",
        "installation_route": "pkg: ffmpeg=9.1-3",
        "route_status": "PARTIALLY VERIFIED",
        "component": "video processing",
        "expected_version": "9.1",
    },
    "ffprobe": {
        "executable": "ffprobe",
        "installation_route": "pkg: ffmpeg=9.1-3",
        "route_status": "PARTIALLY VERIFIED",
        "component": "video probing",
        "expected_version": "9.1",
    },
}


def _executable_version(path: str | None) -> tuple[str | None, str | None]:
    if path is None:
        return None, None
    try:
        result = subprocess.run(
            [path, "-version"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if result.returncode != 0:
        return None, f"version command exited {result.returncode}"
    match = re.search(r"\bversion\s+([0-9]+(?:\.[0-9]+)+)", result.stdout)
    if match is None:
        return None, "version output did not contain a numeric version"
    return match.group(1), None


def detect_termux_dependencies() -> dict[str, Any]:
    dependencies = {}
    engine_module = None
    engine_error = None
    try:
        engine_spec = importlib.util.find_spec(TERMUX_ENGINE_MODULE)
        if engine_spec is None:
            raise ModuleNotFoundError(
                f"No module named {TERMUX_ENGINE_MODULE!r}"
            )
        engine_module = importlib.import_module(TERMUX_ENGINE_MODULE)
    except Exception as exc:
        engine_error = f"{type(exc).__name__}: {exc}"

    dependencies["production_engine"] = {
        "available": engine_module is not None,
        "import_name": TERMUX_ENGINE_MODULE,
        "required": True,
        "import_error": engine_error,
        "failure_kind": "import" if engine_error else None,
        "installation_route": "Application module; requires verified dependencies",
        "route_status": "BLOCKED" if engine_error else "UNVERIFIED",
    }

    for package_name, definition in TERMUX_PYTHON_DEPENDENCIES.items():
        module_name = definition["import_name"]
        version = package_version(definition["distribution"])
        if definition["engine_import"] and engine_error:
            dependencies[package_name] = {
                **definition,
                "available": False,
                "version": version,
                "import_error": engine_error,
                "failure_kind": "production-engine-initialization",
            }
            continue

        spec = None
        import_error = None
        try:
            spec = importlib.util.find_spec(module_name)
        except (ImportError, ModuleNotFoundError, ValueError) as exc:
            import_error = f"{type(exc).__name__}: {exc}"

        imported_module = None
        if spec is not None:
            try:
                imported_module = importlib.import_module(module_name)
            except Exception as exc:
                import_error = f"{type(exc).__name__}: {exc}"
            else:
                import_error = None
                if version is None:
                    module_version = getattr(imported_module, "__version__", None)
                    if isinstance(module_version, str):
                        version = module_version

        expected_version = definition["expected_version"]
        minimum_version = definition.get("minimum_version")
        version_error = (
            not _version_at_least(version, minimum_version)
            if minimum_version is not None
            else expected_version is not None and version != expected_version
        )
        dependencies[package_name] = {
            "available": (
                spec is not None
                and import_error is None
                and not version_error
            ),
            "version": version,
            **definition,
            "import_error": import_error,
            "failure_kind": (
                "missing" if spec is None
                else "import" if import_error
                else "version" if version_error
                else None
            ),
            "version_error": (
                f"expected {expected_version}, found {version or 'not installed'}"
                if version_error
                else None
            ),
        }
    for package_name, definition in TERMUX_EXECUTABLE_DEPENDENCIES.items():
        executable_path = shutil.which(definition["executable"])
        version, version_error = _executable_version(executable_path)
        dependencies[package_name] = {
            **definition,
            "available": executable_path is not None,
            "path": executable_path,
            "version": version,
            "version_error": version_error,
        }
    return dependencies
