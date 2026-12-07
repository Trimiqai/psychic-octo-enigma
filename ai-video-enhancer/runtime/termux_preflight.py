import argparse
import hashlib
import importlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.termux_adapter import (
    TERMUX_ENGINE_DEPENDENCIES,
    TERMUX_ENGINE_MODULE,
    TERMUX_EXECUTABLE_DEPENDENCIES,
    TERMUX_OS_PACKAGE_PINS,
    TERMUX_PYTHON_DEPENDENCIES,
    detect_termux_dependencies,
    detect_termux_environment,
    detect_termux_resources,
    get_termux_processing_policy,
    recommended_termux_processing_policy,
)


WEIGHTS_PATH = ROOT / "weights" / "RealESRGAN_x2plus.pth"
CHECKSUM_PATH = ROOT / "weights" / "RealESRGAN_x2plus.pth.sha256"
MODEL_SHA256 = "49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb"

MANDATORY_TERMUX_DEPENDENCIES = (
    "production_engine",
    *(
        name
        for name, definition in TERMUX_PYTHON_DEPENDENCIES.items()
        if definition["required"]
    ),
)

OPTIONAL_TERMUX_DEPENDENCIES = tuple(
    name
    for name, definition in TERMUX_PYTHON_DEPENDENCIES.items()
    if not definition["required"]
)

DEPENDENCY_IMPORT_NAMES = {
    "production_engine": TERMUX_ENGINE_MODULE,
    **{
        name: definition["import_name"]
        for name, definition in TERMUX_PYTHON_DEPENDENCIES.items()
    },
}


def verify_model_checksum(
    weights_path: Path = WEIGHTS_PATH,
    checksum_path: Path = CHECKSUM_PATH,
) -> dict[str, Any]:
    result = {
        "file_exists": weights_path.is_file(),
        "checksum_verified": False,
        "architecture_compatible": False,
        "model_loaded": False,
        "model_load_verified": False,
        "inference_validated": False,
        "expected_sha256": MODEL_SHA256,
        "actual_sha256": None,
    }
    if not result["file_exists"]:
        result["error"] = "RealESRGAN_x2plus.pth is missing"
        return result
    try:
        if weights_path.stat().st_size <= 1_000_000:
            result["error"] = "RealESRGAN_x2plus.pth failed verification: file is too small"
            return result
        digest = hashlib.sha256()
        with weights_path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        actual = digest.hexdigest()
        result["actual_sha256"] = actual
        if actual != MODEL_SHA256:
            result["error"] = "RealESRGAN_x2plus.pth SHA-256 mismatch"
            return result
        if not checksum_path.is_file():
            result["error"] = "RealESRGAN_x2plus.pth.sha256 is missing"
            return result
        checksum_words = checksum_path.read_text(encoding="ascii").split()
        if not checksum_words:
            result["error"] = "Model checksum sidecar is empty"
            return result
        expected = checksum_words[0].lower()
        if re.fullmatch(r"[0-9a-f]{64}", expected) is None:
            result["error"] = "Model checksum sidecar has an invalid SHA-256 value"
            return result
        if expected != MODEL_SHA256:
            result["error"] = "Model checksum sidecar is not trusted"
            return result
        result["checksum_verified"] = True
    except (OSError, UnicodeDecodeError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def verify_rrdbnet_architecture() -> dict[str, Any]:
    try:
        engine = importlib.import_module(TERMUX_ENGINE_MODULE)
        RRDBNet = engine.RRDBNet

        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
            scale=2,
        )
        compatible = (
            getattr(model, "scale", 2) == 2
            and getattr(model, "conv_first", None) is not None
        )
        del model
        return {
            "architecture_compatible": compatible,
            "error": None if compatible else "RRDBNet architecture construction was incomplete",
        }
    except Exception as exc:
        return {
            "architecture_compatible": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def verify_termux_cpu_runtime() -> dict[str, Any]:
    try:
        import torch

        probe = torch.ones((1,), device="cpu")
        selected_device = str(probe.device)
        if probe.device.type != "cpu":
            raise RuntimeError(f"CPU probe selected {selected_device}")
        cuda_build = getattr(torch.version, "cuda", None)
        if cuda_build is not None or torch.cuda.is_available():
            raise RuntimeError("Termux PyTorch must be a CPU-only build")
        del probe
        return {
            "available": True,
            "selected_device": selected_device,
            "cuda_build": cuda_build,
            "error": None,
        }
    except Exception as exc:
        return {
            "available": False,
            "selected_device": None,
            "cuda_build": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_termux_preflight(
    *,
    environment: dict[str, Any] | None = None,
    dependencies: dict[str, Any] | None = None,
    resources: dict[str, Any] | None = None,
    weights_path: Path = WEIGHTS_PATH,
    checksum_path: Path = CHECKSUM_PATH,
    cpu_only: bool = True,
    device: str | None = None,
    python_version: tuple[int, ...] | None = None,
    cpu_runtime: dict[str, Any] | None = None,
) -> dict[str, Any]:
    environment = (
        detect_termux_environment() if environment is None else environment
    )
    dependencies = (
        detect_termux_dependencies() if dependencies is None else dependencies
    )
    resources = (
        detect_termux_resources(temp_path=ROOT / "temp")
        if resources is None
        else resources
    )
    model = verify_model_checksum(weights_path, checksum_path)
    architecture_error = None
    if model["checksum_verified"]:
        architecture = verify_rrdbnet_architecture()
        model["architecture_compatible"] = architecture["architecture_compatible"]
        if not architecture["architecture_compatible"]:
            model["architecture_error"] = architecture["error"]
            architecture_error = architecture["error"]
    policy = recommended_termux_processing_policy(resources)
    python_version = (
        tuple(sys.version_info[:3]) if python_version is None else python_version
    )
    cpu_runtime = (
        verify_termux_cpu_runtime()
        if cpu_runtime is None and environment.get("termux")
        else cpu_runtime
    )
    requested_device = (
        os.environ.get("DEVICE", "cpu") if device is None else device
    ).strip().lower()

    errors = []
    if not environment["android"]:
        errors.append("Android environment not detected")
    if not environment["termux"]:
        errors.append("Termux execution environment not detected")
    if not environment["arm64"]:
        errors.append("AArch64/ARM64 architecture not detected")
    if environment["android_api_level"] is not None and environment["android_api_level"] < 24:
        errors.append("Android API level 24 or newer is required")
    if environment["termux"] and python_version[:3] != (3, 14, 10):
        errors.append(
            "Termux Python version mismatch: expected 3.14.10, "
            f"found {'.'.join(map(str, python_version[:3]))}"
        )
    for name in MANDATORY_TERMUX_DEPENDENCIES:
        if not dependencies.get(name, {}).get("available"):
            import_name = DEPENDENCY_IMPORT_NAMES.get(name)
            import_error = dependencies.get(name, {}).get("import_error")
            failure_kind = dependencies.get(name, {}).get("failure_kind")
            version_error = dependencies.get(name, {}).get("version_error")
            if failure_kind == "missing" or (
                failure_kind is None and not import_error
            ):
                errors.append(
                    f"Missing required Python dependency: {name} "
                    f"(import: {import_name})"
                )
            elif failure_kind == "version":
                errors.append(
                    f"Incompatible required Python dependency: {name} "
                    f"(import: {import_name}; {version_error})"
                )
            else:
                errors.append(
                    f"Broken required Python dependency: {name} "
                    f"(import: {import_name}; error: "
                    f"{import_error or version_error or failure_kind})"
                )
    if model["checksum_verified"] and not model["architecture_compatible"]:
        errors.append(
            "Model architecture validation failed: "
            f"{architecture_error or 'RRDBNet architecture is incompatible'}"
        )
    ffmpeg = dependencies.get("ffmpeg", {})
    if not ffmpeg.get("available"):
        errors.append("Missing FFmpeg")
    elif (
        environment["termux"]
        and ffmpeg.get("version")
        != TERMUX_EXECUTABLE_DEPENDENCIES["ffmpeg"]["expected_version"]
    ):
        errors.append(
            "Incompatible FFmpeg version: expected "
            f"{TERMUX_EXECUTABLE_DEPENDENCIES['ffmpeg']['expected_version']}, "
            f"found {ffmpeg.get('version') or ffmpeg.get('version_error') or 'unknown'}"
        )
    ffprobe = dependencies.get("ffprobe", {})
    if not ffprobe.get("available"):
        errors.append("Missing FFprobe")
    elif (
        environment["termux"]
        and ffprobe.get("version")
        != TERMUX_EXECUTABLE_DEPENDENCIES["ffprobe"]["expected_version"]
    ):
        errors.append(
            "Incompatible FFprobe version: expected "
            f"{TERMUX_EXECUTABLE_DEPENDENCIES['ffprobe']['expected_version']}, "
            f"found {ffprobe.get('version') or ffprobe.get('version_error') or 'unknown'}"
        )
    if not model["checksum_verified"]:
        errors.append(model.get("error", "Model verification failed"))
    if resources.get("effective_ram_bytes") is not None and resources["effective_ram_bytes"] < 512 * 1024 * 1024:
        errors.append("Insufficient effective memory for CPU inference")
    if resources.get("storage_free_bytes") is not None and resources["storage_free_bytes"] < 512 * 1024 * 1024:
        errors.append("Insufficient free temporary storage")
    if not cpu_only:
        errors.append("CPU-only execution is required")
    if requested_device != "cpu":
        errors.append(
            f"CPU-only execution is required; DEVICE is {requested_device!r}"
        )
    if environment["termux"] and cpu_runtime and not cpu_runtime["available"]:
        errors.append(
            "CPU-only PyTorch validation failed: "
            f"{cpu_runtime.get('error') or 'CPU runtime unavailable'}"
        )
    blocked_engine_dependencies = [
        name
        for name in TERMUX_ENGINE_DEPENDENCIES
        if TERMUX_PYTHON_DEPENDENCIES[name]["route_status"] == "BLOCKED"
    ]
    if blocked_engine_dependencies:
        errors.append(
            "Termux Real-ESRGAN installation path is BLOCKED pending a "
            "verified dependency route: "
            + ", ".join(sorted(blocked_engine_dependencies))
        )

    return {
        "ok": not errors,
        "errors": errors,
        "environment": environment,
        "dependencies": dependencies,
        "resources": resources,
        "processing_policy": policy,
        "python_version": ".".join(map(str, python_version[:3])),
        "cpu_runtime": cpu_runtime,
        "model_verification": model,
        "hardware_inference_verified": False,
        "cpu_only": cpu_only,
        "device": requested_device,
        "engine_path_status": (
            "BLOCKED" if blocked_engine_dependencies else "UNVERIFIED"
        ),
        "dependency_routes": {
            name: {
                "installation_route": definition["installation_route"],
                "route_status": definition["route_status"],
                "component": definition["component"],
            }
            for name, definition in TERMUX_PYTHON_DEPENDENCIES.items()
        },
        "os_package_pins": TERMUX_OS_PACKAGE_PINS,
        "executable_routes": TERMUX_EXECUTABLE_DEPENDENCIES,
        "optional_dependencies": {
            name: dependencies.get(name, {"available": False, "required": False})
            for name in OPTIONAL_TERMUX_DEPENDENCIES
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a Termux ARM64 CPU runtime")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--shell", action="store_true")
    args = parser.parse_args(argv)

    report = run_termux_preflight()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    elif args.shell:
        if not report["ok"]:
            print("Termux ARM64 CPU preflight failed:", file=sys.stderr)
            for error in report["errors"]:
                print(f"- {error}", file=sys.stderr)
            return 1
        policy = report["processing_policy"]
        print(f"TILE_SIZE={policy['tile_size']}")
        print(f"CPU_THREADS={policy['cpu_threads']}")
        print(f"MAX_CONCURRENT_JOBS={policy['max_concurrency']}")
    else:
        if report["ok"]:
            print("Termux ARM64 CPU preflight passed.")
        else:
            print("Termux ARM64 CPU preflight failed:", file=sys.stderr)
            for error in report["errors"]:
                print(f"- {error}", file=sys.stderr)
        print(
            "Android hardware inference: NOT VERIFIED "
            "(Linux host or mocks do not prove Android ARM64 inference)"
        )

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
