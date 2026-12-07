import builtins
import hashlib
import importlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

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
    should_prepend_linux_runtime_bundle,
)
import runtime.termux_preflight as termux_preflight
from runtime.termux_preflight import (
    MANDATORY_TERMUX_DEPENDENCIES,
    DEPENDENCY_IMPORT_NAMES,
    recommended_termux_processing_policy,
    run_termux_preflight,
    verify_model_checksum,
)


def test_android_termux_arm64_detection(monkeypatch):
    report = detect_termux_environment(
        environ={
            "ANDROID_ROOT": "/system",
            "ANDROID_DATA": "/data",
            "PREFIX": "/data/data/com.termux/files/usr",
            "TERMUX_VERSION": "0.118.3",
        },
        machine="aarch64",
        prefix_is_dir=True,
    )
    assert report["android"] is True
    assert report["termux"] is True
    assert report["arm64"] is True


def test_dependency_closure_has_import_mapping_and_route_evidence():
    required_runtime = {
        "python-torch",
        "python-torchvision",
        "python-numpy",
        "python-scipy",
        "python-pillow",
        "python-opencv-python",
        "basicsr",
        "realesrgan",
        "PyYAML",
        "requests",
        "tqdm",
        "fastapi",
        "starlette",
        "pydantic",
        "typing-extensions",
        "uvicorn",
        "click",
        "h11",
        "python-multipart",
        "python-dotenv",
        "httpx",
        "httpcore",
        "anyio",
        "certifi",
        "idna",
        "sniffio",
        "charset-normalizer",
        "urllib3",
    }
    assert all(
        definition["import_name"]
        and definition["component"]
        and definition["installation_route"]
        and definition["route_status"]
        for definition in TERMUX_PYTHON_DEPENDENCIES.values()
    )
    assert all(
        TERMUX_PYTHON_DEPENDENCIES[name]["required"]
        for name in MANDATORY_TERMUX_DEPENDENCIES
        if name != "production_engine"
    )
    assert all(
        not TERMUX_PYTHON_DEPENDENCIES[name]["required"]
        for name in (
            "python-psutil",
            "Cython",
            "setuptools",
            "wheel",
            "pydantic-core",
            "scikit-image",
            "lmdb",
            "numba",
            "facexlib",
            "gfpgan",
        )
    )
    assert required_runtime <= TERMUX_PYTHON_DEPENDENCIES.keys()
    assert all(
        TERMUX_PYTHON_DEPENDENCIES[name]["expected_version"]
        for name in required_runtime - {"python-opencv-python"}
    )
    assert (
        TERMUX_EXECUTABLE_DEPENDENCIES["ffmpeg"]["installation_route"]
        == "pkg: ffmpeg=9.1-3"
    )
    assert (
        TERMUX_EXECUTABLE_DEPENDENCIES["ffprobe"]["installation_route"]
        == "pkg: ffmpeg=9.1-3"
    )


def test_pinned_runtime_requirements_match_preflight_versions():
    root = Path(__file__).resolve().parents[1]
    pins = {}
    for requirement_file in (
        root / "requirements-termux-pip.txt",
        root / "requirements-termux-build.txt",
    ):
        for line in requirement_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                package, _, version = line.partition("==")
                pins[package.lower().replace("_", "-")] = version

    for definition in TERMUX_PYTHON_DEPENDENCIES.values():
        expected = definition["expected_version"]
        if expected and definition["installation_route"].startswith("pip:"):
            package = definition["distribution"].lower().replace("_", "-")
            assert pins[package] == expected


def test_inference_install_excludes_unused_upstream_extras():
    excluded = {
        "scikit-image",
        "lmdb",
        "numba",
        "llvmlite",
        "facexlib",
        "gfpgan",
        "tb-nightly",
        "pydantic-core",
    }
    for name in excluded:
        definition = TERMUX_PYTHON_DEPENDENCIES[name]
        assert definition["required"] is False
        assert definition["route_status"] == "NOT REQUIRED"


def test_generic_linux_arm64_is_not_termux():
    report = detect_termux_environment(
        environ={},
        machine="aarch64",
        prefix_is_dir=False,
    )
    assert report["android"] is False
    assert report["termux"] is False
    assert report["arm64"] is True
    assert should_prepend_linux_runtime_bundle(
        environ={},
        machine="aarch64",
        prefix_is_dir=False,
    )


def test_termux_does_not_use_linux_runtime_bundle():
    assert not should_prepend_linux_runtime_bundle(
        environ={
            "ANDROID_ROOT": "/system",
            "ANDROID_DATA": "/data",
            "PREFIX": "/data/data/com.termux/files/usr",
        },
        machine="aarch64",
        prefix_is_dir=True,
    )


def test_termux_memory_policy_requires_validated_termux_arm64(monkeypatch):
    assert get_termux_processing_policy(environ={}) is None

    with pytest.raises(RuntimeError, match="Android ARM64 Termux was not detected"):
        get_termux_processing_policy(
            environ={"TERMUX_ARM64": "1"},
            environment={"android": False, "termux": False, "arm64": True},
            resources={},
        )

    calls = []

    def policy(capabilities):
        calls.append(capabilities)
        return {
            "tile_size": 64,
            "cpu_threads": 2,
            "max_concurrency": 1,
        }

    monkeypatch.setattr("runtime.memory_policy.recommended_processing_policy", policy)
    selected = get_termux_processing_policy(
        environ={"TERMUX_ARM64": "1"},
        environment={"android": True, "termux": True, "arm64": True},
        resources={
            "effective_ram_bytes": 1_500_000_000,
            "ram_available_bytes": 1_500_000_000,
            "storage_free_bytes": 3_000_000_000,
            "cpu_cores": 8,
        },
    )
    assert selected["tile_size"] == 64
    assert calls == [{
        "effective_ram_bytes": 1_500_000_000,
        "ram_available_bytes": 1_500_000_000,
        "storage_free_bytes": 3_000_000_000,
        "cpu_cores": 8,
    }]
    assert TERMUX_OS_PACKAGE_PINS["python-torch"] == "2.15.0"


def test_missing_android_dependencies_are_reported():
    environment = {
        "android": True,
        "termux": True,
        "arm64": True,
        "android_api_level": 34,
        "prefix": "/data/data/com.termux/files/usr",
        "prefix_exists": True,
    }
    dependencies = {
        name: {"available": False, "version": None}
        for name in ("torch", "torchvision", "numpy", "Pillow", "opencv", "basicsr", "realesrgan")
    }
    dependencies["ffmpeg"] = {"available": False, "path": None}
    dependencies["ffprobe"] = {"available": False, "path": None}
    resources = {
        "effective_ram_bytes": 4 * 1024**3,
        "storage_free_bytes": 4 * 1024**3,
        "cpu_cores": 8,
    }
    model = {
        "checksum_verified": False,
        "error": "model verification failed",
        "model_loaded": False,
        "model_load_verified": False,
        "inference_validated": False,
    }

    report = run_termux_preflight(
        environment=environment,
        dependencies=dependencies,
        resources=resources,
        weights_path=Path("/missing/model.pth"),
        checksum_path=Path("/missing/model.pth.sha256"),
    )
    assert report["ok"] is False
    assert any("Missing FFmpeg" in error for error in report["errors"])
    assert any("Missing FFprobe" in error for error in report["errors"])
    assert report["model_verification"]["model_loaded"] is False
    assert report["model_verification"]["inference_validated"] is False


def test_invalid_model_checksum_is_rejected(tmp_path):
    weights = tmp_path / "RealESRGAN_x2plus.pth"
    weights.write_bytes(b"x" * 1_000_001)
    checksum = tmp_path / "RealESRGAN_x2plus.pth.sha256"
    checksum.write_text(hashlib.sha256(weights.read_bytes()).hexdigest(), encoding="ascii")

    result = verify_model_checksum(weights, checksum)
    assert result["file_exists"] is True
    assert result["checksum_verified"] is False
    assert result["architecture_compatible"] is False
    assert result["model_loaded"] is False
    assert result["model_load_verified"] is False
    assert result["inference_validated"] is False


def test_low_memory_policy_is_conservative():
    policy = recommended_termux_processing_policy({
        "effective_ram_bytes": 1536 * 1024**2,
        "storage_free_bytes": 8 * 1024**3,
        "cpu_cores": 8,
    })
    assert policy == {
        "tile_size": 64,
        "cpu_threads": 2,
        "max_concurrency": 1,
    }


def test_low_storage_reduces_tile_and_keeps_single_job():
    policy = recommended_termux_processing_policy({
        "effective_ram_bytes": 8 * 1024**3,
        "storage_free_bytes": 256 * 1024**2,
        "cpu_cores": 8,
    })
    assert policy["tile_size"] == 64
    assert policy["max_concurrency"] == 1
    assert policy["cpu_threads"] == 4


def test_resource_detection_reports_memory_and_storage(monkeypatch, tmp_path):
    class MockMemory:
        total = 8 * 1024**3
        available = 3 * 1024**3

    class MockPsutil:
        @staticmethod
        def virtual_memory():
            return MockMemory()

    monkeypatch.setattr("runtime.termux_adapter._cgroup_memory_bytes", lambda _names: None)
    resources = detect_termux_resources(
        psutil_module=MockPsutil,
        temp_path=tmp_path,
    )
    assert resources["ram_total_bytes"] == 8 * 1024**3
    assert resources["ram_available_bytes"] == 3 * 1024**3
    assert resources["effective_ram_bytes"] == 3 * 1024**3
    assert resources["storage_free_bytes"] >= 0


def test_direct_preflight_rejects_non_termux_linux():
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "runtime/termux_preflight.py"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 1
    assert "Android environment not detected" in result.stderr


def test_termux_launcher_exports_one_preflight_policy_before_startup(tmp_path):
    root = Path(__file__).resolve().parents[1]
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    call_log = tmp_path / "calls.txt"
    fake_python = fake_bin / "python3"
    fake_python.write_text(
        "#!/bin/sh\n"
        "printf '%s\\n' \"$*\" >> \"$CALL_LOG\"\n"
        "if [ \"$1\" = 'runtime/termux_preflight.py' ]; then\n"
        "  printf 'TILE_SIZE=64\\nCPU_THREADS=2\\nMAX_CONCURRENT_JOBS=1\\n'\n"
        "elif [ \"$1\" = 'main.py' ]; then\n"
        "  printf 'DEVICE=%s TERMUX_ARM64=%s TILE_SIZE=%s CPU_THREADS=%s MAX_CONCURRENT_JOBS=%s\\n' "
        "\"$DEVICE\" \"$TERMUX_ARM64\" \"$TILE_SIZE\" \"$CPU_THREADS\" \"$MAX_CONCURRENT_JOBS\"\n"
        "fi\n",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)
    environment = os.environ.copy()
    environment["PATH"] = str(fake_bin) + os.pathsep + environment.get("PATH", "")
    environment["CALL_LOG"] = str(call_log)
    result = subprocess.run(
        ["bash", str(root / "start-termux.sh")],
        capture_output=True,
        text=True,
        env=environment,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith(
        "DEVICE=cpu TERMUX_ARM64=1 TILE_SIZE=64 CPU_THREADS=2 MAX_CONCURRENT_JOBS=1"
    )
    assert call_log.read_text(encoding="utf-8").splitlines() == [
        "runtime/termux_preflight.py --shell",
        "main.py",
    ]


def test_termux_installer_rejects_ordinary_linux_before_pkg(tmp_path):
    root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    for name in ("PREFIX", "ANDROID_ROOT", "ANDROID_DATA"):
        environment.pop(name, None)
    result = subprocess.run(
        ["bash", str(root / "install-termux-deps.sh")],
        capture_output=True,
        text=True,
        env=environment,
        timeout=30,
        check=False,
    )
    assert result.returncode == 1
    assert "Android ARM64 inside Termux" in result.stderr


def test_every_mandatory_dependency_is_checked():
    environment = {
        "android": True,
        "termux": True,
        "arm64": True,
        "android_api_level": 34,
        "prefix": "/data/data/com.termux/files/usr",
        "prefix_exists": True,
    }
    dependencies = {
        name: {"available": True, "version": "1"}
        for name in MANDATORY_TERMUX_DEPENDENCIES
    }
    dependencies["ffmpeg"] = {"available": True, "path": "/usr/bin/ffmpeg"}
    dependencies["ffprobe"] = {"available": True, "path": "/usr/bin/ffprobe"}
    resources = {
        "effective_ram_bytes": 4 * 1024**3,
        "storage_free_bytes": 4 * 1024**3,
        "cpu_cores": 8,
    }
    report = run_termux_preflight(
        environment=environment,
        dependencies=dependencies,
        resources=resources,
        weights_path=Path("/missing/model.pth"),
        checksum_path=Path("/missing/model.pth.sha256"),
    )
    assert report["ok"] is False
    assert any("Missing FFmpeg" in error for error in report["errors"]) is False
    assert report["cpu_only"] is True


def test_each_mandatory_dependency_reports_missing_package():
    environment = {
        "android": True,
        "termux": True,
        "arm64": True,
        "android_api_level": 34,
        "prefix": "/data/data/com.termux/files/usr",
        "prefix_exists": True,
    }
    resources = {
        "effective_ram_bytes": 4 * 1024**3,
        "storage_free_bytes": 4 * 1024**3,
        "cpu_cores": 8,
    }
    for package_name in MANDATORY_TERMUX_DEPENDENCIES:
        dependencies = {
            name: {"available": True, "version": "1"}
            for name in MANDATORY_TERMUX_DEPENDENCIES
        }
        dependencies[package_name] = {"available": False, "version": None}
        report = run_termux_preflight(
            environment=environment,
            dependencies=dependencies,
            resources=resources,
            weights_path=Path("/missing/model.pth"),
            checksum_path=Path("/missing/model.pth.sha256"),
        )
        assert report["ok"] is False
        import_name = DEPENDENCY_IMPORT_NAMES.get(package_name)
        expected = f"Missing required Python dependency: {package_name}"
        assert any(error.startswith(expected) for error in report["errors"])
        if import_name:
            assert any(f"(import: {import_name})" in error for error in report["errors"])


def test_preflight_rejects_dependency_version_mismatch():
    environment = {
        "android": True,
        "termux": True,
        "arm64": True,
        "android_api_level": 34,
    }
    dependencies = {
        name: {"available": True, "version": definition["expected_version"]}
        for name, definition in TERMUX_PYTHON_DEPENDENCIES.items()
        if definition["required"]
    }
    dependencies["pydantic"] = {
        "available": False,
        "version": "2.14.4",
        "failure_kind": "version",
        "version_error": "expected 1.10.26, found 2.14.4",
    }
    dependencies["ffmpeg"] = {"available": True, "path": "/usr/bin/ffmpeg"}
    dependencies["ffprobe"] = {"available": True, "path": "/usr/bin/ffprobe"}

    report = run_termux_preflight(
        environment=environment,
        dependencies=dependencies,
        resources={
            "effective_ram_bytes": 4 * 1024**3,
            "storage_free_bytes": 4 * 1024**3,
            "cpu_cores": 4,
        },
        weights_path=Path("/missing/model.pth"),
        checksum_path=Path("/missing/model.pth.sha256"),
        python_version=(3, 14, 10),
        cpu_runtime={"available": True, "selected_device": "cpu"},
        device="cpu",
    )
    assert report["ok"] is False
    assert any(
        "Incompatible required Python dependency: pydantic" in error
        and "expected 1.10.26, found 2.14.4" in error
        for error in report["errors"]
    )


def test_preflight_requires_pinned_python_and_cpu_runtime():
    environment = {
        "android": True,
        "termux": True,
        "arm64": True,
        "android_api_level": 34,
    }
    dependencies = {
        name: {"available": True, "version": definition["expected_version"]}
        for name, definition in TERMUX_PYTHON_DEPENDENCIES.items()
        if definition["required"]
    }
    dependencies["ffmpeg"] = {"available": True, "path": "/usr/bin/ffmpeg"}
    dependencies["ffprobe"] = {"available": True, "path": "/usr/bin/ffprobe"}
    report = run_termux_preflight(
        environment=environment,
        dependencies=dependencies,
        resources={
            "effective_ram_bytes": 4 * 1024**3,
            "storage_free_bytes": 4 * 1024**3,
            "cpu_cores": 4,
        },
        weights_path=Path("/missing/model.pth"),
        checksum_path=Path("/missing/model.pth.sha256"),
        python_version=(3, 13, 9),
        cpu_runtime={"available": False, "error": "CUDA build is unsupported"},
        device="cpu",
    )
    assert any("expected 3.14.10, found 3.13.9" in error for error in report["errors"])
    assert any("CUDA build is unsupported" in error for error in report["errors"])


def test_missing_ffmpeg_and_ffprobe_are_reported_separately():
    environment = {
        "android": True,
        "termux": True,
        "arm64": True,
        "android_api_level": 34,
        "prefix": "/data/data/com.termux/files/usr",
        "prefix_exists": True,
    }
    dependencies = {
        name: {"available": True, "version": "1"}
        for name in MANDATORY_TERMUX_DEPENDENCIES
    }
    dependencies["ffmpeg"] = {"available": False, "path": None}
    dependencies["ffprobe"] = {"available": False, "path": None}
    resources = {
        "effective_ram_bytes": 4 * 1024**3,
        "storage_free_bytes": 4 * 1024**3,
        "cpu_cores": 8,
    }
    report = run_termux_preflight(
        environment=environment,
        dependencies=dependencies,
        resources=resources,
        weights_path=Path("/missing/model.pth"),
        checksum_path=Path("/missing/model.pth.sha256"),
    )
    assert "Missing FFmpeg" in report["errors"]
    assert "Missing FFprobe" in report["errors"]


def test_invalid_architecture_and_non_cpu_only_rejected():
    environment = {
        "android": True,
        "termux": True,
        "arm64": False,
        "android_api_level": 34,
        "prefix": "/data/data/com.termux/files/usr",
        "prefix_exists": True,
    }
    dependencies = {
        name: {"available": True, "version": "1"}
        for name in MANDATORY_TERMUX_DEPENDENCIES
    }
    dependencies["ffmpeg"] = {"available": True, "path": "/usr/bin/ffmpeg"}
    dependencies["ffprobe"] = {"available": True, "path": "/usr/bin/ffprobe"}
    resources = {
        "effective_ram_bytes": 4 * 1024**3,
        "storage_free_bytes": 4 * 1024**3,
        "cpu_cores": 8,
    }
    report = run_termux_preflight(
        environment=environment,
        dependencies=dependencies,
        resources=resources,
        weights_path=Path("/missing/model.pth"),
        checksum_path=Path("/missing/model.pth.sha256"),
        cpu_only=False,
    )
    assert "AArch64/ARM64 architecture not detected" in report["errors"]
    assert "CPU-only execution is required" in report["errors"]


def test_dependency_probe_rejects_broken_import_even_when_spec_exists(monkeypatch):
    monkeypatch.setattr(
        "runtime.termux_adapter.importlib.util.find_spec",
        lambda _name: object(),
    )

    def broken_torch_import(name):
        if name == "torch":
            raise ImportError("libtorch_cpu.so is missing")
        return object()

    monkeypatch.setattr(
        "runtime.termux_adapter.importlib.import_module",
        broken_torch_import,
    )
    monkeypatch.setattr(
        "runtime.termux_adapter.package_version",
        lambda _name: "test-version",
    )
    monkeypatch.setattr(
        "runtime.termux_adapter.shutil.which",
        lambda _name: None,
    )

    dependencies = detect_termux_dependencies()
    assert dependencies["python-torch"]["available"] is False
    assert "libtorch_cpu.so is missing" in dependencies["python-torch"]["import_error"]


def test_production_compatibility_initializes_before_engine_dependencies(
    monkeypatch,
):
    imports = []
    compatibility_ready = False

    monkeypatch.setattr(
        "runtime.termux_adapter.importlib.util.find_spec",
        lambda _name: object(),
    )
    monkeypatch.setattr(
        "runtime.termux_adapter.package_version",
        lambda _name: "test-version",
    )
    monkeypatch.setattr(
        "runtime.termux_adapter.shutil.which",
        lambda _name: None,
    )

    def ordered_import(name):
        nonlocal compatibility_ready
        imports.append(name)
        if name == TERMUX_ENGINE_MODULE:
            compatibility_ready = True
            return object()
        if name in {
            TERMUX_PYTHON_DEPENDENCIES[package]["import_name"]
            for package in TERMUX_ENGINE_DEPENDENCIES
        }:
            assert compatibility_ready
        return object()

    monkeypatch.setattr(
        "runtime.termux_adapter.importlib.import_module",
        ordered_import,
    )

    dependencies = detect_termux_dependencies()
    engine_index = imports.index(TERMUX_ENGINE_MODULE)
    dependent_import_indexes = [
        imports.index(TERMUX_PYTHON_DEPENDENCIES[name]["import_name"])
        for name in TERMUX_ENGINE_DEPENDENCIES
    ]
    assert dependencies["production_engine"]["available"] is True
    assert all(engine_index < index for index in dependent_import_indexes)


def test_production_engine_compatibility_error_is_preserved(monkeypatch):
    original_error = ImportError("functional_tensor compatibility failed")
    monkeypatch.setattr(
        "runtime.termux_adapter.importlib.util.find_spec",
        lambda _name: object(),
    )
    monkeypatch.setattr(
        "runtime.termux_adapter.importlib.import_module",
        lambda name: (
            (_ for _ in ()).throw(original_error)
            if name == TERMUX_ENGINE_MODULE
            else object()
        ),
    )
    monkeypatch.setattr(
        "runtime.termux_adapter.package_version",
        lambda _name: "test-version",
    )
    monkeypatch.setattr(
        "runtime.termux_adapter.shutil.which",
        lambda _name: None,
    )

    dependencies = detect_termux_dependencies()
    assert dependencies["production_engine"]["available"] is False
    assert "functional_tensor compatibility failed" in dependencies["production_engine"]["import_error"]
    for package in TERMUX_ENGINE_DEPENDENCIES:
        assert dependencies[package]["available"] is False
        assert dependencies[package]["failure_kind"] == "production-engine-initialization"
        assert "functional_tensor compatibility failed" in dependencies[package]["import_error"]


def test_unrelated_dependency_import_error_remains_a_failure(monkeypatch):
    monkeypatch.setattr(
        "runtime.termux_adapter.importlib.util.find_spec",
        lambda _name: object(),
    )

    def fail_scipy_import(name):
        if name == "scipy":
            raise ImportError("SciPy shared library failed to load")
        return object()

    monkeypatch.setattr(
        "runtime.termux_adapter.importlib.import_module",
        fail_scipy_import,
    )
    monkeypatch.setattr(
        "runtime.termux_adapter.package_version",
        lambda _name: "test-version",
    )
    monkeypatch.setattr(
        "runtime.termux_adapter.shutil.which",
        lambda _name: None,
    )

    dependencies = detect_termux_dependencies()
    assert dependencies["python-scipy"]["available"] is False
    assert dependencies["python-scipy"]["failure_kind"] == "import"
    assert "SciPy shared library failed to load" in dependencies["python-scipy"]["import_error"]


def test_existing_production_torchvision_compatibility_shim_imports():
    engine = importlib.import_module(TERMUX_ENGINE_MODULE)
    compatibility = importlib.import_module(
        "torchvision.transforms.functional_tensor"
    )
    functional = importlib.import_module("torchvision.transforms.functional")
    assert compatibility.rgb_to_grayscale is functional.rgb_to_grayscale
    assert engine.RRDBNet is not None
    assert engine.RealESRGANer is not None


def test_engine_applies_termux_cpu_thread_and_tile_limits(monkeypatch, tmp_path):
    from ai import realesrgan_engine

    calls = {}

    class FakeUpsampler:
        def __init__(self, **kwargs):
            calls["tile"] = kwargs["tile"]
            self.pre_pad = kwargs["pre_pad"]
            self.tile_size = kwargs["tile"]

        @staticmethod
        def enhance(_image, outscale):
            assert outscale == 2
            return np.zeros((32, 32, 3), dtype=np.uint8), None

    monkeypatch.setattr(
        realesrgan_engine.RealESRGANEngine,
        "_termux_processing_policy",
        staticmethod(lambda: {
            "tile_size": 64,
            "cpu_threads": 2,
            "max_concurrency": 1,
        }),
    )
    monkeypatch.setattr(realesrgan_engine, "configure_torch", lambda _device: None)
    monkeypatch.setattr(
        realesrgan_engine.torch,
        "set_num_threads",
        lambda count: calls.setdefault("threads", count),
    )
    monkeypatch.setattr(realesrgan_engine, "RRDBNet", lambda **_kwargs: object())
    monkeypatch.setattr(realesrgan_engine, "RealESRGANer", FakeUpsampler)

    engine = realesrgan_engine.RealESRGANEngine()
    backend = engine._initialize_backend(
        "cpu",
        tmp_path / "weights.pth",
        tile_size=512,
    )

    assert backend.tile_size == 64
    assert calls == {"tile": 64, "threads": 2}
    assert engine.model_loaded is True
    assert engine.model_load_verified is True
    assert engine.inference_validated is True


def test_termux_engine_rejects_non_cpu_backend(monkeypatch, tmp_path):
    from ai import realesrgan_engine

    monkeypatch.setattr(
        realesrgan_engine.RealESRGANEngine,
        "_termux_processing_policy",
        staticmethod(lambda: {
            "tile_size": 64,
            "cpu_threads": 2,
            "max_concurrency": 1,
        }),
    )

    with pytest.raises(RuntimeError, match="restricted to CPU"):
        realesrgan_engine.RealESRGANEngine()._initialize_backend(
            "cuda",
            tmp_path / "weights.pth",
            tile_size=None,
        )


def test_pydantic_core_is_not_required_for_pinned_pydantic_v1(monkeypatch):
    monkeypatch.setattr(
        "runtime.termux_adapter.importlib.util.find_spec",
        lambda _name: object(),
    )

    def broken_core_import(name):
        if name == "pydantic_core":
            raise OSError("pydantic_core native extension failed to load")
        return object()

    monkeypatch.setattr(
        "runtime.termux_adapter.importlib.import_module",
        broken_core_import,
    )
    monkeypatch.setattr(
        "runtime.termux_adapter.package_version",
        lambda _name: "test-version",
    )
    monkeypatch.setattr(
        "runtime.termux_adapter.shutil.which",
        lambda _name: None,
    )

    dependencies = detect_termux_dependencies()
    assert dependencies["pydantic-core"]["available"] is False
    assert "native extension failed to load" in dependencies["pydantic-core"]["import_error"]
    assert dependencies["pydantic-core"]["required"] is False
    assert "pydantic-core" not in MANDATORY_TERMUX_DEPENDENCIES
    assert TERMUX_PYTHON_DEPENDENCIES["pydantic"]["expected_version"] == "1.10.26"


def test_architecture_construction_failure_fails_preflight(monkeypatch):
    environment = {
        "android": True,
        "termux": True,
        "arm64": True,
        "android_api_level": 34,
    }
    dependencies = {
        name: {"available": True, "version": "1"}
        for name in MANDATORY_TERMUX_DEPENDENCIES
    }
    dependencies["ffmpeg"] = {"available": True, "path": "/usr/bin/ffmpeg"}
    dependencies["ffprobe"] = {"available": True, "path": "/usr/bin/ffprobe"}
    monkeypatch.setattr(
        termux_preflight,
        "verify_model_checksum",
        lambda *_args: {
            "file_exists": True,
            "checksum_verified": True,
            "architecture_compatible": False,
            "model_loaded": False,
            "model_load_verified": False,
            "inference_validated": False,
            "error": None,
        },
    )
    monkeypatch.setattr(
        termux_preflight,
        "verify_rrdbnet_architecture",
        lambda: {
            "architecture_compatible": False,
            "error": "architecture constructor failed",
        },
    )

    report = run_termux_preflight(
        environment=environment,
        dependencies=dependencies,
        resources={
            "effective_ram_bytes": 4 * 1024**3,
            "storage_free_bytes": 4 * 1024**3,
            "cpu_cores": 4,
        },
        device="cpu",
    )
    assert report["ok"] is False
    assert any(
        "Model architecture validation failed" in error
        and "architecture constructor failed" in error
        for error in report["errors"]
    )


@pytest.mark.parametrize(
    ("sidecar_contents", "expected_error"),
    [
        ("", "sidecar is empty"),
        ("not-a-sha256\n", "invalid SHA-256"),
        ("f" * 64 + "\n", "sidecar is not trusted"),
    ],
)
def test_malformed_model_checksum_sidecar_is_rejected(
    tmp_path, monkeypatch, sidecar_contents, expected_error
):
    weights = tmp_path / "RealESRGAN_x2plus.pth"
    weights.write_bytes(b"w" * 1_000_001)
    actual_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
    monkeypatch.setattr(termux_preflight, "MODEL_SHA256", actual_hash)
    checksum = tmp_path / "RealESRGAN_x2plus.pth.sha256"
    checksum.write_text(sidecar_contents, encoding="ascii")

    result = verify_model_checksum(weights, checksum)
    assert result["checksum_verified"] is False
    assert expected_error in result["error"]


def test_checksum_sidecar_mismatch_is_rejected(tmp_path, monkeypatch):
    weights = tmp_path / "RealESRGAN_x2plus.pth"
    weights.write_bytes(b"m" * 1_000_001)
    actual_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
    monkeypatch.setattr(termux_preflight, "MODEL_SHA256", actual_hash)
    checksum = tmp_path / "RealESRGAN_x2plus.pth.sha256"
    checksum.write_text("0" * 64 + "\n", encoding="ascii")

    result = verify_model_checksum(weights, checksum)
    assert result["checksum_verified"] is False
    assert result["error"] == "Model checksum sidecar is not trusted"


def test_missing_model_checksum_sidecar_is_rejected(tmp_path, monkeypatch):
    weights = tmp_path / "RealESRGAN_x2plus.pth"
    weights.write_bytes(b"valid-sized model fixture")
    weights.write_bytes(weights.read_bytes().ljust(1_000_001, b"x"))
    expected_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
    monkeypatch.setattr(termux_preflight, "MODEL_SHA256", expected_hash)

    result = verify_model_checksum(
        weights,
        tmp_path / "missing-model.sha256",
    )
    assert result["file_exists"] is True
    assert result["actual_sha256"] == expected_hash
    assert result["checksum_verified"] is False
    assert result["error"] == "RealESRGAN_x2plus.pth.sha256 is missing"


def test_correct_model_checksum_sidecar_is_accepted(tmp_path, monkeypatch):
    weights = tmp_path / "RealESRGAN_x2plus.pth"
    weights.write_bytes(b"valid-sized model fixture".ljust(1_000_001, b"x"))
    expected_hash = hashlib.sha256(weights.read_bytes()).hexdigest()
    monkeypatch.setattr(termux_preflight, "MODEL_SHA256", expected_hash)
    checksum = tmp_path / "RealESRGAN_x2plus.pth.sha256"
    checksum.write_text(expected_hash + "  RealESRGAN_x2plus.pth\n", encoding="ascii")

    result = verify_model_checksum(weights, checksum)
    assert result["checksum_verified"] is True
    assert result["actual_sha256"] == expected_hash


def test_optional_psutil_does_not_block_preflight():
    environment = {
        "android": True,
        "termux": True,
        "arm64": True,
        "android_api_level": 34,
    }
    dependencies = {
        name: {"available": True, "version": "1"}
        for name in MANDATORY_TERMUX_DEPENDENCIES
    }
    dependencies["python-psutil"] = {
        "available": False,
        "required": False,
        "import_error": "ModuleNotFoundError",
    }
    dependencies["ffmpeg"] = {"available": True, "path": "/usr/bin/ffmpeg"}
    dependencies["ffprobe"] = {"available": True, "path": "/usr/bin/ffprobe"}

    report = run_termux_preflight(
        environment=environment,
        dependencies=dependencies,
        resources={
            "effective_ram_bytes": 4 * 1024**3,
            "storage_free_bytes": 4 * 1024**3,
            "cpu_cores": 4,
        },
        weights_path=Path("/missing/model.pth"),
        checksum_path=Path("/missing/model.pth.sha256"),
        device="cpu",
    )
    assert not any("python-psutil" in error for error in report["errors"])
    assert report["optional_dependencies"]["python-psutil"]["available"] is False


def test_resource_detection_falls_back_when_psutil_import_fails(
    monkeypatch, tmp_path
):
    original_import = builtins.__import__

    def import_without_psutil(name, *args, **kwargs):
        if name == "psutil":
            raise OSError("psutil native extension intentionally unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_psutil)
    monkeypatch.setattr(
        "runtime.termux_adapter._cgroup_memory_bytes",
        lambda _names: None,
    )

    resources = detect_termux_resources(temp_path=tmp_path)
    assert resources["ram_total_bytes"] is not None
    assert resources["ram_available_bytes"] is not None
    assert resources["storage_free_bytes"] is not None


def test_preflight_rejects_non_cpu_device():
    dependencies = {
        name: {"available": True, "version": "1"}
        for name in MANDATORY_TERMUX_DEPENDENCIES
    }
    dependencies["ffmpeg"] = {"available": True, "path": "/usr/bin/ffmpeg"}
    dependencies["ffprobe"] = {"available": True, "path": "/usr/bin/ffprobe"}
    report = run_termux_preflight(
        environment={
            "android": True,
            "termux": True,
            "arm64": True,
            "android_api_level": 34,
        },
        dependencies=dependencies,
        resources={
            "effective_ram_bytes": 4 * 1024**3,
            "storage_free_bytes": 4 * 1024**3,
            "cpu_cores": 4,
        },
        weights_path=Path("/missing/model.pth"),
        checksum_path=Path("/missing/model.pth.sha256"),
        device="cuda",
    )
    assert report["cpu_only"] is True
    assert "CPU-only execution is required; DEVICE is 'cuda'" in report["errors"]
