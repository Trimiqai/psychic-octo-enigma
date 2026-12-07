from types import SimpleNamespace

from runtime.capabilities import detect_capabilities
from runtime.memory_policy import recommended_processing_policy
from runtime.runtime_catalog import catalog_status, find_runtime_candidates


class MockPsutil:
    @staticmethod
    def virtual_memory():
        return SimpleNamespace(total=16 * 1024**3, available=6 * 1024**3)


class MockCuda:
    @staticmethod
    def is_available():
        return True

    @staticmethod
    def current_device():
        return 0

    @staticmethod
    def get_device_name(_index):
        return "Mock GPU"

    @staticmethod
    def get_device_properties(_index):
        return SimpleNamespace(total_memory=8 * 1024**3)


class MockTorch:
    __version__ = "mock-1"
    cuda = MockCuda
    backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))


def test_linux_x86_capability_detection_is_mockable(monkeypatch):
    monkeypatch.setattr("runtime.capabilities._cgroup_memory_limit", lambda: 4 * 1024**3)
    monkeypatch.setattr("runtime.capabilities._cgroup_memory_usage", lambda: 0)
    monkeypatch.setattr("runtime.capabilities._instruction_sets", lambda: ["avx2"])

    capabilities = detect_capabilities(
        platform_system=lambda: "Linux",
        platform_machine=lambda: "x86_64",
        torch_module=MockTorch,
        psutil_module=MockPsutil,
    )

    assert capabilities["operating_system"] == "linux"
    assert capabilities["architecture"] == "x86_64"
    assert capabilities["cpu_cores"] >= 1
    assert capabilities["ram_total_bytes"] == 16 * 1024**3
    assert capabilities["effective_ram_bytes"] == 4 * 1024**3
    assert capabilities["gpu"]["name"] == "Mock GPU"
    assert "cuda" in capabilities["detected_acceleration_providers"]
    assert capabilities["validated_acceleration_providers"] == []


def test_android_arm64_detection_is_marked_platform_only(monkeypatch):
    monkeypatch.setenv("ANDROID_ROOT", "/system")
    monkeypatch.setenv("ANDROID_DATA", "/data")

    capabilities = detect_capabilities(
        platform_system=lambda: "Linux",
        platform_machine=lambda: "aarch64",
        torch_module=None,
        psutil_module=MockPsutil,
    )

    assert capabilities["operating_system"] == "android"
    assert capabilities["architecture"] == "arm64"
    assert capabilities["android"] is True
    assert capabilities["detected_acceleration_providers"] == ["cpu"]
    assert find_runtime_candidates(capabilities) == []


def test_catalog_only_advertises_verified_linux_cpu():
    status = catalog_status()
    assert status["verified_targets"] == ["linux-x86_64-cpu"]
    assert "linux-arm64" in status["unverified_targets"]

    candidates = find_runtime_candidates({
        "operating_system": "linux",
        "architecture": "x86_64",
    })
    assert candidates[0]["id"] == "linux-x86_64-cpu"
    assert candidates[0]["status"] == "verified"


def test_low_memory_policy_reduces_tiles_and_threads(monkeypatch):
    policy = recommended_processing_policy({
        "effective_ram_bytes": 1536 * 1024**2,
        "ram_available_bytes": 1536 * 1024**2,
        "storage_free_bytes": 10 * 1024**3,
        "cpu_cores": 8,
    })
    assert policy["tile_size"] == 64
    assert policy["cpu_threads"] == 2
    assert policy["max_concurrency"] == 1


def test_status_report_keeps_existing_fields():
    from fastapi.testclient import TestClient
    from main import app

    response = TestClient(app).get("/api/status")
    payload = response.json()
    assert response.status_code == 200
    assert {"status", "model", "scale", "device", "cuda_available",
            "telegram_bot", "device_report", "capabilities",
            "engine_discovery", "model_verification",
            "max_video_duration", "tile_size", "tile_pad"} <= payload.keys()


def test_status_reports_independent_production_model_states(monkeypatch):
    from fastapi.testclient import TestClient
    from ai.realesrgan_engine import RealESRGANEngine
    from main import app

    engine = RealESRGANEngine()
    engine.device = None
    engine._upsampler = None
    engine.model_loaded = True
    engine.model_load_verified = True
    engine.inference_validated = False

    payload = TestClient(app).get("/api/status").json()
    verification = payload["model_verification"]
    assert verification["model_loaded"] is True
    assert verification["model_load_verified"] is True
    assert verification["inference_validated"] is False


def test_status_before_load_reports_all_runtime_states_false(monkeypatch):
    from fastapi.testclient import TestClient
    from ai.realesrgan_engine import RealESRGANEngine
    from main import app

    engine = RealESRGANEngine()
    engine.device = None
    engine._upsampler = None
    engine.model_loaded = False
    engine.model_load_verified = False
    engine.inference_validated = False

    payload = TestClient(app).get("/api/status").json()
    verification = payload["model_verification"]
    assert verification["model_loaded"] is False
    assert verification["model_load_verified"] is False
    assert verification["inference_validated"] is False


def test_status_reports_successful_load_and_inference(monkeypatch):
    from fastapi.testclient import TestClient
    from ai.realesrgan_engine import RealESRGANEngine
    from main import app

    engine = RealESRGANEngine()
    engine.device = "cpu"
    engine._upsampler = object()
    engine.model_loaded = True
    engine.model_load_verified = True
    engine.inference_validated = True

    payload = TestClient(app).get("/api/status").json()
    verification = payload["model_verification"]
    assert verification["model_loaded"] is True
    assert verification["model_load_verified"] is True
    assert verification["inference_validated"] is True


def test_status_reports_model_loading_failure(monkeypatch):
    from fastapi.testclient import TestClient
    from ai.realesrgan_engine import RealESRGANEngine
    from main import app

    engine = RealESRGANEngine()
    engine.device = None
    engine._upsampler = None
    engine.model_loaded = False
    engine.model_load_verified = False
    engine.inference_validated = False

    payload = TestClient(app).get("/api/status").json()
    verification = payload["model_verification"]
    assert verification["model_loaded"] is False
    assert verification["model_load_verified"] is False
    assert verification["inference_validated"] is False


def test_status_repeated_validation_resets_stale_inference(monkeypatch):
    from fastapi.testclient import TestClient
    from ai.realesrgan_engine import RealESRGANEngine
    from main import app

    engine = RealESRGANEngine()
    engine.device = "cpu"
    engine._upsampler = object()
    engine.model_loaded = True
    engine.model_load_verified = True
    engine.inference_validated = True

    passed = TestClient(app).get("/api/status").json()["model_verification"]
    assert passed["inference_validated"] is True

    engine.inference_validated = False
    failed = TestClient(app).get("/api/status").json()["model_verification"]
    assert failed["model_loaded"] is True
    assert failed["model_load_verified"] is True
    assert failed["inference_validated"] is False


def test_cgroup_headroom_uses_current_usage(monkeypatch):
    monkeypatch.setattr("runtime.capabilities._cgroup_memory_limit", lambda: 4 * 1024**3)
    monkeypatch.setattr("runtime.capabilities._cgroup_memory_usage", lambda: 3 * 1024**3)

    capabilities = detect_capabilities(
        platform_system=lambda: "Linux",
        platform_machine=lambda: "x86_64",
        torch_module=None,
        psutil_module=MockPsutil,
    )
    assert capabilities["effective_ram_bytes"] == 1 * 1024**3
    assert capabilities["cgroup_memory_usage_bytes"] == 3 * 1024**3
    assert capabilities["cgroup_memory_headroom_bytes"] == 1 * 1024**3


def test_memory_detection_failure_is_reported_without_crashing(monkeypatch):
    monkeypatch.setattr("runtime.capabilities._usable_ram_bytes", lambda: None)
    monkeypatch.setattr("runtime.capabilities._cgroup_memory_limit", lambda: None)
    monkeypatch.setattr("runtime.capabilities._cgroup_memory_usage", lambda: None)

    class BrokenPsutil:
        @staticmethod
        def virtual_memory():
            raise RuntimeError("mock memory failure")

    capabilities = detect_capabilities(
        platform_system=lambda: "Linux",
        platform_machine=lambda: "riscv64",
        torch_module=None,
        psutil_module=BrokenPsutil,
    )
    assert capabilities["architecture"] == "riscv64"
    assert capabilities["ram_total_bytes"] is None
    assert capabilities["ram_available_bytes"] is None
    assert capabilities["effective_ram_bytes"] is None
    assert find_runtime_candidates(capabilities) == []
