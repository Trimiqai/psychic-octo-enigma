import hashlib
import sys
from types import SimpleNamespace

from pathlib import Path

import numpy as np
import pytest

from runtime.engine_fallback import EngineFallbackPlan
from runtime.model_compatibility import validate_pytorch_model
from runtime.model_compatibility import (
    model_compatibility_for_engine,
    validate_architecture_compatibility,
)
import runtime.model_compatibility as model_compatibility
import runtime.engine_discovery as engine_discovery


def test_fallback_stops_at_first_real_validation(monkeypatch):
    candidates = [
        {"id": "candidate-a", "engine": "onnx", "inference_verified": True},
        {"id": "candidate-b", "engine": "cpu", "inference_verified": True},
    ]
    calls = []

    def activator(candidate):
        calls.append(("activate", candidate["id"]))

    def validator(candidate):
        calls.append(("validate", candidate["id"]))
        return candidate["id"] == "candidate-b"

    result = EngineFallbackPlan(candidates).run(validator, activator=activator)

    assert result["selected"]["id"] == "candidate-b"
    assert result["attempted"] == ["candidate-a", "candidate-b"]
    assert calls == [
        ("activate", "candidate-a"),
        ("validate", "candidate-a"),
        ("activate", "candidate-b"),
        ("validate", "candidate-b"),
    ]
    assert "candidate-a" in result["failure_reasons"]


def test_fallback_records_failure_without_claiming_success():
    plan = EngineFallbackPlan([
        {"id": "missing-runtime", "engine": "onnx", "inference_verified": True}
    ])

    def validator(_candidate):
        raise RuntimeError("provider unavailable")

    result = plan.run(validator)

    assert result["selected"] is None
    assert "provider unavailable" in result["failure_reasons"]["missing-runtime"]
    assert result["attempted"] == ["missing-runtime"]


def test_generic_boolean_fallback_rejects_unverified_inference():
    calls = []
    plan = EngineFallbackPlan([{"id": "unverified", "engine": "cpu"}])

    result = plan.run(lambda _candidate: calls.append("validated") or True)

    assert result["selected"] is None
    assert calls == []
    assert "real inference validation" in result["failure_reasons"]["unverified"]


def test_model_compatibility_interface_requires_checksum(tmp_path):
    missing = validate_pytorch_model(weights_path=tmp_path / "missing.pth")
    assert missing["checksum_verified"] is False
    assert missing["model_load_verified"] is False
    assert missing["inference_validated"] is False


def test_model_compatibility_interface_accepts_mocked_inference_callback(tmp_path, monkeypatch):
    weights = tmp_path / "model.pth"
    weights.write_bytes(b"x")
    expected = hashlib.sha256(b"x").hexdigest()
    monkeypatch.setattr(model_compatibility, "MODEL_SHA256", expected)
    checksum = tmp_path / "model.pth.sha256"
    checksum.write_text(expected, encoding="ascii")

    def inference_validation(path: Path):
        assert path == weights
        return True

    result = validate_pytorch_model(
        weights_path=weights,
        model_load_validate=lambda _path: True,
        infer_validate=inference_validation,
    )
    assert result["checksum_verified"] is True
    assert result["model_load_verified"] is True
    assert result["model_loaded"] is True
    assert result["inference_validated"] is True


def test_model_loading_failure_prevents_inference(tmp_path, monkeypatch):
    weights = tmp_path / "model.pth"
    weights.write_bytes(b"x")
    expected = hashlib.sha256(b"x").hexdigest()
    monkeypatch.setattr(model_compatibility, "MODEL_SHA256", expected)
    (tmp_path / "model.pth.sha256").write_text(expected, encoding="ascii")
    inference_calls = []

    result = validate_pytorch_model(
        weights_path=weights,
        model_load_validate=lambda _path: False,
        infer_validate=lambda path: inference_calls.append(path) or True,
    )

    assert result["model_loaded"] is False
    assert result["model_load_verified"] is False
    assert result["inference_validated"] is False
    assert result["file_exists"] is True
    assert result["checksum_verified"] is True
    assert result["architecture_compatible"] is False
    assert inference_calls == []


def test_model_load_success_with_inference_failure_keeps_load_state(tmp_path, monkeypatch):
    weights = tmp_path / "model.pth"
    weights.write_bytes(b"x")
    expected = hashlib.sha256(b"x").hexdigest()
    monkeypatch.setattr(model_compatibility, "MODEL_SHA256", expected)
    (tmp_path / "model.pth.sha256").write_text(expected, encoding="ascii")

    def fail_inference(_path):
        raise RuntimeError("inference failed")

    result = validate_pytorch_model(
        weights_path=weights,
        model_load_validate=lambda _path: True,
        infer_validate=fail_inference,
    )

    assert result["model_loaded"] is True
    assert result["model_load_verified"] is True
    assert result["inference_validated"] is False
    assert result["file_exists"] is True
    assert result["checksum_verified"] is True
    assert result["architecture_compatible"] is False
    assert result["inference_error"] == "RuntimeError: inference failed"


def test_model_load_and_inference_success_are_reported_independently(tmp_path, monkeypatch):
    weights = tmp_path / "model.pth"
    weights.write_bytes(b"x")
    expected = hashlib.sha256(b"x").hexdigest()
    monkeypatch.setattr(model_compatibility, "MODEL_SHA256", expected)
    (tmp_path / "model.pth.sha256").write_text(expected, encoding="ascii")

    result = validate_pytorch_model(
        weights_path=weights,
        model_load_validate=lambda _path: True,
        infer_validate=lambda _path: True,
    )

    assert result["model_loaded"] is True
    assert result["model_load_verified"] is True
    assert result["inference_validated"] is True
    assert result["file_exists"] is True
    assert result["checksum_verified"] is True
    assert result["architecture_compatible"] is False


def test_model_load_exception_leaves_all_load_and_inference_states_false(
    tmp_path, monkeypatch
):
    weights = tmp_path / "model.pth"
    weights.write_bytes(b"x")
    expected = hashlib.sha256(b"x").hexdigest()
    monkeypatch.setattr(model_compatibility, "MODEL_SHA256", expected)
    (tmp_path / "model.pth.sha256").write_text(expected, encoding="ascii")

    def fail_loading(_path):
        raise RuntimeError("load failed")

    result = validate_pytorch_model(
        weights_path=weights,
        model_load_validate=fail_loading,
        infer_validate=lambda _path: True,
    )

    assert result["model_loaded"] is False
    assert result["model_load_verified"] is False
    assert result["inference_validated"] is False
    assert result["model_load_error"] == "RuntimeError: load failed"


def test_discovery_reports_missing_optional_packages(monkeypatch):
    monkeypatch.setattr(engine_discovery.importlib.util, "find_spec", lambda _name: None)
    mock_torch = SimpleNamespace(
        __version__="mock-torch",
        cuda=SimpleNamespace(
            is_available=lambda: False,
        ),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    discovery = engine_discovery.discover_engines(torch_module=mock_torch)
    onnx = next(record for record in discovery["engines"] if record["name"] == "ONNX Runtime")
    openvino = next(record for record in discovery["engines"] if record["name"] == "OpenVINO")
    assert onnx["installed"] is False
    assert openvino["installed"] is False


def test_installed_onnx_without_provider_is_unavailable(monkeypatch):
    monkeypatch.setattr(
        engine_discovery.importlib.util,
        "find_spec",
        lambda name: object() if name == "onnxruntime" else None,
    )
    fake_ort = SimpleNamespace(
        __version__="mock-ort",
        get_available_providers=lambda: ["CPUExecutionProvider"],
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    discovery = engine_discovery._probe_onnxruntime()
    cuda = next(record for record in discovery if record["name"] == "ONNX Runtime CUDA")
    assert cuda["installed"] is True
    assert cuda["available"] is False
    assert "CUDA" in cuda["failure_reason"]


def test_real_inference_fallback_cleanup_and_active_resource(monkeypatch):
    cleaned = []
    calls = []

    candidates = [{"id": "failed", "name": "failed"}, {"id": "active", "name": "active"}]

    def initializer(candidate):
        calls.append(("initialize", candidate["id"]))
        if candidate["id"] == "failed":
            return object()
        return object()

    def validator(resource, candidate):
        calls.append(("validate", candidate["id"]))
        if candidate["id"] == "active":
            return {"success": True, "inference_verified": True, "output_valid": True}
        return {"success": False, "inference_verified": False, "output_valid": False}

    def cleanup(resource, candidate):
        cleaned.append(candidate["id"])

    result = EngineFallbackPlan(candidates).run_real_inference(initializer, validator, cleanup)

    assert result["selected"]["id"] == "active"
    assert cleaned == ["failed"]
    assert "failed" in result["failure_reasons"]
    assert calls == [
        ("initialize", "failed"),
        ("validate", "failed"),
        ("initialize", "active"),
        ("validate", "active"),
    ]


def test_real_inference_fallback_records_initialization_failure():
    def initializer(_candidate):
        raise RuntimeError("failed to initialize")

    result = EngineFallbackPlan([{"id": "bad"}]).run_real_inference(
        initializer,
        lambda _resource, _candidate: {
            "success": True,
            "inference_verified": True,
            "output_valid": True,
        },
        lambda _resource, _candidate: None,
    )
    assert result["selected"] is None
    assert "failed to initialize" in result["failure_reasons"]["bad"]


def test_cleanup_failure_is_recorded_once_and_active_resource_is_preserved():
    cleaned = []

    candidates = [{"id": "failed", "name": "failed"}, {"id": "active", "name": "active"}]

    def cleanup(_resource, candidate):
        cleaned.append(candidate["id"])
        if candidate["id"] == "failed":
            raise RuntimeError("cleanup failed")

    def initializer(candidate):
        return object()

    def validator(resource, candidate):
        del resource
        if candidate["id"] == "active":
            return {"success": True, "inference_verified": True, "output_valid": True}
        return {"success": False, "inference_verified": False, "output_valid": False}

    result = EngineFallbackPlan(candidates).run_real_inference(initializer, validator, cleanup)

    assert result["selected"]["id"] == "active"
    assert cleaned == ["failed"]
    assert "cleanup failed" in result["failure_reasons"]["failed"]


def test_real_inference_rejects_invalid_output():
    def validator(_resource, _candidate):
        return {
            "success": False,
            "inference_verified": True,
            "output_valid": False,
        }

    result = EngineFallbackPlan([{"id": "invalid"}]).run_real_inference(
        lambda _candidate: object(),
        validator,
        lambda _resource, _candidate: None,
    )
    assert result["selected"] is None
    assert "explicit successful real inference validation" in result["failure_reasons"]["invalid"]


def test_real_inference_rejects_boolean_validator():
    result = EngineFallbackPlan([{"id": "boolean"}]).run_real_inference(
        lambda _candidate: object(),
        lambda _resource, _candidate: True,
        lambda _resource, _candidate: None,
    )
    assert result["selected"] is None
    assert "explicit result" in result["failure_reasons"]["boolean"]


def test_model_format_is_rejected_for_non_pytorch_engine():
    result = model_compatibility_for_engine("ONNX Runtime CPU", "CPU", "x86_64")
    assert result["compatible"] is False
    assert result["conversion_required"] is True
    assert result["conversion_status"] == "not-supported-in-stage-2"


def test_model_verification_states_are_independent(tmp_path):
    missing = validate_pytorch_model(weights_path=tmp_path / "missing.pth")
    assert missing["file_exists"] is False
    assert missing["checksum_verified"] is False
    assert missing["architecture_compatible"] is False
    assert missing["model_loaded"] is False
    assert missing["model_load_verified"] is False
    assert missing["inference_validated"] is False


def test_file_exists_does_not_verify_checksum(tmp_path):
    weights = tmp_path / "model.pth"
    weights.write_bytes(b"x")

    result = validate_pytorch_model(
        weights_path=weights,
        engine_name="PyTorch CPU",
        provider="CPU",
        architecture="x86_64",
        operating_system="linux",
    )

    assert result["file_exists"] is True
    assert result["checksum_verified"] is False
    assert result["architecture_compatible"] is True
    assert result["model_loaded"] is False
    assert result["model_load_verified"] is False
    assert result["inference_validated"] is False


def test_checksum_success_without_architecture_validation(tmp_path, monkeypatch):
    weights = tmp_path / "model.pth"
    weights.write_bytes(b"x")
    expected = hashlib.sha256(b"x").hexdigest()
    monkeypatch.setattr(model_compatibility, "MODEL_SHA256", expected)
    (tmp_path / "model.pth.sha256").write_text(expected, encoding="ascii")

    result = validate_pytorch_model(weights_path=weights)
    assert result["file_exists"] is True
    assert result["checksum_verified"] is True
    assert result["architecture_compatible"] is False


def test_architecture_compatibility_does_not_depend_on_checksum(tmp_path, monkeypatch):
    weights = tmp_path / "model.pth"
    weights.write_bytes(b"x")
    monkeypatch.setattr(model_compatibility, "MODEL_SHA256", "0" * 64)
    (tmp_path / "model.pth.sha256").write_text("0" * 64, encoding="ascii")

    result = validate_pytorch_model(
        weights_path=weights,
        engine_name="PyTorch CPU",
        provider="CPU",
        architecture="x86_64",
        operating_system="linux",
    )

    assert result["file_exists"] is True
    assert result["checksum_verified"] is False
    assert result["architecture_compatible"] is True
    assert result["model_loaded"] is False
    assert result["model_load_verified"] is False
    assert result["inference_validated"] is False


def test_explicit_architecture_validation_then_success():
    assert validate_architecture_compatibility(
        "PyTorch CPU", "CPU", "x86_64", "linux"
    ) is True
    assert validate_architecture_compatibility(
        "ONNX Runtime CPU", "CPU", "x86_64", "linux"
    ) is False
    assert validate_architecture_compatibility(
        "PyTorch CPU", "CPU", "riscv64", "linux"
    ) is False


def test_failed_validation_reset_stale_states(tmp_path, monkeypatch):
    weights = tmp_path / "model.pth"
    weights.write_bytes(b"x")
    expected = hashlib.sha256(b"x").hexdigest()
    monkeypatch.setattr(model_compatibility, "MODEL_SHA256", expected)
    (tmp_path / "model.pth.sha256").write_text(expected, encoding="ascii")

    passed = validate_pytorch_model(
        weights_path=weights,
        model_load_validate=lambda _path: True,
        infer_validate=lambda _path: True,
        engine_name="PyTorch CPU",
        provider="CPU",
        architecture="x86_64",
        operating_system="linux",
    )
    assert passed["inference_validated"] is True
    assert passed["model_loaded"] is True

    failed = validate_pytorch_model(
        weights_path=weights,
        model_load_validate=lambda _path: True,
        infer_validate=lambda _path: False,
        engine_name="PyTorch CPU",
        provider="CPU",
        architecture="x86_64",
        operating_system="linux",
    )
    assert failed["checksum_verified"] is True
    assert failed["architecture_compatible"] is True
    assert failed["inference_validated"] is False
    assert failed["model_load_verified"] is True
    assert failed["model_loaded"] is True


def test_successful_inference_then_exception_resets_inference_state(tmp_path, monkeypatch):
    weights = tmp_path / "model.pth"
    weights.write_bytes(b"x")
    expected = hashlib.sha256(b"x").hexdigest()
    monkeypatch.setattr(model_compatibility, "MODEL_SHA256", expected)
    (tmp_path / "model.pth.sha256").write_text(expected, encoding="ascii")

    passed = validate_pytorch_model(
        weights_path=weights,
        model_load_validate=lambda _path: True,
        infer_validate=lambda _path: True,
        engine_name="PyTorch CPU",
        provider="CPU",
        architecture="x86_64",
        operating_system="linux",
    )
    assert passed["model_loaded"] is True
    assert passed["model_load_verified"] is True
    assert passed["inference_validated"] is True

    def fail_inference(_path):
        raise RuntimeError("subsequent inference failed")

    failed = validate_pytorch_model(
        weights_path=weights,
        model_load_validate=lambda _path: True,
        infer_validate=fail_inference,
        engine_name="PyTorch CPU",
        provider="CPU",
        architecture="x86_64",
        operating_system="linux",
    )
    assert failed["file_exists"] is True
    assert failed["checksum_verified"] is True
    assert failed["architecture_compatible"] is True
    assert failed["model_loaded"] is True
    assert failed["model_load_verified"] is True
    assert failed["inference_validated"] is False
    assert failed["inference_error"] == "RuntimeError: subsequent inference failed"


def test_successful_load_then_load_failure_resets_load_state(tmp_path, monkeypatch):
    weights = tmp_path / "model.pth"
    weights.write_bytes(b"x")
    expected = hashlib.sha256(b"x").hexdigest()
    monkeypatch.setattr(model_compatibility, "MODEL_SHA256", expected)
    (tmp_path / "model.pth.sha256").write_text(expected, encoding="ascii")

    passed = validate_pytorch_model(
        weights_path=weights,
        model_load_validate=lambda _path: True,
        infer_validate=lambda _path: True,
    )
    assert passed["model_loaded"] is True
    assert passed["model_load_verified"] is True
    assert passed["inference_validated"] is True

    failed = validate_pytorch_model(
        weights_path=weights,
        model_load_validate=lambda _path: False,
        infer_validate=lambda _path: True,
    )
    assert failed["file_exists"] is True
    assert failed["checksum_verified"] is True
    assert failed["architecture_compatible"] is False
    assert failed["model_loaded"] is False
    assert failed["model_load_verified"] is False
    assert failed["inference_validated"] is False


@pytest.mark.skipif(
    not Path("weights/RealESRGAN_x2plus.pth").is_file(),
    reason="RealESRGAN weights are not present in this checkout",
)
def test_real_pytorch_cpu_inference():
    from runtime.engine_discovery import validate_pytorch_cpu_inference

    result = validate_pytorch_cpu_inference()
    assert result["inference_verified"] is True
    assert result["device"] == "cpu"
    assert result["output_shape"] == [32, 32, 3]


def test_production_cuda_selection_requires_discovery(monkeypatch):
    import ai.device_manager as device_manager
    import runtime.engine_discovery as engine_discovery

    monkeypatch.setattr(device_manager, "torch", SimpleNamespace(
        cuda=SimpleNamespace(),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        set_num_threads=lambda _count: None,
    ))
    monkeypatch.setattr(device_manager, "DEVICE", "cuda")
    monkeypatch.setattr(
        device_manager,
        "detect_device",
        lambda: {"gpu": {"api": "CUDA"}},
    )
    monkeypatch.setattr(device_manager, "_cuda_runs_inference", lambda: True)
    monkeypatch.setattr(
        engine_discovery,
        "get_discovery_snapshot",
        lambda: {"engines": []},
    )

    assert device_manager.select_device() == "cpu"


def test_production_cuda_selection_accepts_discovered_available_candidate(monkeypatch):
    import ai.device_manager as device_manager
    import runtime.engine_discovery as engine_discovery

    monkeypatch.setattr(device_manager, "torch", SimpleNamespace(
        cuda=SimpleNamespace(),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    ))
    monkeypatch.setattr(device_manager, "DEVICE", "cuda")
    monkeypatch.setattr(
        device_manager,
        "detect_device",
        lambda: {"gpu": {"api": "CUDA"}},
    )
    monkeypatch.setattr(device_manager, "_cuda_runs_inference", lambda: True)
    monkeypatch.setattr(
        engine_discovery,
        "get_discovery_snapshot",
        lambda: {"engines": [{
            "name": "PyTorch CUDA",
            "installed": True,
            "available": True,
            "compatible": True,
        }]},
    )

    assert device_manager.select_device() == "cuda"
