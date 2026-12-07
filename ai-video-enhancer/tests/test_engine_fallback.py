from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import ai.realesrgan_engine as realesrgan_engine
from ai.realesrgan_engine import validate_real_esrgan_probe


class FailingAccelerator:
    pre_pad = 10
    tile_size = 128

    def enhance(self, _image, outscale):
        raise RuntimeError("simulated accelerator failure")


class CpuUpsampler:
    pre_pad = 10
    tile_size = 128

    def enhance(self, image, outscale):
        return np.zeros((image.shape[0] * outscale, image.shape[1] * outscale, 3), dtype=np.uint8), None


def test_accelerator_inference_failure_retries_on_cpu(monkeypatch):
    monkeypatch.setattr(realesrgan_engine, "load_packaged_weights", lambda: Path("weights.pth"))
    engine = realesrgan_engine.RealESRGANEngine()
    engine.device = "cuda"
    engine._upsampler = FailingAccelerator()
    monkeypatch.setattr(engine, "_release_backend", lambda: None)
    monkeypatch.setattr(
        engine,
        "_initialize_backend",
        lambda device, _weights, _tile_size: CpuUpsampler() if device == "cpu" else None,
    )

    result = engine.enhance_array(np.zeros((12, 10, 3), dtype=np.uint8))

    assert result.shape == (24, 20, 3)
    assert engine.device == "cpu"
    assert engine.fallback_from == "cuda"


def test_startup_probe_separates_model_load_from_inference(monkeypatch):
    engine = realesrgan_engine.RealESRGANEngine()
    engine.model_loaded = False
    engine.model_load_verified = False
    engine.inference_validated = True
    engine._upsampler = None
    monkeypatch.setattr(realesrgan_engine, "configure_torch", lambda _device: None)
    monkeypatch.setattr(realesrgan_engine, "RRDBNet", lambda **_kwargs: object())

    class LoadedButProbeFails:
        def __init__(self, **_kwargs):
            pass

        def enhance(self, _image, outscale):
            del outscale
            raise RuntimeError("probe failed")

    monkeypatch.setattr(realesrgan_engine, "RealESRGANer", LoadedButProbeFails)
    monkeypatch.setattr(engine, "_device_object", lambda _device: object())

    with pytest.raises(RuntimeError, match="probe failed"):
        engine._initialize_backend("cpu", Path("weights.pth"), None)

    assert engine.model_loaded is True
    assert engine.model_load_verified is True
    assert engine.inference_validated is False


def test_load_failure_resets_all_runtime_states(monkeypatch):
    engine = realesrgan_engine.RealESRGANEngine()
    engine.model_loaded = True
    engine.model_load_verified = True
    engine.inference_validated = True
    engine._upsampler = None
    monkeypatch.setattr(
        realesrgan_engine,
        "load_packaged_weights",
        lambda: (_ for _ in()).throw(RuntimeError("model load failed")),
    )

    with pytest.raises(RuntimeError, match="model load failed"):
        engine._load()

    assert engine.model_loaded is False
    assert engine.model_load_verified is False
    assert engine.inference_validated is False


def test_real_esrgan_probe_accepts_valid_output():
    output = np.zeros((32, 32, 3), dtype=np.uint8)
    validate_real_esrgan_probe("cpu", output)


@pytest.mark.parametrize(
    ("output", "message"),
    [
        (np.zeros((31, 32, 3), dtype=np.uint8), "invalid output shape"),
        (np.zeros((32, 32, 1), dtype=np.uint8), "invalid output shape"),
        (np.zeros((32, 32, 3), dtype=np.float32), "invalid output dtype"),
        (np.full((32, 32, 3), np.nan, dtype=np.float32), "non-finite output"),
    ],
)
def test_real_esrgan_probe_rejects_invalid_output(output, message):
    with pytest.raises(RuntimeError, match=message):
        validate_real_esrgan_probe("cpu", output)


def test_real_esrgan_probe_rejects_inf_output():
    output = np.full((32, 32, 3), np.inf, dtype=np.float32)
    with pytest.raises(RuntimeError, match="non-finite output"):
        validate_real_esrgan_probe("cpu", output)
