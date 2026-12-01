from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import ai.realesrgan_engine as realesrgan_engine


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
