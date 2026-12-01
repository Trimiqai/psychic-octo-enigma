import hashlib

import pytest

import ai.model_loader as model_loader


def test_rejects_untrusted_model_even_when_sidecar_matches(tmp_path, monkeypatch):
    weights = tmp_path / "model.pth"
    payload = b"x" * 1_000_001
    weights.write_bytes(payload)
    checksum = tmp_path / "model.pth.sha256"
    checksum.write_text(hashlib.sha256(payload).hexdigest(), encoding="ascii")
    monkeypatch.setattr(model_loader, "WEIGHTS_PATH", weights)
    monkeypatch.setattr(model_loader, "CHECKSUM_PATH", checksum)

    with pytest.raises(RuntimeError, match="SHA-256"):
        model_loader.load_packaged_weights()
