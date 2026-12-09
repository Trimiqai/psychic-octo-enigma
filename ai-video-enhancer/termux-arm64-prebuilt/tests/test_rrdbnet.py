import sys
from pathlib import Path

VENDOR = Path(__file__).resolve().parents[1] / "vendor"
sys.path.insert(0, str(VENDOR))


def test_rrdbnet_architecture():
    try:
        from basicsr.archs.rrdbnet_arch import RRDBNet
    except ImportError as exc:
        raise RuntimeError("PyTorch is not available in the test environment") from exc

    model = RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=23,
        num_grow_ch=32,
        scale=2,
    )
    assert model.scale == 2
    assert model.conv_first is not None
