import importlib
import sys
from pathlib import Path

VENDOR = Path(__file__).resolve().parents[1] / "vendor"
sys.path.insert(0, str(VENDOR))

from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer
import yaml


def _assert_vendor_source(module):
    source = Path(module.__file__).resolve()
    assert source.is_relative_to(VENDOR.resolve()), (
        f"{module.__name__} resolved outside bundle vendor: {source}"
    )
    print(f"{module.__name__}.__file__={source}")
    print(f"{module.__name__}.__version__={getattr(module, '__version__', 'unavailable')}")


def test_required_imports_resolve_only_from_bundle():
    basicsr_arch_module = importlib.import_module("basicsr.archs.rrdbnet_arch")
    realesrgan_module = importlib.import_module("realesrgan.utils")
    for module in (
        importlib.import_module("basicsr"),
        importlib.import_module("basicsr.archs"),
        basicsr_arch_module,
        importlib.import_module("basicsr.utils"),
        importlib.import_module("basicsr.utils.registry"),
        importlib.import_module("realesrgan"),
        realesrgan_module,
        yaml,
    ):
        _assert_vendor_source(module)

    assert RRDBNet.__module__ == "basicsr.archs.rrdbnet_arch"
    assert RealESRGANer.__module__ == "realesrgan.utils"
    print(f"RRDBNet source={Path(basicsr_arch_module.__file__).resolve()}")
    print(f"RealESRGANer source={Path(realesrgan_module.__file__).resolve()}")
