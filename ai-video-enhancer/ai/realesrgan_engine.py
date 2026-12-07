import gc
import logging
import os
from pathlib import Path
import threading
import sys
import types

import cv2
import numpy as np
try:
    import torch
except ImportError as exc:
    raise RuntimeError("PyTorch is required; run start.sh/start.bat to prepare the runtime") from exc
import torchvision.transforms.functional as torchvision_functional

# BasicSR 1.4.2 references an API removed by newer torchvision releases.
if "torchvision.transforms.functional_tensor" not in sys.modules:
    compatibility_module = types.ModuleType(
        "torchvision.transforms.functional_tensor"
    )
    compatibility_module.rgb_to_grayscale = (
        torchvision_functional.rgb_to_grayscale
    )
    sys.modules["torchvision.transforms.functional_tensor"] = compatibility_module

from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer

from ai.device_manager import configure_torch, select_device
from ai.model_loader import load_packaged_weights
from config import TILE_PAD, TILE_SIZE

log = logging.getLogger(__name__)


def validate_real_esrgan_probe(device: str, probe: object) -> None:
    if probe is None:
        raise RuntimeError(f"{device} model validation returned no output")
    if getattr(probe, "ndim", None) != 3:
        raise RuntimeError(f"{device} model validation returned invalid output rank")
    if tuple(getattr(probe, "shape", ())) != (32, 32, 3):
        raise RuntimeError(f"{device} model validation returned invalid output shape")
    try:
        if not np.isfinite(probe).all():
            raise RuntimeError(f"{device} model validation returned non-finite output")
    except TypeError as exc:
        raise RuntimeError(f"{device} model validation returned invalid output values") from exc
    if getattr(probe, "dtype", None) != np.dtype(np.uint8):
        raise RuntimeError(f"{device} model validation returned invalid output dtype")


class RealESRGANEngine:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._upsampler = None
            cls._instance.device = None
            cls._instance.requested_device = None
            cls._instance.fallback_from = None
            cls._instance.model_loaded = False
            cls._instance.model_load_verified = False
            cls._instance.inference_validated = False
            cls._instance._inference_lock = threading.RLock()
        return cls._instance

    def load(self, tile_size: int | None = None) -> None:
        with self._inference_lock:
            self._load(tile_size)

    def _load(self, tile_size: int | None = None) -> None:
        if self._upsampler is not None:
            return

        self.model_loaded = False
        self.model_load_verified = False
        self.inference_validated = False
        weights = load_packaged_weights()
        if weights.stat().st_size <= 1_000_000:
            raise RuntimeError("RealESRGAN_x2plus weights failed verification")

        requested_device = select_device()
        self.requested_device = requested_device
        try:
            self._upsampler = self._initialize_backend(
                requested_device, weights, tile_size
            )
            self.device = requested_device
        except RuntimeError as exc:
            if requested_device == "cpu":
                raise
            log.warning(
                "Real-ESRGAN inference validation failed on %s; trying CPU: %s",
                requested_device,
                exc,
            )
            self._release_backend()
            self._upsampler = self._initialize_backend("cpu", weights, tile_size)
            self.device = "cpu"
            self.fallback_from = requested_device
        log.info("Loaded RealESRGAN_x2plus on %s", self.device)

    def _initialize_backend(
        self, device: str, weights: Path, tile_size: int | None
    ) -> RealESRGANer:
        self.model_loaded = False
        self.model_load_verified = False
        self.inference_validated = False
        termux_policy = self._termux_processing_policy()
        if termux_policy is not None and device != "cpu":
            raise RuntimeError("Termux ARM64 inference is restricted to CPU")
        configure_torch(device)
        if termux_policy is not None:
            torch.set_num_threads(max(1, int(termux_policy["cpu_threads"])))
            selected_tile_size = min(
                tile_size or TILE_SIZE,
                int(termux_policy["tile_size"]),
            )
        else:
            selected_tile_size = tile_size or TILE_SIZE
        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
            scale=2,
        )
        upsampler = RealESRGANer(
            scale=2,
            model_path=str(weights),
            model=model,
            tile=selected_tile_size,
            tile_pad=TILE_PAD,
            pre_pad=10,
            half=False,
            device=self._device_object(device),
        )
        self.model_loaded = True
        self.model_load_verified = True
        self.inference_validated = False
        probe, _ = upsampler.enhance(np.zeros((16, 16, 3), dtype=np.uint8), outscale=2)
        validate_real_esrgan_probe(device, probe)
        self.inference_validated = True
        del probe
        return upsampler

    @staticmethod
    def _termux_processing_policy():
        if os.environ.get("TERMUX_ARM64") != "1":
            return None
        from runtime.termux_adapter import get_termux_processing_policy

        return get_termux_processing_policy()

    @staticmethod
    def _device_object(device: str):
        if device == "directml":
            import torch_directml

            return torch_directml.device()
        return torch.device(device)

    def _release_backend(self) -> None:
        self._upsampler = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

    def enhance_array(self, image: np.ndarray, tile_size: int | None = None) -> np.ndarray:
        with self._inference_lock:
            termux_policy = self._termux_processing_policy()
            if termux_policy is not None:
                tile_size = min(
                    tile_size or int(termux_policy["tile_size"]),
                    int(termux_policy["tile_size"]),
                )
            if self._upsampler is None:
                self.load(tile_size)
            upsampler = self._upsampler
            original_pre_pad = upsampler.pre_pad
            original_tile = upsampler.tile_size
            if tile_size is not None:
                upsampler.tile_size = tile_size
            upsampler.pre_pad = min(original_pre_pad, max(min(image.shape[:2]) - 1, 0))
            try:
                try:
                    with torch.inference_mode():
                        output, _ = upsampler.enhance(image, outscale=2)
                    return output
                except RuntimeError as exc:
                    if self.device == "cpu":
                        if "out of memory" in str(exc).lower():
                            raise RuntimeError("AI processing ran out of memory") from exc
                        raise
                    failed_device = self.device
                    log.warning(
                        "Inference failed on %s; retrying this image on CPU: %s",
                        failed_device,
                        exc,
                    )
                    weights = load_packaged_weights()
                    self._release_backend()
                    self._upsampler = self._initialize_backend("cpu", weights, None)
                    if tile_size is not None:
                        self._upsampler.tile_size = tile_size
                    self._upsampler.pre_pad = min(
                        self._upsampler.pre_pad,
                        max(min(image.shape[:2]) - 1, 0),
                    )
                    self.device = "cpu"
                    self.fallback_from = failed_device
                    with torch.inference_mode():
                        output, _ = self._upsampler.enhance(image, outscale=2)
                    return output
            finally:
                if self._upsampler is upsampler:
                    upsampler.pre_pad = original_pre_pad
                    upsampler.tile_size = original_tile

    def enhance_frame(self, frame_path: Path, tile_size: int | None = None) -> object:
        if self._upsampler is None:
            self.load(tile_size)
        image = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Failed to read frame: {frame_path}")
        output = self.enhance_array(image, tile_size)
        del image
        gc.collect()
        return output

    def enhance_image(self, image: np.ndarray) -> np.ndarray:
        if image is None or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a decoded 3-channel color image")
        return self.enhance_array(image)
