import gc
import logging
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


class RealESRGANEngine:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._upsampler = None
            cls._instance.device = None
            cls._instance.requested_device = None
            cls._instance.fallback_from = None
            cls._instance._inference_lock = threading.RLock()
        return cls._instance

    def load(self, tile_size: int | None = None) -> None:
        with self._inference_lock:
            self._load(tile_size)

    def _load(self, tile_size: int | None = None) -> None:
        if self._upsampler is not None:
            return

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
        configure_torch(device)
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
            tile=tile_size or TILE_SIZE,
            tile_pad=TILE_PAD,
            pre_pad=10,
            half=False,
            device=self._device_object(device),
        )
        probe, _ = upsampler.enhance(np.zeros((16, 16, 3), dtype=np.uint8), outscale=2)
        if probe.shape[:2] != (32, 32):
            raise RuntimeError(f"{device} model validation returned an invalid output shape")
        del probe
        return upsampler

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
