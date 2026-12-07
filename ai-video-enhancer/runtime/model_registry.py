from typing import Any

from ai.model_loader import MODEL_SHA256, WEIGHTS_PATH


MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "RealESRGAN_x2plus": {
        "architecture": "RRDBNet",
        "format": "PyTorch checkpoint",
        "scale": 2,
        "weights": WEIGHTS_PATH,
        "supported_engines": ["cpu", "cuda", "mps", "directml"],
        "required_dependencies": ["torch", "torchvision", "basicsr", "realesrgan"],
        "input_constraints": "BGR/OpenCV image, tile configurable",
        "output_constraints": "2x BGR/OpenCV image",
        "sha256": MODEL_SHA256,
        "checksum_file": str(WEIGHTS_PATH) + ".sha256",
        "runtime_validation_required": True,
        "source": "https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.1",
        "memory_requirements": "Runtime-dependent; tile size controls memory use",
        "compatibility_validation": "runtime/model_compatibility.validate_pytorch_model",
    },
}
