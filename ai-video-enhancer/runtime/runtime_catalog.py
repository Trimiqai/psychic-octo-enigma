RUNTIME_CATALOG = {
    "linux-x86_64-cpu": {
        "platform": "linux",
        "architecture": "x86_64",
        "engine": "pytorch",
        "provider": "cpu",
        "model_format": "pytorch-checkpoint",
        "model": "RealESRGAN_x2plus",
        "status": "verified",
        "python": "3.12.3",
        "torch": "2.5.1+cpu",
        "torchvision": "0.20.1+cpu",
        "native_libraries": ["FFmpeg 7.0.2", "FFprobe 7.0.2", "OpenCV 4.10.0 headless"],
        "release_tag": "linux-x86_64-cpu-v1",
        "checksum_url": "https://github.com/kadirjatu/psychic-octo-enigma/releases/download/linux-x86_64-cpu-v1/ai-video-enhancer-linux-x86_64-cpu.tar.gz.sha256",
        "hardware_validation": "tested-cpu-only",
        "activation": "prepackaged",
    }
}


def find_runtime_candidates(capabilities: dict) -> list[dict]:
    candidates = []
    platform_name = capabilities.get("operating_system")
    architecture = capabilities.get("architecture")
    for key, entry in RUNTIME_CATALOG.items():
        if entry["platform"] == platform_name and entry["architecture"] == architecture:
            candidates.append({"id": key, **entry})
    return candidates


def catalog_status() -> dict:
    return {
        "verified_targets": [
            key for key, entry in RUNTIME_CATALOG.items()
            if entry["status"] == "verified"
        ],
        "catalogue_entries": RUNTIME_CATALOG,
        "unverified_targets": [
            "windows-x64", "windows-arm64", "linux-arm64", "macos-intel",
            "macos-arm64", "android-arm64", "onnx-runtime",
            "directml", "cuda", "mps", "coreml", "nnapi", "vulkan", "openvino",
            "tensorrt", "qnn", "execuTorch",
        ],
    }
