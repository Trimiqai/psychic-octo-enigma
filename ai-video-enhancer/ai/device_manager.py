import logging
import gc
import platform

try:
    import torch
except ImportError:
    torch = None

from config import CPU_THREADS, DEVICE
from runtime.device_detector import detect_device

log = logging.getLogger(__name__)


def select_device() -> str:
    if DEVICE not in {"auto", "cpu", "cuda", "mps", "directml"}:
        raise ValueError("DEVICE must be one of: auto, cpu, cuda, mps, directml")
    if torch is None:
        return "cpu"
    report = detect_device()
    from runtime.engine_discovery import get_discovery_snapshot
    try:
        discovery = get_discovery_snapshot()
        discovered = {
            (record.get("name") or "").lower(): record
            for record in discovery.get("engines", [])
        }
    except Exception:
        discovered = {}

    def provider_available(name: str) -> bool:
        record = discovered.get(name)
        return bool(
            record
            and record.get("installed")
            and record.get("available")
            and record.get("compatible")
        )

    if DEVICE != "auto":
        if DEVICE == "cpu":
            return "cpu"
        if DEVICE == "cuda":
            available = (
                report["gpu"]["api"] == "CUDA"
                and provider_available("pytorch cuda")
                and _cuda_runs_inference()
            )
        elif DEVICE == "mps":
            available = (
                report["gpu"]["api"] == "MPS"
                and provider_available("pytorch mps")
                and _mps_runs_inference()
            )
        else:
            available = report["gpu"]["api"] == "DirectML" and _directml_runs_inference()
        if available:
            return DEVICE
        log.warning("%s requested but unavailable; falling back to CPU", DEVICE.upper())
        return "cpu"
    if (
        report["gpu"]["api"] == "CUDA"
        and provider_available("pytorch cuda")
        and _cuda_runs_inference()
    ):
        return "cuda"
    if report["gpu"]["api"] == "MPS":
        try:
            if (
                provider_available("pytorch mps")
                and torch.backends.mps.is_available()
                and _mps_runs_inference()
            ):
                return "mps"
        except (AttributeError, RuntimeError):
            pass
    if report["gpu"]["api"] == "DirectML" and platform.system() == "Windows":
        return "directml"
    return "cpu"


def _cuda_runs_inference() -> bool:
    tensor = None
    try:
        if not torch.cuda.is_available():
            return False
        tensor = torch.ones((1,), device="cuda")
        return bool((tensor + tensor).item() == 2)
    except (RuntimeError, AssertionError):
        return False
    finally:
        del tensor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _mps_runs_inference() -> bool:
    if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
        return False
    try:
        tensor = torch.ones((1,), device="mps")
        result = bool((tensor + tensor).item() == 2)
        del tensor
        gc.collect()
        return result
    except (RuntimeError, AssertionError):
        return False


def _directml_runs_inference() -> bool:
    try:
        import torch_directml

        device = torch_directml.device()
        tensor = torch.ones((1,), device=device)
        return bool((tensor + tensor).item() == 2)
    except (ImportError, AttributeError, RuntimeError):
        return False


def configure_torch(device: str) -> None:
    if torch is None:
        raise RuntimeError("PyTorch is not installed")
    torch.set_num_threads(max(1, CPU_THREADS))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
