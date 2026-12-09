# Termux-only minimal package initializer.
# The upstream RRDBNet implementation is imported from the exact vendored file.
from .archs.rrdbnet_arch import RRDBNet

__version__ = "1.4.2"
__all__ = ["RRDBNet"]
