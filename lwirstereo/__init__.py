"""LWIR stereo with a frozen FoundationStereo model (WACV 2027, LWIR Stereo in Logistics)."""
from .dataset import Scene
from .frontend import FrontendConfig, prepare, run_frontend

__all__ = ["Scene", "FrontendConfig", "prepare", "run_frontend"]
