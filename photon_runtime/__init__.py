"""Superlog Photon 1.0 CPU runtime: raw log lines in -> alerts + suspect templates out."""

from .detector import PhotonDetector, Suspect, WindowResult
from .masker import Masker, build_masker
from .model import PhotonModel

__version__ = "1.0.0"
__all__ = ["PhotonDetector", "PhotonModel", "Masker", "build_masker", "Suspect", "WindowResult", "__version__"]
