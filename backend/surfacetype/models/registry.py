"""Chooses the best available implementation of each model, once, at first use."""

from __future__ import annotations

import logging
import threading

from ..config import Settings
from .base import GeometryEstimator, Segmenter
from .classic import ClassicGeometry, ClassicSegmenter

log = logging.getLogger(__name__)


def resolve_device(pref: str) -> str:
    if pref != "auto":
        return pref
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


class ModelRegistry:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.Lock()
        self._geometry: GeometryEstimator | None = None
        self._segmenter: Segmenter | None = None
        self.status: dict[str, str] = {}

    def geometry(self) -> GeometryEstimator:
        with self._lock:
            if self._geometry is None:
                self._geometry = self._load_geometry()
            return self._geometry

    def segmenter(self) -> Segmenter:
        with self._lock:
            if self._segmenter is None:
                self._segmenter = self._load_segmenter()
            return self._segmenter

    def _load_geometry(self) -> GeometryEstimator:
        choice = self.settings.geometry
        if choice in ("auto", "moge"):
            try:
                from .moge_adapter import MoGeGeometry

                device = resolve_device(self.settings.device)
                name = self.settings.moge_model
                if name == "auto":
                    name = "microsoft/moge-2-vitl-normal" if device == "cuda" else "microsoft/moge-2-vits-normal"
                tokens = self.settings.moge_tokens or (None if device == "cuda" else 1200)
                _use_all_cores()
                g = MoGeGeometry(device, name, tokens)
                self.status["geometry"] = f"{g.name} on {g.device}"
                return g
            except Exception as exc:
                if choice == "moge":
                    raise
                self.status["geometry"] = f"classic fallback ({type(exc).__name__}: {exc})"
                log.warning("MoGe unavailable, using classical geometry: %s", exc)
        else:
            self.status["geometry"] = "classic (configured)"
        return ClassicGeometry()

    def _load_segmenter(self) -> Segmenter:
        choice = self.settings.segmenter
        device = resolve_device(self.settings.device)
        if choice == "auto":
            # SAM 3 needs a GPU to be usable; SAM 2.1 tiny is fine on a laptop CPU.
            order = ["sam3", "sam2"] if device == "cuda" else ["sam2"]
        elif choice == "classic":
            order = []
        else:
            order = [choice]
        errors = []
        for name in order:
            try:
                if name == "sam3":
                    from .sam3_adapter import Sam3Segmenter

                    s = Sam3Segmenter(device, self.settings.sam3_checkpoint)
                else:
                    from .sam2_adapter import Sam2Segmenter

                    _use_all_cores()
                    s = Sam2Segmenter(device, self.settings.sam2_model)
                self.status["segmenter"] = f"{s.name} on {device}"
                return s
            except Exception as exc:
                if choice != "auto":
                    raise
                errors.append(f"{name}: {type(exc).__name__}: {exc}")
                log.warning("%s unavailable: %s", name, exc)
        self.status["segmenter"] = "classic fallback" + (f" ({'; '.join(errors)})" if errors else " (configured)")
        return ClassicSegmenter()


def _use_all_cores() -> None:
    try:
        import os

        import torch

        torch.set_num_threads(max(1, os.cpu_count() or 1))
    except ImportError:
        pass
