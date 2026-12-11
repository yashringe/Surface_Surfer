"""Model interfaces. Every learned model has a classical fallback behind the same interface,
so the service runs end to end on a laptop without a GPU (at lower quality)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class GeometryResult:
    """Per-pixel camera-space geometry, OpenCV convention (x right, y down, z forward), metres."""

    points: np.ndarray  # HxWx3 float32
    depth: np.ndarray  # HxW float32
    normals: np.ndarray  # HxWx3 float32, unit length, pointing towards the camera
    valid: np.ndarray  # HxW bool (sky and undefined pixels are False)
    intrinsics: np.ndarray  # 3x3 float64, pixel units
    confidence: np.ndarray  # HxW float32 in [0, 1]
    metric: bool  # True when the scale is metric, False when only up to scale
    source: str
    notes: list[str] = field(default_factory=list)


@dataclass
class SegmentResult:
    mask: np.ndarray  # HxW bool
    score: float  # model confidence in [0, 1]
    source: str
    logits: np.ndarray | None = None  # low-res logits, fed back in for refinement clicks
    label: str | None = None  # concept name for automatic proposals


@dataclass
class Prompt:
    """Interactive selection prompt in full-resolution pixel coordinates."""

    points: list[tuple[float, float]] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)  # 1 = include, 0 = exclude
    box: tuple[float, float, float, float] | None = None  # x0, y0, x1, y1


class GeometryEstimator(Protocol):
    name: str

    def estimate(self, rgb: np.ndarray) -> GeometryResult: ...


class Segmenter(Protocol):
    name: str

    def prepare(self, key: str, rgb: np.ndarray) -> None:
        """Compute and cache the image embedding for `key`. Called once per image."""

    def segment(self, key: str, rgb: np.ndarray, prompt: Prompt) -> SegmentResult: ...

    def propose(self, key: str, rgb: np.ndarray, concept: str) -> list[SegmentResult]:
        """Automatic selection by concept name, such as "wall". May return []."""
