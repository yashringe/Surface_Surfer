"""Albedo / shading split.

Fallback method: shading is the large-scale, edge-aware smoothed log luminance; albedo is
what remains. It never invents detail, but it cannot separate a hard cast shadow from a dark
paint patch. A learned intrinsic model can replace it behind `decompose` later; the
compositor only needs linear albedo and shading such that albedo * shading == image.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .filters import guided_filter, to_linear


@dataclass
class Intrinsics:
    albedo: np.ndarray  # HxWx3 float32, linear
    shading: np.ndarray  # HxW float32, linear, grey shading
    source: str


def decompose(rgb_u8: np.ndarray, radius_frac: float = 0.02, eps: float = 0.04) -> Intrinsics:
    lin = to_linear(rgb_u8)
    lum = (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]).astype(np.float32)
    log_l = np.log(lum + 1e-3)
    r = max(4, int(radius_frac * max(lum.shape)))
    log_s = guided_filter(log_l, log_l, r, eps)
    shading = np.exp(log_s) - 1e-3
    # Normalise so the median albedo luminance is about 0.5: shading carries absolute light.
    shading = np.maximum(shading, 1e-3).astype(np.float32)
    albedo = lin / shading[..., None]
    scale = 0.5 / max(float(np.median(albedo.mean(-1))), 1e-3)
    albedo = (albedo * scale).astype(np.float32)
    shading = (shading / scale).astype(np.float32)
    return Intrinsics(albedo, shading, "guided_filter_retinex")
