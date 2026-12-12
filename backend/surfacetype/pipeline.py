"""Scene analysis: runs once per uploaded photo and caches everything the editor needs.

Float layers are stored at the analysis resolution (longest side `analysis_max_side`); they
are smooth fields, so the client and the anchor builder upsample them to full resolution.
"""

from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from .models.registry import ModelRegistry
from .store import ImageStore
from .vision.filters import to_srgb_u8
from .vision.intrinsic import decompose
from .vision.lines import detect_segments, find_vanishing_points

ANALYSIS_VERSION = 2


def _resize_max(rgb: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    h, w = rgb.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s >= 1.0:
        return rgb, 1.0
    return cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), s


def _depth_preview(depth: np.ndarray, valid: np.ndarray) -> np.ndarray:
    inv = np.zeros_like(depth)
    inv[valid] = 1.0 / np.maximum(depth[valid], 1e-3)
    if valid.any():
        lo, hi = np.percentile(inv[valid], [2, 98])
        inv = np.clip((inv - lo) / max(hi - lo, 1e-6), 0, 1)
    u8 = (inv * 255).astype(np.uint8)
    rgb = cv2.cvtColor(cv2.applyColorMap(u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    rgb[~valid] = 0
    return rgb


def _lines_preview(shape: tuple[int, int], segs: np.ndarray, vps: list) -> np.ndarray:
    """RGBA overlay: segments coloured by the vanishing point they belong to."""
    colours = [(255, 80, 80, 255), (80, 200, 255, 255), (120, 255, 120, 255)]
    img = np.zeros((*shape, 4), np.uint8)
    owner = np.full(len(segs), -1)
    for k, vp in enumerate(vps[:3]):
        owner[vp.inliers] = k
    for s, k in zip(segs, owner):
        c = colours[k] if k >= 0 else (200, 200, 200, 140)
        cv2.line(img, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), c, 2, cv2.LINE_AA)
    return img


def _vp_kind(vp_xy_or_dir: np.ndarray, is_finite: bool, center: np.ndarray) -> str:
    d = vp_xy_or_dir - center if is_finite else vp_xy_or_dir
    angle = np.degrees(np.arctan2(abs(d[0]), abs(d[1]) + 1e-9))  # 0 = straight up/down
    return "vertical" if angle < 20 else "horizontal"


def relief_map(shading: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fold relief from the light: 0.5 is the surface's average height, brighter is raised.

    Monocular depth rounds off the folds of cloth and the ripples of skin, but the photo shows
    them as light and shade. The band-passed log shading (fine texture already filtered out of
    the shading layer, broad light gradients removed here) is the height map the editor uses to
    make writing follow the folds and to bump the normals when painting with light."""
    log_s = np.log(np.maximum(shading.astype(np.float32), 1e-4))
    big = max(3.0, 0.04 * max(shading.shape))
    # The small blur keeps weave, grain and JPEG blocks out: they would tear the writing's edges.
    small = max(1.5, 0.003 * max(shading.shape))
    band = cv2.GaussianBlur(log_s, (0, 0), small) - cv2.GaussianBlur(log_s, (0, 0), big)
    sd = float(np.std(band[valid])) if valid.any() else float(np.std(band))
    h = np.clip(0.5 + band / max(4.0 * sd, 1e-6), 0.0, 1.0)
    h[~valid] = 0.5
    return (h * 255).round().astype(np.uint8)


def depth_png(depth: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Depth as 16 bits in red (high byte) and green (low byte), blue 255 where valid, so the
    browser can read it as an ordinary 8-bit texture. Returns the image and the depth range."""
    d = depth[valid]
    lo, hi = (float(d.min()), float(d.max())) if d.size else (0.0, 1.0)
    q = np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)
    q = np.where(valid, q, 1.0)
    v = np.round(q * 65535).astype(np.uint32)
    out = np.zeros((*depth.shape, 3), np.uint8)
    out[..., 0] = v >> 8
    out[..., 1] = v & 255
    out[..., 2] = np.where(valid, 255, 0)
    return out, lo, hi


def analyze(store: ImageStore, models: ModelRegistry, image_id: str, max_side: int) -> dict[str, Any]:
    timings: dict[str, float] = {}
    full = store.load_rgb(image_id)
    H, W = full.shape[:2]
    rgb, scale = _resize_max(full, max_side)
    h, w = rgb.shape[:2]

    t = time.perf_counter()
    geom = models.geometry().estimate(rgb)
    timings["geometry_ms"] = (time.perf_counter() - t) * 1e3

    t = time.perf_counter()
    intr = decompose(rgb)
    timings["intrinsics_ms"] = (time.perf_counter() - t) * 1e3

    t = time.perf_counter()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    segs = detect_segments(gray)
    vps = find_vanishing_points(segs)
    timings["lines_ms"] = (time.perf_counter() - t) * 1e3

    t = time.perf_counter()
    models.segmenter().prepare(image_id, full)
    timings["segmenter_prepare_ms"] = (time.perf_counter() - t) * 1e3

    # Float layers.
    store.save_array(image_id, "depth", geom.depth.astype(np.float32))
    store.save_array(image_id, "normals", geom.normals.astype(np.float16))
    store.save_array(image_id, "valid", geom.valid)
    store.save_array(image_id, "geometry_confidence", geom.confidence.astype(np.float16))
    store.save_array(image_id, "albedo", intr.albedo.astype(np.float16))
    store.save_array(image_id, "shading", intr.shading.astype(np.float16))
    store.save_array(image_id, "segments", segs)

    # Debug previews.
    store.save_preview(image_id, "depth", _depth_preview(geom.depth, geom.valid))
    n = geom.normals * np.array([1, -1, -1], np.float32)  # OpenCV -> OpenGL-style colours
    store.save_preview(image_id, "normals", ((n * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8))
    store.save_preview(image_id, "confidence", (geom.confidence * 255).astype(np.uint8))
    store.save_preview(image_id, "albedo", to_srgb_u8(intr.albedo * 0.5))
    store.save_preview(image_id, "shading", to_srgb_u8(intr.shading / max(float(np.percentile(intr.shading, 99)), 1e-3)))
    store.save_preview(image_id, "lines", _lines_preview((h, w), segs, vps))
    # Maps the browser reads to follow folds and to light the scene: relief, depth, normals.
    store.save_preview(image_id, "relief", relief_map(intr.shading, geom.valid))
    dpng, d_lo, d_hi = depth_png(geom.depth, geom.valid)
    store.save_preview(image_id, "depth16", dpng)

    center = np.array([w / 2, h / 2])
    vp_out = []
    for vp in vps:
        fin = vp.finite
        xy = fin if fin is not None else vp.point[:2]
        vp_out.append(
            {
                "kind": _vp_kind(xy, fin is not None, center),
                "finite": fin is not None,
                # Full-resolution pixel coordinates (or a direction when at infinity).
                "xy": (xy / scale).tolist() if fin is not None else xy.tolist(),
                "segments": int(len(vp.inliers)),
                "strength_px": round(vp.strength / scale, 1),
            }
        )

    K_full = geom.intrinsics.copy()
    K_full[:2] /= scale
    d_valid = geom.depth[geom.valid]
    summary = {
        "version": ANALYSIS_VERSION,
        "image": {"id": image_id, "width": W, "height": H},
        "analysis_size": {"width": w, "height": h, "scale": scale},
        "camera": {
            "intrinsics": K_full.tolist(),
            "hfov_deg": float(np.degrees(2 * np.arctan(W / (2 * K_full[0, 0])))),
        },
        "geometry": {
            "source": geom.source,
            "metric": geom.metric,
            "notes": geom.notes,
            "depth_range_m": [float(d_valid.min()), float(d_valid.max())] if d_valid.size else None,
            "mean_confidence": float(geom.confidence.mean()),
            # depth16.png encodes depth linearly over this range.
            "depth16_range_m": [d_lo, d_hi],
        },
        "intrinsics": {"source": intr.source},
        "lines": {"segments": int(len(segs)), "vanishing_points": vp_out},
        "segmenter": models.segmenter().name,
        "layers": ["depth", "normals", "confidence", "albedo", "shading", "lines", "relief", "depth16"],
        "timings_ms": {k: round(v, 1) for k, v in timings.items()},
    }
    store.save_analysis(image_id, summary)
    return summary
