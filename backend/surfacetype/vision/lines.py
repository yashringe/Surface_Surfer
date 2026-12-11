"""Line segments and vanishing points.

Man-made surfaces (brick courses, window frames, facade edges) give straight lines whose
vanishing points pin down a plane's orientation more sharply than learned depth does. They
are used to calibrate focal length when no model is available and, later, to refine the
homography of planar Surface Anchors.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class VanishingPoint:
    point: np.ndarray  # homogeneous (3,), unit norm
    inliers: np.ndarray  # indices into the segment array
    strength: float  # summed inlier length, pixels

    @property
    def finite(self) -> np.ndarray | None:
        if abs(self.point[2]) < 1e-9:
            return None
        return self.point[:2] / self.point[2]


def detect_segments(gray: np.ndarray, min_len_frac: float = 0.02) -> np.ndarray:
    """Nx4 float32 array of segments (x0, y0, x1, y1), keeping those longer than
    `min_len_frac` of the image diagonal."""
    lsd = cv2.createLineSegmentDetector()
    segs = lsd.detect(gray)[0]
    if segs is None:
        return np.zeros((0, 4), np.float32)
    segs = segs.reshape(-1, 4)
    diag = float(np.hypot(*gray.shape[:2]))
    length = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    return segs[length >= min_len_frac * diag].astype(np.float32)


def _homog_lines(segs: np.ndarray) -> np.ndarray:
    p0 = np.c_[segs[:, :2], np.ones(len(segs))]
    p1 = np.c_[segs[:, 2:], np.ones(len(segs))]
    lines = np.cross(p0, p1)
    return lines / np.linalg.norm(lines[:, :2], axis=1, keepdims=True)


def _consistency(segs: np.ndarray, vp: np.ndarray, max_deg: float) -> np.ndarray:
    """Boolean mask of segments pointing at `vp` within `max_deg` degrees."""
    mid = (segs[:, :2] + segs[:, 2:]) / 2
    d_seg = segs[:, 2:] - segs[:, :2]
    if abs(vp[2]) > 1e-9:
        d_vp = vp[:2] / vp[2] - mid
    else:  # point at infinity: a direction
        d_vp = np.broadcast_to(vp[:2], mid.shape)
    cos = np.abs(np.sum(d_seg * d_vp, 1)) / (
        np.linalg.norm(d_seg, axis=1) * np.linalg.norm(d_vp, axis=1) + 1e-9
    )
    return cos >= np.cos(np.deg2rad(max_deg))


def find_vanishing_points(
    segs: np.ndarray,
    max_vps: int = 3,
    iterations: int = 800,
    max_deg: float = 1.5,
    min_inliers: int = 6,
    seed: int = 0,
) -> list[VanishingPoint]:
    """Sequential RANSAC: find the strongest vanishing point, remove its inliers, repeat."""
    rng = np.random.default_rng(seed)
    remaining = np.arange(len(segs))
    lengths = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    out: list[VanishingPoint] = []
    while len(out) < max_vps and len(remaining) >= min_inliers:
        sub = segs[remaining]
        lines = _homog_lines(sub)
        best_score, best_vp, best_mask = 0.0, None, None
        probs = lengths[remaining] / lengths[remaining].sum()
        for _ in range(iterations):
            i, j = rng.choice(len(sub), 2, replace=False, p=probs)
            vp = np.cross(lines[i], lines[j])
            n = np.linalg.norm(vp)
            if n < 1e-12:
                continue
            vp = vp / n
            mask = _consistency(sub, vp, max_deg)
            score = float(lengths[remaining][mask].sum())
            if score > best_score:
                best_score, best_vp, best_mask = score, vp, mask
        if best_vp is None or best_mask.sum() < min_inliers:
            break
        # Refine: least-squares intersection of all inlier lines (smallest singular vector).
        _, _, vt = np.linalg.svd(lines[best_mask] * lengths[remaining][best_mask, None])
        vp = vt[-1] / np.linalg.norm(vt[-1])
        if _consistency(sub, vp, max_deg).sum() >= best_mask.sum() * 0.9:
            best_vp = vp
        mask = _consistency(sub, best_vp, max_deg)
        out.append(VanishingPoint(best_vp, remaining[mask], float(lengths[remaining][mask].sum())))
        remaining = remaining[~mask]
    return out


def focal_from_orthogonal_vps(v1: np.ndarray, v2: np.ndarray, center: np.ndarray) -> float | None:
    """Focal length (pixels) from two finite vanishing points of orthogonal directions,
    assuming square pixels and the principal point at `center`."""
    a, b = v1 - center, v2 - center
    f2 = -float(np.dot(a, b))
    return float(np.sqrt(f2)) if f2 > 0 else None


def estimate_focal(segs: np.ndarray, vps: list[VanishingPoint], width: int, height: int) -> tuple[float, str]:
    """Best focal-length guess and how it was obtained."""
    center = np.array([width / 2, height / 2])
    fallback = 0.5 * width / np.tan(np.deg2rad(60) / 2)  # 60 degree horizontal field of view
    finite = [vp.finite for vp in vps if vp.finite is not None]
    candidates = []
    for i in range(len(finite)):
        for j in range(i + 1, len(finite)):
            f = focal_from_orthogonal_vps(finite[i], finite[j], center)
            if f is None:
                continue
            hfov = np.rad2deg(2 * np.arctan(width / (2 * f)))
            if 25 <= hfov <= 115:
                candidates.append(f)
    if candidates:
        return float(np.median(candidates)), "vanishing_points"
    return float(fallback), "default_60deg_fov"
