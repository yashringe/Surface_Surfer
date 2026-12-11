"""Trim a segmentation mask to the flat surface under the user's click.

SAM segments objects, not surfaces: a click on one face of a building often returns the whole
building, wrapping round its corners. SurfaceType anchors text to one plane, so the mask is cut
down to the pixels that lie on the clicked plane (by the depth model's normals and points) and
are connected to the click. Everything runs at the analysis resolution, where the geometry
layers live, and the result is intersected with the full-resolution mask so edges SAM found
(trees, pipes, window frames) stay sharp.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry_utils import unproject


@dataclass
class PlaneTrim:
    mask: np.ndarray  # HxW bool, full resolution
    normals: list[np.ndarray]  # one plane normal per seed that was used
    kept: float  # fraction of the input mask kept


def _fit_plane(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares plane n . p = d, normal facing the camera (n . p < 0)."""
    c = points.mean(0)
    _, _, vt = np.linalg.svd(points - c, full_matrices=False)
    n = vt[-1]
    if n @ c > 0:
        n = -n
    return n, float(n @ c)


def restrict_to_plane(
    mask: np.ndarray,
    seeds: list[tuple[float, float]],
    depth: np.ndarray,
    normals: np.ndarray,
    valid: np.ndarray,
    K_small: np.ndarray,
    max_angle_deg: float = 25.0,
    rel_tol: float = 0.03,
) -> PlaneTrim | None:
    """Keep the part of `mask` that is coplanar with, and connected to, each seed.

    mask: full-resolution HxW bool. seeds: full-resolution (x, y) include clicks.
    depth, normals, valid, K_small: geometry at the analysis resolution.
    Returns None when the geometry can't support a decision (the caller keeps the mask)."""
    H, W = mask.shape
    h, w = depth.shape
    sx, sy = w / W, h / H
    small = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.5
    usable = small & valid
    if usable.sum() < 50:
        return None
    pts = unproject(depth.astype(np.float32), K_small)
    nrm = normals.astype(np.float32)
    cos_max = float(np.cos(np.radians(max_angle_deg)))
    radius = max(3, round(0.01 * max(h, w)))
    yy, xx = np.mgrid[0:h, 0:w]

    keep = np.zeros((h, w), bool)
    used: list[np.ndarray] = []
    for x, y in seeds:
        cx, cy = x * sx, y * sy
        near = usable & ((xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2)
        if near.sum() < 10:
            continue
        n = np.median(nrm[near], axis=0)
        n /= np.linalg.norm(n) + 1e-9
        d = float(np.median(pts[near] @ n))
        region = near
        for _ in range(3):
            dist = np.abs(pts @ n - d)
            cand = usable & (nrm @ n > cos_max) & (dist < rel_tol * depth)
            cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
            cand &= usable
            count, labels = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
            hits = np.bincount(labels[near & cand], minlength=count)
            hits[0] = 0
            if hits.max() == 0:
                region = None
                break
            region = labels == int(np.argmax(hits))
            if region.sum() < 50:
                break
            n, d = _fit_plane(pts[region])
        if region is None:
            continue
        keep |= region
        used.append(n)

    if not used or not keep.any():
        return None
    up = cv2.resize(keep.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) > 0.5
    out = mask & up
    if out.sum() < 100:
        return None
    return PlaneTrim(mask=out, normals=used, kept=float(out.sum() / max(1, mask.sum())))
