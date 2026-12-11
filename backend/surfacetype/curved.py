"""Curved Surface Anchor: surface coordinates that follow the shape, for cloth, awnings, columns.

A flat surface maps to the photo by one homography. A curved one needs a coordinate for every
pixel: (u, v) in metres measured along the surface, so writing stretches over a fold the way
paint on the fabric would, and bunches up where the fabric turns away from the camera.

From the depth model's 3D points we know, at each pixel, how far along the surface one pixel
step to the right (t_x) or down (t_y) travels. We ask for u to grow along the surface's
"horizontal" direction (t_x) and v along the perpendicular direction within the surface, by
exactly those distances, and solve for the (u, v) field that best agrees with every step at
once (a sparse least-squares / Poisson problem). On a flat wall this reproduces the plane's
metric coordinates; on a wavy curtain u runs over every fold.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class CurvedAnchor:
    uv: np.ndarray  # (h, w, 2) float32 on a grid covering the whole image; outside filled
    size: tuple[float, float]  # surface extent in metres (u, v)
    grid_scale: float  # grid pixels per full-image pixel
    inside: np.ndarray  # (h, w) bool, where uv was solved
    notes: list[str] = field(default_factory=list)

    def to_surface(self, xy: np.ndarray) -> np.ndarray:
        """Full-image points (N, 2) to surface (u, v), bilinear on the grid."""
        g = np.asarray(xy, np.float64) * self.grid_scale - 0.5
        h, w = self.inside.shape
        x0 = np.clip(np.floor(g[:, 0]).astype(int), 0, w - 2)
        y0 = np.clip(np.floor(g[:, 1]).astype(int), 0, h - 2)
        fx = np.clip(g[:, 0] - x0, 0, 1)[:, None]
        fy = np.clip(g[:, 1] - y0, 0, 1)[:, None]
        U = self.uv
        return ((U[y0, x0] * (1 - fx) + U[y0, x0 + 1] * fx) * (1 - fy)
                + (U[y0 + 1, x0] * (1 - fx) + U[y0 + 1, x0 + 1] * fx) * fy)


def _masked_blur(P: np.ndarray, m: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of P using only pixels inside m (no bleeding across the outline)."""
    w = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma)
    out = cv2.GaussianBlur(P * m[..., None], (0, 0), sigma) / np.maximum(w, 1e-6)[..., None]
    return np.where(m[..., None], out, P)


def curved_anchor(points: np.ndarray, region: np.ndarray, seed: tuple[float, float] | None = None,
                  max_side: int = 320, smooth_px: float = 1.0) -> CurvedAnchor | None:
    """Solve surface coordinates over `region` (bool, same resolution as `points`).

    `seed` (in `points` pixels) gets coordinates near the middle of the result; it only fixes
    the free offset of the solution. Returns None for regions too small to solve."""
    from scipy.ndimage import distance_transform_edt
    from scipy.sparse import coo_matrix, identity
    from scipy.sparse.linalg import spsolve

    H, W = region.shape
    s = min(1.0, max_side / max(H, W))
    h, w = max(2, round(H * s)), max(2, round(W * s))
    m = cv2.resize(region.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    P = cv2.resize(points.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    m &= np.isfinite(P).all(-1)
    if m.sum() < 30:
        return None
    P = _masked_blur(np.nan_to_num(P), m, smooth_px)

    # Surface steps per pixel, by central differences where both neighbours are inside.
    def diff(axis: int) -> np.ndarray:
        fwd = np.roll(P, -1, axis) - P
        bwd = P - np.roll(P, 1, axis)
        mf = m & np.roll(m, -1, axis)
        mb = m & np.roll(m, 1, axis)
        if axis == 1:
            mf[:, -1] = False
            mb[:, 0] = False
        else:
            mf[-1, :] = False
            mb[0, :] = False
        both = mf & mb
        d = np.where(both[..., None], (fwd + bwd) / 2, np.where(mf[..., None], fwd, bwd))
        return d

    tx, ty = diff(1), diff(0)
    nx = np.linalg.norm(tx, axis=-1)
    good = m & (nx > 1e-9)
    u_hat = tx / np.maximum(nx, 1e-9)[..., None]
    ty_perp = ty - np.sum(ty * u_hat, -1, keepdims=True) * u_hat
    v_hat = ty_perp / np.maximum(np.linalg.norm(ty_perp, axis=-1), 1e-9)[..., None]
    gu = np.stack([nx, np.sum(ty * u_hat, -1)], -1)  # du/dx, du/dy
    gv = np.stack([np.zeros_like(nx), np.sum(ty * v_hat, -1)], -1)  # dv/dx, dv/dy
    gu[~good] = 0
    gv[~good] = 0

    idx = -np.ones((h, w), np.int64)
    idx[m] = np.arange(int(m.sum()))
    rows, cols, bu, bv = [], [], [], []
    for axis, (dy, dx) in ((0, (0, 1)), (1, (1, 0))):
        a = (slice(0, h - dy), slice(0, w - dx))
        b = (slice(dy, h), slice(dx, w))
        pair = m[a] & m[b]
        ia, ib = idx[a][pair], idx[b][pair]
        rows.append(ia)
        cols.append(ib)
        bu.append((gu[a][..., axis][pair] + gu[b][..., axis][pair]) / 2)
        bv.append((gv[a][..., axis][pair] + gv[b][..., axis][pair]) / 2)
    ia = np.concatenate(rows)
    ib = np.concatenate(cols)
    bu = np.concatenate(bu)
    bv = np.concatenate(bv)
    n = int(m.sum())
    e = len(ia)
    # Difference operator D: (D x)_k = x[ib_k] - x[ia_k]; solve D^T D x = D^T b.
    D = coo_matrix((np.r_[-np.ones(e), np.ones(e)], (np.r_[np.arange(e), np.arange(e)], np.r_[ia, ib])),
                   shape=(e, n)).tocsr()
    if seed is None:
        sy, sx = np.argwhere(m)[len(np.argwhere(m)) // 2]
    else:
        sx = int(np.clip(seed[0] * s, 0, w - 1))
        sy = int(np.clip(seed[1] * s, 0, h - 1))
        if not m[sy, sx]:
            ys, xs = np.nonzero(m)
            k = int(np.argmin((xs - sx) ** 2 + (ys - sy) ** 2))
            sx, sy = xs[k], ys[k]
    A = (D.T @ D + 1e-9 * identity(n)).tolil()
    k = idx[sy, sx]
    A[k, k] += 1.0  # pin the seed at 0: removes the free offset
    A = A.tocsr()
    u = spsolve(A, D.T @ bu)
    v = spsolve(A, D.T @ bv)

    uv = np.zeros((h, w, 2), np.float32)
    uv[m, 0] = u
    uv[m, 1] = v
    u0, u1 = np.percentile(u, [0.5, 99.5])
    v0, v1 = np.percentile(v, [0.5, 99.5])
    uv[m] -= np.array([u0, v0], np.float32)
    # Fill outside with the nearest inside value, so bilinear sampling at the outline is clean.
    _, (iy, ix) = distance_transform_edt(~m, return_indices=True)
    uv = uv[iy, ix]
    size = (float(u1 - u0), float(v1 - v0))
    if min(size) <= 0:
        return None
    notes = [f"curved surface: coordinates follow its shape, {size[0]:.1f} m across, {size[1]:.1f} m down"]
    return CurvedAnchor(uv=uv, size=size, grid_scale=s, inside=m, notes=notes)
