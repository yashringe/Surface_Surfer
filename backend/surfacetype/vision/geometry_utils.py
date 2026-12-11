"""Small geometry helpers shared by the geometry estimators and the anchor builder."""

from __future__ import annotations

import numpy as np


def intrinsics_matrix(f: float, width: int, height: int) -> np.ndarray:
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=np.float64)


def unproject(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """HxW depth to HxWx3 camera-space points."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w, dtype=np.float32) + 0.5, np.arange(h, dtype=np.float32) + 0.5)
    x = (u - K[0, 2]) / K[0, 0] * depth
    y = (v - K[1, 2]) / K[1, 1] * depth
    return np.stack([x, y, depth], -1).astype(np.float32)


def normals_from_points(points: np.ndarray) -> np.ndarray:
    """Unit normals from a point map by central differences, oriented towards the camera."""
    dx = np.zeros_like(points)
    dy = np.zeros_like(points)
    dx[:, 1:-1] = points[:, 2:] - points[:, :-2]
    dy[1:-1] = points[2:] - points[:-2]
    dx[:, 0], dx[:, -1] = dx[:, 1], dx[:, -2]
    dy[0], dy[-1] = dy[1], dy[-2]
    n = np.cross(dx, dy)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    flip = np.sum(n * points, -1) > 0  # should face the camera: n . p < 0
    n[flip] *= -1
    return n.astype(np.float32)
