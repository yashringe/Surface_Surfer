"""Split a photo into the surfaces a person would write on, from the depth model's geometry.

Each surface is a smoothly connected patch of the scene: neighbouring pixels belong to the same
surface when their normals agree and each lies on the other's tangent plane. A building's two
sides meet at a crease, where the normal turns sharply, so they come out as two surfaces; a tree
in front of a wall is cut off by the jump in depth; a draped cloth bends gradually, so its folds
stay one surface. Surfaces are then labelled flat or curved by how well a single plane fits.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class SurfaceInfo:
    id: int  # label in the label map, 1..N
    area_frac: float  # share of the image
    kind: str  # "flat" or "curved"
    normal: tuple[float, float, float]  # mean normal, camera coordinates, facing the camera
    centroid: tuple[float, float]  # label-map pixels
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 in label-map pixels (exclusive)
    depth: float  # median depth, metres
    flatness: float  # RMS distance to the best plane / median depth


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def segment_surfaces(points: np.ndarray, normals: np.ndarray, valid: np.ndarray,
                     max_side: int = 384, neighbour_deg: float = 9.0, plane_tol: float = 0.012,
                     min_area_frac: float = 0.004, curved_above: float = 0.015,
                     curved_spread_deg: float = 12.0, max_surfaces: int = 60) -> tuple[np.ndarray, list[SurfaceInfo]]:
    """Label map (int32, 0 = no surface) at the resolution of the inputs, and one entry per
    surface, largest first. Work happens on a grid of at most `max_side` pixels."""
    from scipy.sparse import coo_matrix  # the depth-model extras install scipy
    from scipy.sparse.csgraph import connected_components

    H, W = valid.shape
    s = min(1.0, max_side / max(H, W))
    h, w = max(2, round(H * s)), max(2, round(W * s))
    P = cv2.resize(points.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    N = _unit(cv2.resize(normals.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA))
    ok = cv2.resize(valid.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    ok &= np.isfinite(P).all(-1) & (P[..., 2] > 0)
    # Smooth normals a little: depth-model normals carry pixel noise on textured walls.
    N = _unit(cv2.GaussianBlur(N, (0, 0), 0.8))

    cos_nb = np.cos(np.radians(neighbour_deg))
    idx = np.arange(h * w).reshape(h, w)
    rows, cols = [], []
    for dy, dx in ((0, 1), (1, 0)):
        a = (slice(0, h - dy), slice(0, w - dx))
        b = (slice(dy, h), slice(dx, w))
        same = ok[a] & ok[b]
        same &= np.sum(N[a] * N[b], -1) > cos_nb
        d = P[b] - P[a]
        tol = plane_tol * np.minimum(P[a][..., 2], P[b][..., 2])
        # Each point must lie near the other's tangent plane: rules out depth jumps (a tree in
        # front of a wall) even where the two happen to face the same way.
        same &= np.abs(np.sum(N[a] * d, -1)) < tol
        same &= np.abs(np.sum(N[b] * d, -1)) < tol
        rows.append(idx[a][same])
        cols.append(idx[b][same])
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    g = coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(h * w, h * w))
    _, comp = connected_components(g, directed=False)
    comp = comp.reshape(h, w)
    comp[~ok] = -1

    ids, counts = np.unique(comp[comp >= 0], return_counts=True)
    min_px = max(20, int(min_area_frac * h * w))
    pieces = []  # (mask, plane normal, plane offset, rms, depth) per surface piece
    taken = np.zeros((h, w), bool)
    rng = np.random.default_rng(0)
    for k in np.argsort(-counts):
        if counts[k] < min_px:
            break
        m = comp == ids[k]
        # Close pinholes (specks the normals disagreed on) so the surface reads as one piece.
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        m &= ~taken
        taken |= m
        # Depth models round off creases, so a wall can join the ground (or the next wall)
        # through a chain of small steps. A region that is not flat is checked for large
        # planes, which are peeled off one at a time; a truly curved surface (cloth) has none.
        for part in _peel_planes(P, N, m, min_px, plane_tol, curved_above, rng):
            X = P[part]
            c3 = X.mean(0)
            _, _, vt = np.linalg.svd(X - c3, full_matrices=False)
            n_fit = vt[-1] if vt[-1] @ c3 < 0 else -vt[-1]
            rms = float(np.sqrt(np.mean(((X - c3) @ n_fit) ** 2)))
            pieces.append([part, n_fit, float(n_fit @ c3), rms, float(np.median(X[:, 2]))])

    # A tree or a downpipe in front of a wall cuts it into separate pieces: join flat pieces
    # that lie on one plane and sit near each other in the photo.
    parent = list(range(len(pieces)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    boxes = []
    for m, *_ in pieces:
        ys, xs = np.nonzero(m)
        boxes.append((xs.min(), ys.min(), xs.max(), ys.max()))
    gap = 0.15 * max(h, w)
    for i in range(len(pieces)):
        mi, ni, ci, ri, di = pieces[i]
        if ri / di > curved_above:
            continue
        for j in range(i + 1, len(pieces)):
            mj, nj, cj, rj, dj = pieces[j]
            if rj / dj > curved_above or ni @ nj < np.cos(np.radians(6)):
                continue
            if abs(ci - cj) > 0.02 * min(di, dj):
                continue
            bi, bj = boxes[i], boxes[j]
            dx = max(0, max(bi[0], bj[0]) - min(bi[2], bj[2]))
            dy = max(0, max(bi[1], bj[1]) - min(bi[3], bj[3]))
            if max(dx, dy) <= gap:
                parent[find(j)] = find(i)
    groups: dict[int, np.ndarray] = {}
    for i, (m, *_rest) in enumerate(pieces):
        r = find(i)
        groups[r] = m if r not in groups else (groups[r] | m)

    labels_small = np.zeros((h, w), np.int32)
    infos: list[SurfaceInfo] = []
    for m in sorted(groups.values(), key=lambda g: -int(g.sum()))[:max_surfaces]:
        label = len(infos) + 1
        labels_small[m] = label
        X = P[m]
        centroid3 = X.mean(0)
        _, _, vt = np.linalg.svd(X - centroid3, full_matrices=False)
        rms = float(np.sqrt(np.mean(((X - centroid3) @ vt[-1]) ** 2)))
        depth = float(np.median(X[:, 2]))
        n_mean = _unit(N[m].mean(0))
        if n_mean @ centroid3 > 0:
            n_mean = -n_mean
        ys, xs = np.nonzero(m)
        flat = rms / max(depth, 1e-6)
        # Draped cloth can lie almost in one plane overall (low RMS) yet be full of folds: the
        # spread of its normals gives it away. A wall's normals agree to within a few degrees.
        spread = float(np.percentile(np.degrees(np.arccos(np.clip(N[m] @ n_mean, -1, 1))), 75))
        infos.append(SurfaceInfo(
            id=label,
            area_frac=float(m.sum() / (h * w)),
            kind="curved" if flat > curved_above or spread > curved_spread_deg else "flat",
            normal=tuple(float(v) for v in n_mean),
            centroid=(float(xs.mean() / s), float(ys.mean() / s)),
            bbox=(int(xs.min() / s), int(ys.min() / s), int((xs.max() + 1) / s), int((ys.max() + 1) / s)),
            depth=depth,
            flatness=round(flat, 5),
        ))
    labels = cv2.resize(labels_small, (W, H), interpolation=cv2.INTER_NEAREST)
    return labels, infos


def _flatness(X: np.ndarray) -> tuple[float, np.ndarray, float]:
    """RMS distance to the best plane over median depth, the plane normal (facing the camera)
    and offset."""
    c = X.mean(0)
    _, _, vt = np.linalg.svd(X - c, full_matrices=False)
    n = vt[-1] if vt[-1] @ c < 0 else -vt[-1]
    rms = float(np.sqrt(np.mean(((X - c) @ n) ** 2)))
    return rms / max(float(np.median(X[:, 2])), 1e-6), n, float(n @ c)


def _peel_planes(P: np.ndarray, N: np.ndarray, region: np.ndarray, min_px: int, plane_tol: float,
                 curved_above: float, rng: np.random.Generator, min_share: float = 0.18,
                 min_explained: float = 0.7,
                 max_angle_deg: float = 15.0, iters: int = 60) -> list[np.ndarray]:
    """Split `region` into planar pieces when it is made of large planes joined by rounded
    creases; return it whole when it is flat, or curved with no dominant plane.

    Plane hypotheses come from small patches around random pixels (a local fit, so each one is
    a real face); a hypothesis is kept when its inliers (on the plane, facing the same way,
    connected) cover at least `min_share` of what is left. The split stands only if the planes
    found explain `min_explained` of the region: folds in cloth can look like a plane or two,
    but never like most of the cloth."""
    out: list[np.ndarray] = []
    is_plane: list[bool] = []
    planes = 0
    rest = region.copy()
    cos_max = np.cos(np.radians(max_angle_deg))
    h, w = region.shape
    r = max(2, int(0.02 * max(h, w)))
    while rest.sum() >= min_px:
        X = P[rest]
        flat, n_rest, _ = _flatness(X)
        facing = np.degrees(np.arccos(np.clip(N[rest] @ n_rest, -1, 1)))
        if flat <= curved_above and out and np.percentile(facing, 75) < max_angle_deg:
            # What is left is itself flat: one more plane.
            out.append(rest.copy())
            is_plane.append(True)
            planes += int(rest.sum())
            rest[:] = False
            break
        if flat <= curved_above or len(out) >= 8:
            break
        ys, xs = np.nonzero(rest)
        best, best_n = None, 0
        total = len(xs)
        for _ in range(iters):
            i = int(rng.integers(total))
            y, x = ys[i], xs[i]
            win = rest[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
            if win.sum() < 8:
                continue
            Xl = P[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1][win]
            _, n, c = _flatness(Xl)
            dist = np.abs(P @ n - c)
            inl = rest & (dist < 2 * plane_tol * P[..., 2]) & ((N @ n) > cos_max)
            k, cc, stats, _ = cv2.connectedComponentsWithStats(inl.astype(np.uint8), connectivity=4)
            if k <= 1:
                continue
            lab = cc[y, x] if cc[y, x] else 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            size = int(stats[lab, cv2.CC_STAT_AREA])
            if size > best_n:
                best, best_n = cc == lab, size
        if best is None or best_n < max(min_px, min_share * total):
            break
        out.append(best)
        is_plane.append(True)
        planes += best_n
        rest &= ~best
        # What is left may have fallen apart: carry on with its largest connected piece and
        # hand the rest back as separate pieces.
        k, cc, stats, _ = cv2.connectedComponentsWithStats(rest.astype(np.uint8), connectivity=4)
        if k <= 1:
            rest[:] = False
            break
        order = 1 + np.argsort(-stats[1:, cv2.CC_STAT_AREA])
        for lab in order[1:]:
            if stats[lab, cv2.CC_STAT_AREA] >= min_px:
                out.append(cc == lab)
                is_plane.append(False)
        rest = cc == order[0]
    if not out or planes < min_explained * region.sum():
        return [region]
    if rest.any():
        out.append(rest)
        is_plane.append(False)
    # Small leftovers are the rounded creases between the planes: give each pixel to the
    # nearest plane rather than showing slivers as surfaces of their own.
    from scipy.ndimage import distance_transform_edt

    small = [not f and part.sum() < 0.15 * region.sum() for part, f in zip(out, is_plane)]
    absorb = np.zeros(region.shape, bool)
    for part, sm in zip(out, small):
        if sm:
            absorb |= part
    keep = [part.copy() for part, sm in zip(out, small) if not sm]
    flags = [f for f, sm in zip(is_plane, small) if not sm]
    if absorb.any() and any(flags):
        plane_lab = np.zeros(region.shape, np.int32)
        for i, (part, f) in enumerate(zip(keep, flags)):
            if f:
                plane_lab[part] = i + 1
        _, (iy, ix) = distance_transform_edt(plane_lab == 0, return_indices=True)
        nearest = plane_lab[iy, ix]
        for i, f in enumerate(flags):
            if f:
                keep[i] |= absorb & (nearest == i + 1)
    return [p for p in keep if p.sum() >= min_px] or [region]


def refine_mask(labels: np.ndarray, ids: list[int], rgb: np.ndarray, radius_frac: float = 0.004) -> np.ndarray:
    """Full-resolution mask of the union of surfaces `ids`, with edges snapped to the photo.

    The label map is coarse; a guided filter steered by the photo moves each edge onto the
    nearest colour boundary (roof line, window frame, tree trunk)."""
    from .filters import guided_filter

    H, W = rgb.shape[:2]
    m = np.isin(labels, ids).astype(np.float32)
    if m.shape != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)
    guide = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    r = max(2, int(radius_frac * max(H, W)))
    soft = guided_filter(guide, m, r, 1e-3)
    return soft > 0.5
