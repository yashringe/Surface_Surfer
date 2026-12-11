"""Planar Surface Anchors.

A planar surface whose outline is a real-world rectangle (a roof plane, a wall panel, a
facade between corners) projects to a quadrilateral. Its two pairs of opposite edges give two
vanishing points, which with the camera focal length give the plane's 3D orientation and its
true aspect ratio. The image-to-surface mapping is then an exact homography.

Surface coordinates: u runs along the first edge (left to right), v along the second (top to
bottom), both in the same unit, so text drawn in (u, v) keeps its real proportions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class PlanarAnchor:
    quad: np.ndarray  # 4x2 image corners: top-left, top-right, bottom-right, bottom-left
    size: tuple[float, float]  # surface width and height (u, v), relative units
    H: np.ndarray  # 3x3 homography, surface (u, v) -> image (x, y)
    normal: np.ndarray  # unit plane normal, camera coordinates
    K: np.ndarray  # camera intrinsics used
    mask: np.ndarray  # HxW bool, the visible surface pixels
    notes: list[str] = field(default_factory=list)
    plane_c: float | None = None  # n . X = plane_c (metres), when measured from depth

    def to_surface(self, xy: np.ndarray) -> np.ndarray:
        """Image points (N,2) to surface coordinates (N,2)."""
        return cv2.perspectiveTransform(xy.reshape(-1, 1, 2).astype(np.float64), np.linalg.inv(self.H)).reshape(-1, 2)


def largest_component(mask: np.ndarray, near: tuple[int, int] | None = None) -> np.ndarray:
    """The connected component containing `near`, or the largest one."""
    n, cc, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n <= 1:
        return mask.astype(bool)
    if near is not None and cc[near[1], near[0]] > 0:
        return cc == cc[near[1], near[0]]
    return cc == (int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1)


def fit_quad(mask: np.ndarray) -> np.ndarray:
    """Four-corner polygon approximating the surface outline, ordered TL, TR, BR, BL.

    Uses the convex hull of every selected region together, so a wall split in two by a
    downpipe or a person still yields the wall's full outline."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("empty selection")
    c = np.concatenate(contours)
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in np.linspace(0.005, 0.15, 60):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            quad = approx.reshape(4, 2).astype(np.float64)
            break
    if quad is None:  # fall back to the minimum-area rectangle
        quad = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float64)
    return order_quad(quad)


def visible_with_corrected_corners(mask: np.ndarray, quad: np.ndarray, rgb: np.ndarray | None = None,
                                   max_colour_dist: float = 2.2) -> np.ndarray:
    """Where ink may appear after the user drags the surface corners.

    Inside the corrected outline, a pixel is surface if the selection had it, or if it looks
    like the selected surface (same colour clusters, lighting-tolerant). Pixels that look
    different, such as a grey pipe on a red wall, stay excluded as occluders. Without the
    photo, only parts outside the selection's convex hull are added."""
    h, w = mask.shape
    q = np.zeros((h, w), np.uint8)
    cv2.fillPoly(q, [np.round(quad).astype(np.int32)], 1)
    inside = q > 0
    if rgb is not None and mask.any():
        from .models.classic import ClassicSegmenter

        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        rng = np.random.default_rng(0)
        samples = lab[mask]
        if len(samples) > 20000:
            samples = samples[rng.choice(len(samples), 20000, replace=False)]
        like = ClassicSegmenter._colour_distance(lab, samples) < max_colour_dist
        like = cv2.morphologyEx(like.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        return (mask.astype(bool) | like) & inside
    hull = np.zeros((h, w), np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        cv2.fillPoly(hull, [cv2.convexHull(np.concatenate(contours))], 1)
    return (mask.astype(bool) | (inside & (hull == 0))) & inside


def quad_fit_score(mask: np.ndarray, quad: np.ndarray) -> float:
    """Intersection over union of the selection's hull and the fitted quad: 1.0 means the
    surface outline really is a four-sided shape, so the planar rectangle model applies."""
    h, w = mask.shape
    q = np.zeros((h, w), np.uint8)
    cv2.fillPoly(q, [np.round(quad).astype(np.int32)], 1)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hull = np.zeros((h, w), np.uint8)
    cv2.fillPoly(hull, [cv2.convexHull(np.concatenate(contours))], 1)
    inter = np.logical_and(q, hull).sum()
    return float(inter / max(np.logical_or(q, hull).sum(), 1))


def plane_from_points(points: np.ndarray, mask: np.ndarray, valid: np.ndarray, iters: int = 200,
                      seed: int = 0) -> tuple[np.ndarray, float] | None:
    """RANSAC plane through the masked part of a point map. Returns (unit normal, inlier ratio)."""
    sel = points[mask & valid]
    if len(sel) < 50:
        return None
    rng = np.random.default_rng(seed)
    if len(sel) > 20000:
        sel = sel[rng.choice(len(sel), 20000, replace=False)]
    scale = float(np.median(np.linalg.norm(sel, axis=1)))
    tol = 0.01 * scale
    best_n, best_in = None, 0
    for _ in range(iters):
        p = sel[rng.choice(len(sel), 3, replace=False)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(n) < 1e-12:
            continue
        n /= np.linalg.norm(n)
        inl = np.abs((sel - p[0]) @ n) < tol
        if inl.sum() > best_in:
            best_in, best_n = int(inl.sum()), n
    if best_n is None:
        return None
    if best_n @ sel.mean(0) > 0:
        best_n = -best_n
    return best_n, best_in / len(sel)


def order_quad(q: np.ndarray) -> np.ndarray:
    """Order corners TL, TR, BR, BL (clockwise in image coordinates, starting top-left)."""
    c = q.mean(0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    q = q[np.argsort(ang)]  # clockwise from the left, since image y points down
    start = int(np.argmin(q[:, 0] + q[:, 1]))  # top-left: smallest x + y
    return np.roll(q, -start, axis=0)


def _vp(a0, a1, b0, b1) -> np.ndarray:
    l1 = np.cross([*a0, 1.0], [*a1, 1.0])
    l2 = np.cross([*b0, 1.0], [*b1, 1.0])
    v = np.cross(l1, l2)
    return v / np.linalg.norm(v)


def planar_anchor_from_quad(quad: np.ndarray, image_size: tuple[int, int], mask: np.ndarray,
                            K: np.ndarray | None = None) -> PlanarAnchor:
    w, h = image_size
    notes: list[str] = []
    tl, tr, br, bl = quad
    vu = _vp(tl, tr, bl, br)  # vanishing point of the u direction (top and bottom edges)
    vv = _vp(tl, bl, tr, br)  # vanishing point of the v direction (side edges)

    if K is None:
        c = np.array([w / 2, h / 2])
        f = None
        if abs(vu[2]) > 1e-6 and abs(vv[2]) > 1e-6:
            f2 = -float(np.dot(vu[:2] / vu[2] - c, vv[:2] / vv[2] - c))
            if f2 > 0:
                fov = np.degrees(2 * np.arctan(max(w, h) / (2 * np.sqrt(f2))))
                if 30 <= fov <= 100:
                    f = float(np.sqrt(f2))
                    notes.append(f"focal length {f:.0f}px from the surface's own corners")
        if f is None:
            f = 0.5 * max(w, h) / np.tan(np.radians(70) / 2)  # typical phone main camera
            notes.append("focal length assumed (70 degree field of view on the long side)")
        K = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.0]])

    Kinv = np.linalg.inv(K)
    du = Kinv @ vu
    dv = Kinv @ vv
    du /= np.linalg.norm(du)
    dv /= np.linalg.norm(dv)
    n = np.cross(du, dv)
    n /= np.linalg.norm(n)
    rays = (Kinv @ np.c_[quad, np.ones(4)].T).T
    t = 1.0 / (rays @ n)
    if np.median(t) < 0:
        t = -t
    X = rays * t[:, None]  # 3D corners, up to scale
    width = 0.5 * (np.linalg.norm(X[1] - X[0]) + np.linalg.norm(X[2] - X[3]))
    height = 0.5 * (np.linalg.norm(X[3] - X[0]) + np.linalg.norm(X[2] - X[1]))
    skew = np.degrees(np.arccos(abs(float(du @ dv))))
    notes.append(f"angle between surface edges {skew:.1f} degrees (90 means a true rectangle)")

    scale = 1.0 / width  # surface width = 1 unit
    size = (1.0, float(height * scale))
    src = np.float32([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]])
    H = cv2.getPerspectiveTransform(src, quad.astype(np.float32))
    if n @ X.mean(0) > 0:
        n = -n  # face the camera
    return PlanarAnchor(quad, size, H, n, K, mask, notes)


# ---------------------------------------------------------------------------
# Depth-based anchors: pick the one planar face under the click, in metres.
# ---------------------------------------------------------------------------

def interior_point(mask: np.ndarray) -> tuple[int, int]:
    """The mask pixel farthest from its edge: a safe default seed."""
    d = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(np.argmax(d)), d.shape)
    return int(x), int(y)


def planar_region(points: np.ndarray, normals: np.ndarray, valid: np.ndarray, mask: np.ndarray,
                  seed: tuple[int, int], max_angle_deg: float = 30.0, rel_tol: float = 0.025,
                  radius_frac: float = 0.06) -> tuple[np.ndarray, np.ndarray, float] | None:
    """The planar face of the selection that contains `seed` (all arrays at one resolution).

    A selection often spans several faces (the front and side of a building) or includes
    things in front of the surface (a tree) and recessed behind it (window glass). Fit a plane
    to the selected pixels around the seed, then keep the selected pixels that lie on that
    plane (distance within `rel_tol` of their depth) and face the same way, connected to the
    seed. Returns (region, unit normal facing the camera, offset c with n . X = c)."""
    h, w = mask.shape
    sx, sy = int(np.clip(seed[0], 0, w - 1)), int(np.clip(seed[1], 0, h - 1))
    usable = mask & valid
    if usable.sum() < 50:
        return None
    window = None
    for frac in (radius_frac, 2 * radius_frac, 4 * radius_frac):
        r = max(4, int(frac * max(h, w)))
        win = np.zeros_like(usable)
        win[max(0, sy - r):sy + r, max(0, sx - r):sx + r] = True
        if (win & usable).sum() >= 200:
            window = win & usable
            break
    if window is None:
        window = usable
    fit = plane_from_points(points, window, valid)
    if fit is None:
        return None
    n, _ = fit

    def grow(n: np.ndarray, c: float) -> np.ndarray:
        dist = np.abs(points @ n - c)
        tol = rel_tol * np.maximum(points[..., 2], 1e-3)
        facing = (normals @ n) > np.cos(np.radians(max_angle_deg))
        cand = (usable & (dist < tol) & facing).astype(np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        k, cc, stats, _ = cv2.connectedComponentsWithStats(cand)
        if k <= 1:
            return cand.astype(bool)
        label = cc[sy, sx]
        if label == 0:  # seed itself was rejected (a mortar line, a speck): nearest region
            ys, xs = np.nonzero(cc)
            i = int(np.argmin((xs - sx) ** 2 + (ys - sy) ** 2))
            label = cc[ys[i], xs[i]]
        # Also keep other large pieces of the same plane: an occluder in front (a tree, a
        # downpipe) often cuts the wall into several visible parts.
        areas = stats[:, cv2.CC_STAT_AREA]
        keep = [i for i in range(1, k) if i == label or areas[i] >= 0.1 * areas[label]]
        return np.isin(cc, keep)

    c = float(np.median(points[window] @ n))
    region = grow(n, c)
    # Refine the plane on the whole face by least squares, then regrow once.
    P = points[region]
    if len(P) >= 50:
        centroid = P.mean(0)
        _, _, vt = np.linalg.svd(P - centroid, full_matrices=False)
        n2 = vt[-1] / np.linalg.norm(vt[-1])
        if n2 @ centroid > 0:
            n2 = -n2
        n, c = n2, float(n2 @ centroid)
        region = grow(n, c)
    return region, n, c


def metric_anchor(region: np.ndarray, n: np.ndarray, c: float, K: np.ndarray, visible_full: np.ndarray,
                  notes: list[str] | None = None) -> PlanarAnchor:
    """Anchor from a plane n . X = c (camera coordinates, metres). `region` and `K` are at the
    same resolution as each other; `visible_full` is the full-resolution visibility mask.

    Surface axes: u runs horizontally along the surface and v runs down it (gravity taken as
    the camera's down direction), so text is upright, and both are in metres."""
    H_full, W_full = visible_full.shape
    sx_scale = W_full / region.shape[1]
    sy_scale = H_full / region.shape[0]
    K_full = np.diag([sx_scale, sy_scale, 1.0]) @ K
    down = np.array([0.0, 1.0, 0.0])
    if abs(down @ n) > 0.9:  # a floor or flat roof: fall back to the image's horizontal
        right = np.array([1.0, 0.0, 0.0])
        U = right - (right @ n) * n
    else:
        U = np.cross(n, down)
    U /= np.linalg.norm(U)
    V = np.cross(U, n)
    V /= np.linalg.norm(V)
    if V @ down < 0:
        V = -V

    ys, xs = np.nonzero(region)
    rays = np.linalg.inv(K) @ np.vstack([xs + 0.5, ys + 0.5, np.ones_like(xs, dtype=float)])
    X = rays * (c / (n @ rays))
    O_plane = n * c
    u = U @ (X - O_plane[:, None])
    v = V @ (X - O_plane[:, None])
    u0, u1 = np.percentile(u, [0.5, 99.5])
    v0, v1 = np.percentile(v, [0.5, 99.5])
    O = O_plane + u0 * U + v0 * V
    size = (float(u1 - u0), float(v1 - v0))
    H = K_full @ np.column_stack([U, V, O])
    H /= H[2, 2]
    rect = np.array([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]], np.float64)
    quad = cv2.perspectiveTransform(rect.reshape(-1, 1, 2), H).reshape(-1, 2)
    out_notes = list(notes or [])
    out_notes.append(f"surface measured from depth: {size[0]:.1f} m wide, {size[1]:.1f} m tall")
    return PlanarAnchor(quad, size, H, n, K_full, visible_full, out_notes, plane_c=float(c))


def refine_with_lines(anchor: PlanarAnchor, rgb: np.ndarray, region: np.ndarray,
                      max_side: int = 1280) -> PlanarAnchor | None:
    """Correct a depth-measured anchor's perspective with the surface's own straight lines.

    Depth models get a wall's position right but its angle only roughly; brick courses,
    window frames and roof lines pin it down exactly. The lines inside the surface give a
    horizontal vanishing point (and a vertical one, if the verticals converge). A homography
    whose first two columns are those vanishing points draws text that converges exactly as
    the wall's lines do; the depth anchor then only sets the scale (metres) and the origin.
    Returns None when the surface has too few lines to trust."""
    from .vision.lines import detect_segments, find_vanishing_points

    Hf, Wf = region.shape
    s = min(1.0, max_side / max(Hf, Wf))
    small_rgb = cv2.resize(rgb, (int(round(Wf * s)), int(round(Hf * s))), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    small_reg = cv2.resize(region.astype(np.uint8), small_rgb.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    near = cv2.dilate(small_reg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    gray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY)
    # Lift contrast locally so faint mortar joints on a wall in shade still register.
    gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    segs = detect_segments(gray, min_len_frac=0.015)
    h, w = near.shape
    ends_in = lambda xs, ys: near[np.clip(ys.astype(int), 0, h - 1), np.clip(xs.astype(int), 0, w - 1)]
    keep = ends_in(segs[:, 0], segs[:, 1]) & ends_in(segs[:, 2], segs[:, 3]) & ends_in(
        (segs[:, 0] + segs[:, 2]) / 2, (segs[:, 1] + segs[:, 3]) / 2)
    segs = segs[keep] / s if len(segs) else segs
    vps = find_vanishing_points(segs, max_vps=3, max_deg=1.0, min_inliers=6) if len(segs) >= 8 else []
    lengths = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])

    def tilt_from_vertical(vp) -> float:
        d = segs[vp.inliers, 2:] - segs[vp.inliers, :2]
        ang = np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 1])))
        return float(np.average(ang, weights=lengths[vp.inliers]))

    horizontal = [vp for vp in vps if tilt_from_vertical(vp) > 25]
    vertical = [vp for vp in vps if tilt_from_vertical(vp) < 10]
    xs = np.nonzero(region.any(0))[0]
    hv = max(horizontal, key=lambda vp: vp.strength) if horizontal else None
    # Enough support: lines covering at least half the surface's width in total.
    if hv is not None and (hv.strength < 0.5 * (xs.max() - xs.min() + 1) or len(hv.inliers) < 8):
        hv = None
    if hv is not None:
        h1 = hv.point.astype(np.float64)
        cue = f"{len(hv.inliers)} lines on the surface"
    else:
        # No visible courses (a wall in shade, render, paint): use the surface's own top and
        # bottom edges, e.g. the roof line and the ground line, which are horizontal on a wall.
        h1 = _vp_from_outline(region)
        if h1 is None:
            return None
        cue = "the surface's top and bottom edges"

    H0 = anchor.H / np.linalg.norm(anchor.H[:, 2])
    if h1 @ H0[:, 0] < 0:
        h1 = -h1
    h2 = vertical[0].point.astype(np.float64) if vertical else H0[:, 1].copy()
    if h2 @ H0[:, 1] < 0:
        h2 = -h2
    o = H0[:, 2]

    # Scale: the lines fix the plane's orientation; the depth anchor fixes where it is (its
    # plane passes through the measured wall near the middle of the surface). Intersect the
    # surface's rays with the corrected plane and read off metres along each axis.
    if anchor.plane_c is None:
        return None
    K = anchor.K
    Kinv = np.linalg.inv(K)
    U = Kinv @ h1
    U /= np.linalg.norm(U)
    n = np.cross(U, Kinv @ h2)
    n /= np.linalg.norm(n)
    ys, xs_ = np.nonzero(region)
    centre = np.array([xs_.mean() + 0.5, ys.mean() + 0.5, 1.0])
    ray_c = Kinv @ centre
    X_c = ray_c * (anchor.plane_c / (anchor.normal @ ray_c))
    if n @ X_c > 0:
        n = -n
    c_new = float(n @ X_c)
    V = np.cross(n, U)
    if V @ (Kinv @ h2) < 0:
        V = -V
    rng = np.random.default_rng(0)
    pick = rng.choice(len(xs_), size=min(4000, len(xs_)), replace=False)
    pts = np.c_[xs_[pick] + 0.5, ys[pick] + 0.5].astype(np.float64)
    rays = Kinv @ np.c_[pts, np.ones(len(pts))].T
    denom = n @ rays
    if np.any(np.abs(denom) < 1e-9):
        return None
    X = rays * (c_new / denom)
    H1 = np.column_stack([h1, h2, o])
    uv1 = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), np.linalg.inv(H1)).reshape(-1, 2)
    a = np.polyfit(U @ X, uv1[:, 0], 1)[0]  # H1 units per metre along u
    b = np.polyfit(V @ X, uv1[:, 1], 1)[0]
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0 or b <= 0:
        return None
    H = H1 @ np.diag([a, b, 1.0])  # surface metres -> image
    # Re-measure the surface's extent in the corrected coordinates.
    uv2 = cv2.perspectiveTransform(np.c_[xs_ + 0.5, ys + 0.5].reshape(-1, 1, 2).astype(np.float64),
                                   np.linalg.inv(H)).reshape(-1, 2)
    u0, u1 = np.percentile(uv2[:, 0], [0.5, 99.5])
    v0, v1 = np.percentile(uv2[:, 1], [0.5, 99.5])
    H = H @ np.array([[1, 0, u0], [0, 1, v0], [0, 0, 1.0]])
    H /= H[2, 2]
    size = (float(u1 - u0), float(v1 - v0))
    if min(size) <= 0 or max(size) / max(min(size), 1e-6) > 50:
        return None
    rect = np.array([[0, 0], [size[0], 0], [size[0], size[1]], [0, size[1]]], np.float64)
    quad = cv2.perspectiveTransform(rect.reshape(-1, 1, 2), H).reshape(-1, 2)
    notes = [t for t in anchor.notes if not t.startswith("surface measured from depth")]
    notes.append(f"perspective from {cue}, scale from depth: "
                 f"{size[0]:.1f} m wide, {size[1]:.1f} m tall")
    return PlanarAnchor(quad, size, H, n, anchor.K, anchor.mask, notes, plane_c=c_new)


def _fit_line_ransac(xs: np.ndarray, ys: np.ndarray, tol: float, iters: int = 300,
                     seed: int = 0) -> tuple[np.ndarray, float] | None:
    """Homogeneous line through most of the points (x, y) within `tol` pixels, and the inlier share."""
    if len(xs) < 20:
        return None
    rng = np.random.default_rng(seed)
    P = np.c_[xs, ys, np.ones(len(xs))].astype(np.float64)
    best, best_in = None, None
    for _ in range(iters):
        i, j = rng.choice(len(P), 2, replace=False)
        if abs(xs[i] - xs[j]) < 0.1 * (xs.max() - xs.min() + 1):
            continue
        L = np.cross(P[i], P[j])
        L /= np.linalg.norm(L[:2])
        inl = np.abs(P @ L) < tol
        if best_in is None or inl.sum() > best_in.sum():
            best, best_in = L, inl
    if best is None:
        return None
    # Refine on the inliers: y = a x + b by least squares.
    a, b = np.polyfit(xs[best_in], ys[best_in], 1)
    L = np.array([a, -1.0, b])
    return L / np.linalg.norm(L[:2]), float(best_in.mean())


def _vp_from_outline(region: np.ndarray, min_share: float = 0.6) -> np.ndarray | None:
    """Horizontal vanishing point from the top and bottom edges of a wall's outline (the roof
    line and the ground line). None unless both edges are straight over most of the width."""
    cols = np.nonzero(region.any(0))[0]
    if len(cols) < 40:
        return None
    step = max(1, len(cols) // 400)
    cols = cols[::step]
    top = np.argmax(region[:, cols], axis=0)
    bottom = region.shape[0] - 1 - np.argmax(region[::-1, cols], axis=0)
    height = float(np.median(bottom - top))
    if height < 20:
        return None
    tol = max(2.0, 0.015 * height)
    t = _fit_line_ransac(cols.astype(float), top.astype(float), tol)
    b = _fit_line_ransac(cols.astype(float), bottom.astype(float), tol, seed=1)
    if t is None or b is None or t[1] < min_share or b[1] < min_share:
        return None
    vp = np.cross(t[0], b[0])
    n = np.linalg.norm(vp)
    return vp / n if n > 0 else None
