"""Synthetic building photo with known geometry, for tests and demos.

A brick wall seen at an angle (known homography), a sky band above, a grey downpipe in
front of the wall, and a dark pavement below. Returns the image and ground-truth masks.
"""

from __future__ import annotations

import cv2
import numpy as np


def brick_texture(w: int = 1200, h: int = 800, brick=(60, 24), mortar: int = 3, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), (205, 200, 190), np.uint8)  # mortar
    bw, bh = brick
    for row, y in enumerate(range(0, h, bh)):
        off = (bw // 2) * (row % 2)
        for x in range(-off, w, bw):
            base = np.array([150, 70, 50]) + rng.integers(-18, 18, 3)
            cv2.rectangle(img, (x + mortar, y + mortar), (x + bw - mortar, y + bh - mortar), base.tolist(), -1)
    noise = rng.normal(0, 7, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def building_scene(width: int = 960, height: int = 640) -> dict[str, np.ndarray]:
    tex = brick_texture()
    th, tw = tex.shape[:2]
    # Wall quad in the image: receding to the right (left edge taller than the right edge).
    dst = np.float32([[110, 90], [880, 170], [880, 500], [110, 590]])
    src = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
    Hm = cv2.getPerspectiveTransform(src, dst)

    img = np.zeros((height, width, 3), np.uint8)
    yy = np.linspace(0, 1, height)[:, None]
    img[:] = (np.stack([150 + 60 * yy, 190 + 40 * yy, 235 + 0 * yy], -1)).astype(np.uint8)  # sky
    ground = np.zeros((height, width), np.uint8)
    cv2.fillPoly(ground, [np.int32([[0, 560], [width, 470], [width, height], [0, height]])], 1)
    img[ground > 0] = (70, 70, 72)

    wall = cv2.warpPerspective(tex, Hm, (width, height))
    wall_mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(wall_mask, [dst.astype(np.int32)], 1)
    # Soft lighting gradient across the wall: brighter on the left.
    light = np.linspace(1.15, 0.75, width)[None, :, None]
    wall = np.clip(wall * light, 0, 255).astype(np.uint8)
    img[wall_mask > 0] = wall[wall_mask > 0]

    pipe = np.zeros((height, width), np.uint8)
    cv2.rectangle(pipe, (520, 100), (540, 560), 1, -1)
    img[pipe > 0] = (110, 115, 120)
    shade = np.linspace(0.8, 1.2, 21)[None, :, None]
    img[100:561, 520:541] = np.clip(img[100:561, 520:541] * shade, 0, 255).astype(np.uint8)

    wall_visible = (wall_mask > 0) & (pipe == 0)
    return {"image": img, "wall": wall_visible, "pipe": pipe > 0, "homography": Hm}


def corner_scene(width: int = 960, height: int = 640) -> dict:
    """A building corner seen from outside: front face (A) and side face (B), a tree in front
    of face A and a recessed window in face A. Returns metric geometry like a depth model would,
    plus ground-truth masks. Camera: OpenCV convention, metres."""
    f = 0.8 * width
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
    # Corner edge at x=0.5 m, 10 m away; face A turns 35 degrees away to the left, B 55 to the right.
    corner = np.array([0.5, 0.0, 10.0])
    def plane(yaw_deg):
        a = np.radians(yaw_deg)
        n = np.array([np.sin(a), 0.0, -np.cos(a)])  # facing the camera
        return n, float(n @ corner)
    nA, cA = plane(-35.0)
    nB, cB = plane(55.0)
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    rays = np.stack([(u - K[0, 2]) / f, (v - K[1, 2]) / f, np.ones_like(u)], -1)
    tA = cA / (rays @ nA)
    tB = cB / (rays @ nB)
    t = np.maximum(tA, tB)  # entry point into the convex corner
    onA = tA >= tB
    P = rays * t[..., None]
    building = (P[..., 1] > -3.0) & (P[..., 1] < 2.0) & (t > 0) & (t < 40)
    normals = np.where(onA[..., None], nA, nB).astype(np.float32)
    depth = t.copy()
    # Window: a 2 m x 1.5 m opening on face A, recessed 0.4 m.
    ux = np.cross(nA, [0, 1.0, 0]); ux /= np.linalg.norm(ux)
    rel = P - corner
    s_along = rel @ ux
    win = building & onA & (s_along < -2.0) & (s_along > -4.0) & (P[..., 1] > -1.0) & (P[..., 1] < 0.5)
    depth = np.where(win, depth + 0.4 / np.maximum(rays @ -nA, 1e-3), depth)
    # Tree: a 0.6 m wide trunk-and-crown slab 3 m in front of the wall.
    tree = building & (u > 250) & (u < 300)
    depth = np.where(tree, depth - 3.0, depth)
    normals = np.where(tree[..., None], np.array([0, 0, -1.0]), normals).astype(np.float32)
    depth = np.where(building, depth, 50.0).astype(np.float32)
    points = (rays * depth[..., None]).astype(np.float32)

    img = np.zeros((height, width, 3), np.uint8)
    img[:] = (170, 200, 235)
    img[building & onA] = (150, 70, 55)
    img[building & ~onA] = (120, 55, 45)
    # Mortar courses every 0.25 m of height, as on a brick wall.
    courses = building & ~(P[..., 1] % 0.25 < 0.03)
    img[building & ~courses] = (205, 195, 185)
    img[win] = (60, 70, 80)
    img[tree] = (60, 110, 50)
    rng = np.random.default_rng(1)
    img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    faceA = building & onA & ~win & ~tree
    return {"image": img, "K": K, "depth": depth, "normals": normals, "points": points,
            "valid": building, "building": building, "faceA": faceA, "faceB": building & ~onA & ~tree,
            "tree": tree, "window": win, "nA": nA, "cA": cA}


def cloth_scene(width: int = 640, height: int = 480) -> dict:
    """A curtain with vertical folds hanging 4 m in front of a flat back wall at 6 m.
    The cloth's depth follows z = 4 + 0.12 sin(2 pi X / 0.6) (X across, metres)."""
    f = 0.9 * width
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    rx, ry = (u - K[0, 2]) / f, (v - K[1, 2]) / f
    # Solve z = 4 + a sin(k x) with x = rx z by fixed-point iteration (converges: |a k rx| < 1).
    a, k = 0.12, 2 * np.pi / 0.6
    z = np.full_like(rx, 4.0)
    for _ in range(30):
        z = 4.0 + a * np.sin(k * rx * z)
    X, Y = rx * z, ry * z
    cloth = (np.abs(X) < 1.1) & (Y > -1.0) & (Y < 1.0)
    depth = np.where(cloth, z, 6.0)
    points = np.stack([rx * depth, ry * depth, depth], -1).astype(np.float32)
    # Normals: cloth surface z - a sin(k x) = 4 -> gradient (-a k cos(kx), 0, 1), facing camera.
    nc = np.stack([a * k * np.cos(k * X), np.zeros_like(X), -np.ones_like(X)], -1)
    nc /= np.linalg.norm(nc, axis=-1, keepdims=True)
    normals = np.where(cloth[..., None], nc, np.array([0, 0, -1.0])).astype(np.float32)
    shade = np.clip(-nc @ _unit3([0.5, -0.3, -1.0]), 0.2, 1.0)  # light from the upper left
    img = np.zeros((height, width, 3), np.float64)
    img[:] = (200, 200, 190)
    img[cloth] = (np.array([60, 90, 160]) * shade[cloth, None])
    img = np.clip(img, 0, 255).astype(np.uint8)
    return {"image": img, "K": K, "points": points, "normals": normals, "valid": np.ones_like(cloth),
            "cloth": cloth, "wall": ~cloth, "a": a, "k": k}


def _unit3(v):
    v = np.asarray(v, float)
    return -v / np.linalg.norm(v)


def wall_ground_scene(width: int = 640, height: int = 480, fillet: float = 0.6) -> dict:
    """A wall facing the camera 8 m away standing on the ground (camera 1.5 m above it),
    with the crease between them rounded over `fillet` metres. Depth models blur creases like
    this, so neighbouring normals never jump: only the region as a whole shows two planes."""
    f = 0.9 * width
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    rays = np.stack([(u - K[0, 2]) / f, (v - K[1, 2]) / f, np.ones_like(u)], -1)
    # Profile in the (z, y) plane, y down: wall z = 8 for y < 1.5 - r, ground y = 1.5 for
    # z < 8 - r, quarter circle of radius r centred at (8 - r, 1.5 - r) in between.
    r, Zw, Yg = fillet, 8.0, 1.5
    t = np.full(u.shape, np.inf)
    nrm = np.zeros(u.shape + (3,))
    tw = Zw / rays[..., 2]
    yw = rays[..., 1] * tw
    on_w = yw < Yg - r
    t = np.where(on_w, tw, t)
    tg = Yg / np.maximum(rays[..., 1], 1e-9)
    zg = rays[..., 2] * tg
    on_g = (rays[..., 1] > 0) & (zg < Zw - r) & ~on_w
    t = np.where(on_g, tg, t)
    # Fillet: solve |(t*ry, t*rz) - (cy, cz)| = r for the ray (in the y-z plane; x is free).
    cy, cz = Yg - r, Zw - r
    a = rays[..., 1] ** 2 + rays[..., 2] ** 2
    b = -2 * (rays[..., 1] * cy + rays[..., 2] * cz)
    cc = cy ** 2 + cz ** 2 - r ** 2
    disc = b ** 2 - 4 * a * cc
    tf = (-b + np.sqrt(np.maximum(disc, 0))) / (2 * a)  # far intersection: the convex side faces us
    yf, zf = rays[..., 1] * tf, rays[..., 2] * tf
    on_f = (disc >= 0) & (yf >= cy) & (zf >= cz) & ~on_w & ~on_g
    t = np.where(on_f, tf, t)
    valid = np.isfinite(t)
    P = rays * np.where(valid, t, 1.0)[..., None]
    nrm[on_w] = (0, 0, -1)
    nrm[on_g] = (0, -1, 0)
    d = np.stack([np.zeros_like(yf), yf - cy, zf - cz], -1)
    d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
    nrm = np.where(on_f[..., None], -d, nrm)  # pointing back towards the camera side
    img = np.full((height, width, 3), 150, np.uint8)
    img[on_w] = (170, 90, 70)
    img[on_g | on_f] = (110, 110, 100)
    return {"image": img, "K": K, "points": P.astype(np.float32), "normals": nrm.astype(np.float32),
            "valid": valid, "wall": on_w, "ground": on_g}
