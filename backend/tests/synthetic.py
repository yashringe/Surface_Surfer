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
