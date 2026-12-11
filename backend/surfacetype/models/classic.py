"""Classical fallbacks used when the learned models are not installed or no GPU is present.

They keep the whole product usable for development, but they are not what ships:
- ClassicGeometry knows camera focal length (from vanishing points) but not depth, so it
  returns a fronto-parallel plane with very low confidence.
- ClassicSegmenter runs GrabCut from the user's clicks or box. It works on walls with
  distinct colour, and fails on cluttered scenes where SAM 3 does not.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..vision.lines import detect_segments, estimate_focal, find_vanishing_points
from .base import GeometryResult, Prompt, SegmentResult
from ..vision.geometry_utils import intrinsics_matrix, unproject


class ClassicGeometry:
    name = "classic"

    def __init__(self, nominal_depth_m: float = 10.0):
        self.nominal_depth_m = nominal_depth_m

    def estimate(self, rgb: np.ndarray) -> GeometryResult:
        h, w = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        segs = detect_segments(gray)
        vps = find_vanishing_points(segs)
        f, how = estimate_focal(segs, vps, w, h)
        K = intrinsics_matrix(f, w, h)
        depth = np.full((h, w), self.nominal_depth_m, np.float32)
        normals = np.zeros((h, w, 3), np.float32)
        normals[..., 2] = -1.0
        return GeometryResult(
            points=unproject(depth, K),
            depth=depth,
            normals=normals,
            valid=np.ones((h, w), bool),
            intrinsics=K,
            confidence=np.full((h, w), 0.05, np.float32),
            metric=False,
            source=self.name,
            notes=[
                f"focal length from {how}",
                "no depth model: depth and normals are placeholders (flat plane facing the camera)",
            ],
        )


class ClassicSegmenter:
    name = "classic"

    def __init__(self, work_side: int = 768):
        self.work_side = work_side

    def prepare(self, key: str, rgb: np.ndarray) -> None:  # nothing to cache
        return None

    def propose(self, key: str, rgb: np.ndarray, concept: str) -> list[SegmentResult]:
        return []

    @staticmethod
    def _colour_distance(lab: np.ndarray, samples: np.ndarray, k: int = 4) -> np.ndarray:
        """Distance of every pixel to the nearest colour cluster of the clicked samples, in
        units of that cluster's spread. Textured surfaces (brick and mortar) are multi-modal,
        so one mean and deviation would accept almost any colour."""
        k = min(k, len(samples))
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
        _, lab_ids, centers = cv2.kmeans(samples.astype(np.float32), k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
        best = np.full(lab.shape[:2], np.inf, np.float32)
        for c in range(k):
            members = samples[lab_ids.ravel() == c]
            if len(members) < 0.03 * len(samples):
                continue  # ignore stray clusters, e.g. a few pixels of a neighbouring object
            sd = members.std(0) + 3.0
            # Lightness counts less than chroma, so one surface in sun and in shade still
            # matches (walls are routinely lit unevenly).
            diff = (lab - centers[c]) / sd
            diff[..., 0] *= 0.5
            d = np.sqrt((diff**2).sum(-1))
            best = np.minimum(best, d)
        return best

    def segment(self, key: str, rgb: np.ndarray, prompt: Prompt) -> SegmentResult:
        h, w = rgb.shape[:2]
        s = min(1.0, self.work_side / max(h, w))
        small = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
        sh, sw = small.shape[:2]
        bgr = cv2.cvtColor(small, cv2.COLOR_RGB2BGR)
        lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
        pts = [(int(np.clip(x * s, 0, sw - 1)), int(np.clip(y * s, 0, sh - 1))) for x, y in prompt.points]
        pos = [p for p, l in zip(pts, prompt.labels) if l == 1]
        neg = [p for p, l in zip(pts, prompt.labels) if l == 0]

        mask = np.full((sh, sw), cv2.GC_PR_BGD, np.uint8)
        if prompt.box is not None:
            x0, y0, x1, y1 = (int(round(v * s)) for v in prompt.box)
            mask[:] = cv2.GC_BGD
            mask[max(0, y0):y1, max(0, x0):x1] = cv2.GC_PR_FGD
        if pos:
            # Pixels whose colour resembles the clicked areas start as probable foreground.
            r = max(3, int(0.03 * max(sh, sw)))
            samples = np.concatenate(
                [lab[max(0, y - r):y + r, max(0, x - r):x + r].reshape(-1, 3) for x, y in pos]
            )
            dist = self._colour_distance(lab, samples)
            similar = dist < 2.5
            if prompt.box is not None:
                similar &= mask == cv2.GC_PR_FGD
            mask[similar] = cv2.GC_PR_FGD
            # Colours far from every clicked sample are treated as certain background, which
            # stops GrabCut leaking into adjacent surfaces of similar overall tone.
            mask[dist > 4.0] = cv2.GC_BGD
            if neg:
                # An exclude click removes everything that looks like the clicked object, not
                # only the pixels under the cursor.
                # A small window: exclude clicks often land on thin objects (pipes, cables).
                rn = max(2, r // 4)
                neg_samples = np.concatenate(
                    [lab[max(0, y - rn):y + rn, max(0, x - rn):x + rn].reshape(-1, 3) for x, y in neg]
                )
                neg_dist = self._colour_distance(lab, neg_samples)
                mask[(neg_dist < 2.5) & (neg_dist < dist)] = cv2.GC_BGD
        seed_r = max(2, int(0.012 * max(sh, sw)))
        for x, y in pos:
            cv2.circle(mask, (x, y), seed_r, cv2.GC_FGD, -1)
        for x, y in neg:
            cv2.circle(mask, (x, y), seed_r, cv2.GC_BGD, -1)
        if not (mask == cv2.GC_PR_FGD).any() and not (mask == cv2.GC_FGD).any():
            return SegmentResult(np.zeros((h, w), bool), 0.0, self.name)

        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        try:
            cv2.grabCut(bgr, mask, None, bgd, fgd, 5, cv2.GC_INIT_WITH_MASK)
        except cv2.error:
            pass  # degenerate seeds: keep the initial mask
        fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        # Keep the regions the user clicked, plus large regions of the same surface that an
        # occluder (a pipe, a person) splits off from them. Small specks are dropped.
        n, cc, stats, _ = cv2.connectedComponentsWithStats(fg)
        areas = stats[:, cv2.CC_STAT_AREA]
        clicked = {int(cc[y, x]) for x, y in pos if cc[y, x] > 0}
        if not clicked and n > 1:
            clicked = {int(np.argmax(areas[1:])) + 1}
        if clicked:
            ref = max(areas[i] for i in clicked)
            keep = clicked | {i for i in range(1, n) if areas[i] >= 0.15 * ref}
            negative = {int(cc[y, x]) for x, y in neg if cc[y, x] > 0}
            fg = np.isin(cc, list(keep - negative)).astype(np.uint8)

        full = cv2.resize(fg * 255, (w, h), interpolation=cv2.INTER_LINEAR) > 127
        return SegmentResult(full, 0.3 if full.any() else 0.0, self.name)
