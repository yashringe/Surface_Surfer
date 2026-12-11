"""Pick surfaces by what they are ("wall", "ground", "roof") from their geometry alone.

SAM 2 has no text prompts, so "Find wall" cannot ask the segmenter. The depth model already
gives every surface a normal (camera coordinates: x right, y down, z forward, facing the camera)
and a size, and that is enough to tell the common building surfaces apart: a wall stands upright,
the ground faces up from the lower part of the photo, a roof faces up or slopes, above the walls.
"""

from __future__ import annotations

import re

WALL = {"wall", "walls", "facade", "façade", "side", "building", "brick", "bricks"}
GROUND = {"ground", "floor", "road", "street", "pavement", "path", "grass", "lawn", "yard"}
ROOF = {"roof", "rooftop", "roofs"}
CEILING = {"ceiling"}


def concept_kind(concept: str) -> str | None:
    words = set(re.findall(r"[a-zçà-ÿ]+", concept.lower()))
    for kind, names in (("wall", WALL), ("ground", GROUND), ("roof", ROOF), ("ceiling", CEILING)):
        if words & names:
            return kind
    return None


def pick_surfaces(surfaces: list[dict], concept: str, height: int, min_area: float = 0.004) -> list[dict]:
    """Surfaces that fit the concept, best first. `height` is the image height in pixels, the
    same frame as each surface's centroid."""
    kind = concept_kind(concept)
    if kind is None:
        return []
    scored = []
    for s in surfaces:
        if s["area_frac"] < min_area:
            continue
        _nx, ny, _nz = s["normal"]
        up = -ny  # 1 = faces straight up
        low = s["centroid"][1] / max(1, height)  # 0 top of the photo, 1 bottom
        flat = 1.0 if s["kind"] == "flat" else 0.35  # foliage and cloth are rarely what is meant
        if kind == "wall":
            if abs(ny) > 0.45:
                continue
            fit = 1.0 - abs(ny) / 0.45
        elif kind == "ground":
            if up < 0.6:
                continue
            fit = up * (0.5 + 0.5 * low)
        elif kind == "roof":
            if up < 0.25 or low > 0.75:
                continue
            fit = min(1.0, up / 0.6) * (1.2 - low)
        else:  # ceiling
            if ny < 0.6:
                continue
            fit = ny * (1.0 - 0.5 * low)
        scored.append((s["area_frac"] * flat * (0.5 + 0.5 * fit), s))
    scored.sort(key=lambda t: -t[0])
    if not scored:
        return []
    # Drop pieces far smaller than the best match (a window pane, a strip behind a tree trunk).
    best = scored[0][1]["area_frac"]
    return [s for _score, s in scored if s["area_frac"] >= 0.2 * best]
