"""Write text on a planar surface of a photo, from the command line.

Example (the roof in Kun's house photo):
    python scripts/write_text.py house.png out.png --text SAM \
        --include 290,220 200,265 380,190 --exclude 60,300 470,350 250,310 40,100

--include / --exclude are clicks in image pixels, exactly as in the app.
"""

from __future__ import annotations

import argparse

import numpy as np
from PIL import Image

from surfacetype.anchor import fit_quad, largest_component, planar_anchor_from_quad
from surfacetype.config import settings
from surfacetype.models.base import Prompt
from surfacetype.models.registry import ModelRegistry
from surfacetype.render import PaintStyle, TextItem, composite_paint, project_coverage


def xy(s: str) -> tuple[int, int]:
    x, y = s.split(",")
    return int(x), int(y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("out")
    ap.add_argument("--text", required=True)
    ap.add_argument("--include", nargs="+", type=xy, required=True)
    ap.add_argument("--exclude", nargs="*", type=xy, default=[])
    ap.add_argument("--colour", default="245,245,242", help="sRGB, e.g. 255,255,255")
    ap.add_argument("--height", type=float, default=0.42, help="cap height as a fraction of the surface height")
    args = ap.parse_args()

    img = np.asarray(Image.open(args.image).convert("RGB"))
    h, w = img.shape[:2]
    pts = args.include + args.exclude
    labels = [1] * len(args.include) + [0] * len(args.exclude)
    seg = ModelRegistry(settings).segmenter()
    mask = seg.segment(args.image, img, Prompt(points=pts, labels=labels)).mask
    mask = largest_component(mask, args.include[0])

    anchor = planar_anchor_from_quad(fit_quad(mask), (w, h), mask)
    for n in anchor.notes:
        print(n)
    item = TextItem(args.text, (anchor.size[0] / 2, anchor.size[1] / 2), args.height * anchor.size[1])
    cov = project_coverage(anchor, [item], (w, h))
    colour = tuple(int(c) for c in args.colour.split(","))
    out = composite_paint(img, cov, mask, PaintStyle(colour_srgb=colour))
    Image.fromarray(out).save(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
