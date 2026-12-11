"""Writing on a Surface Anchor: lay text out in surface coordinates, map it into the photo,
and composite it so it inherits the surface's lighting and texture.

Paint model (linear light): a pixel's irradiance is its luminance divided by the surface's
albedo, E = L / a. A painted pixel is paint_albedo * E. Everything that varies per pixel on
the original surface (sun gradients, ribs of corrugated metal, grime shading, noise) lives in
E, so the paint carries it too. The photo outside the strokes is untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .anchor import PlanarAnchor
from .vision.filters import to_linear, to_srgb_u8

# Bold sans-serif fonts that ship with Windows, macOS and common Linux distributions.
_BOLD_FONTS = [
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "DejaVuSans-Bold.ttf",  # bare names are looked up by FreeType in system font folders
    "arialbd.ttf",
]


def _first_font() -> str | None:
    for path in _BOLD_FONTS:
        try:
            ImageFont.truetype(path, 12)
            return path
        except OSError:
            continue
    return None


DEFAULT_FONT = _first_font()


def _font(path: str | None, size: int) -> ImageFont.FreeTypeFont:
    if path:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)  # Pillow's bundled font, always available


@dataclass
class TextItem:
    text: str
    center: tuple[float, float]  # surface coordinates (u, v)
    height: float  # cap height in surface units
    rotation_deg: float = 0.0
    font_path: str | None = DEFAULT_FONT


@dataclass
class PaintStyle:
    colour_srgb: tuple[int, int, int] = (245, 245, 242)
    opacity: float = 0.96
    # Assumed exposure: the surface's median pixel receives this fraction of the light that
    # would make a white (albedo 1) surface clip. Used to recover absolute surface albedo,
    # which a single photo does not determine on its own.
    exposure_ref: float = 0.6


def rasterize_text(item: TextItem, size: tuple[float, float], px_per_unit: float) -> np.ndarray:
    """Coverage in [0,1] of the text on a surface-space raster."""
    W, H = int(size[0] * px_per_unit) + 1, int(size[1] * px_per_unit) + 1
    canvas = Image.new("L", (W, H), 0)
    cap_px = item.height * px_per_unit
    # Find the font size whose cap height ("H" glyph) matches the requested height.
    probe = _font(item.font_path, 200)
    bb = probe.getbbox("H")
    font = _font(item.font_path, max(4, int(round(200 * cap_px / (bb[3] - bb[1])))))
    tb = font.getbbox(item.text)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    layer = Image.new("L", (tw + 4, th + 4), 0)
    ImageDraw.Draw(layer).text((2 - tb[0], 2 - tb[1]), item.text, fill=255, font=font)
    if item.rotation_deg:
        layer = layer.rotate(-item.rotation_deg, resample=Image.BICUBIC, expand=True)
    cx, cy = item.center[0] * px_per_unit, item.center[1] * px_per_unit
    canvas.paste(layer, (int(round(cx - layer.width / 2)), int(round(cy - layer.height / 2))), layer)
    return np.asarray(canvas, np.float32) / 255.0


def project_coverage(anchor: PlanarAnchor, items: list[TextItem], image_size: tuple[int, int],
                     supersample: int = 3, blur_sigma: float = 0.5) -> np.ndarray:
    """Text coverage in image space, antialiased by supersampling, clipped to the surface."""
    w, h = image_size
    # Enough surface resolution that every image pixel gets several surface samples.
    quad_extent = max(np.ptp(anchor.quad[:, 0]), np.ptp(anchor.quad[:, 1]))
    ppu = supersample * 2.0 * quad_extent / max(anchor.size[0], 1e-6)
    cov = np.zeros((int(anchor.size[1] * ppu) + 1, int(anchor.size[0] * ppu) + 1), np.float32)
    for it in items:
        cov = np.maximum(cov, rasterize_text(it, anchor.size, ppu)[: cov.shape[0], : cov.shape[1]])
    S = np.diag([supersample, supersample, 1.0]) @ anchor.H @ np.diag([1 / ppu, 1 / ppu, 1.0])
    big = cv2.warpPerspective(cov, S, (w * supersample, h * supersample), flags=cv2.INTER_LINEAR)
    small = cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    if blur_sigma > 0:  # match the photo's own softness, before clipping to the surface
        small = cv2.GaussianBlur(small, (0, 0), blur_sigma)
    m = anchor.mask.astype(np.float32)
    # Soften the surface edge inwards only: ink never spills onto an occluder in front.
    clip = np.minimum(m, cv2.GaussianBlur(m, (3, 3), 0.7))
    return np.clip(small * clip, 0, 1)


@dataclass
class Appearance:
    surface_albedo: float  # luminance albedo assumed for the selected surface
    illuminant: np.ndarray  # (3,) linear RGB tint of the light, luminance 1


def surface_appearance(rgb_u8: np.ndarray, surface_mask: np.ndarray, exposure_ref: float = 0.6) -> Appearance:
    """What the browser compositor needs to paint with the surface's own light."""
    lin = to_linear(rgb_u8)
    lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    med = float(np.median(lum[surface_mask])) if surface_mask.any() else float(np.median(lum))
    # Colour of the light: the surface's own chroma is its paint, so take the illuminant tint
    # from the scene's brightest near-neutral pixels (sky-lit concrete, gravel, trim).
    return Appearance(float(np.clip(med / exposure_ref, 0.02, 0.9)), _illuminant(lin))


def composite_paint(rgb_u8: np.ndarray, coverage: np.ndarray, surface_mask: np.ndarray,
                    style: PaintStyle) -> np.ndarray:
    """Reference implementation of the paint style; the browser shader mirrors it."""
    lin = to_linear(rgb_u8)
    lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    app = surface_appearance(rgb_u8, surface_mask, style.exposure_ref)
    E = np.clip(lum / app.surface_albedo, 0.0, 1.5)
    illum = app.illuminant
    paint = to_linear(np.array(style.colour_srgb, np.uint8)[None, None, :])[0, 0]
    painted = paint[None, None, :] * illum[None, None, :] * E[..., None]
    a = coverage * style.opacity
    out = to_srgb_u8(lin * (1 - a[..., None]) + painted * a[..., None])
    untouched = a <= 1e-4
    out[untouched] = rgb_u8[untouched]  # bit-exact original outside the ink
    return out


def _illuminant(lin: np.ndarray) -> np.ndarray:
    s = lin.reshape(-1, 3)
    lum = s @ np.array([0.2126, 0.7152, 0.0722])
    sat = (s.max(1) - s.min(1)) / (s.max(1) + 1e-6)
    pick = (sat < 0.15) & (lum > np.percentile(lum, 70)) & (lum < np.percentile(lum, 99.5))
    if pick.sum() < 50:
        return np.ones(3, np.float32)
    c = s[pick].mean(0)
    c = c / (c @ np.array([0.2126, 0.7152, 0.0722]))
    return (0.5 + 0.5 * c).astype(np.float32)  # half-strength: grey-world estimates overshoot


def save(path: str | Path, rgb: np.ndarray) -> None:
    Image.fromarray(rgb).save(path)
