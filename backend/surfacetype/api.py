"""HTTP API.

    GET  /api/health                         which model backends are active
    POST /api/images                         upload a photo (multipart field "file")
    GET  /api/images/{id}                    image metadata (+ analysis summary when done)
    GET  /api/images/{id}/image.png          EXIF-corrected working copy
    POST /api/images/{id}/analyze            run (or return cached) scene analysis
    GET  /api/images/{id}/layers/{name}.png  debug overlay previews
    POST /api/images/{id}/segment            interactive selection from clicks and/or a box
    POST /api/images/{id}/propose            automatic selection by concept, e.g. "wall"
"""

from __future__ import annotations

import base64
import io
import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, Field

from . import __version__
from .config import Settings, settings as default_settings
from .models.base import Prompt, SegmentResult
from .models.registry import ModelRegistry
from .anchor import (
    fit_quad,
    interior_point,
    metric_anchor,
    order_quad,
    planar_anchor_from_quad,
    plane_from_points,
    planar_region,
    quad_fit_score,
    refine_with_lines,
    visible_with_corrected_corners,
)
from .pipeline import ANALYSIS_VERSION, analyze
from .render import surface_appearance
from .vision.geometry_utils import unproject
from .vision.planar import restrict_to_plane
from .store import ImageStore, NotFound, StoreError


class ClickPoint(BaseModel):
    x: float
    y: float
    label: int = Field(1, ge=0, le=1, description="1 includes the point, 0 excludes it")


class SegmentRequest(BaseModel):
    points: list[ClickPoint] = Field(default_factory=list, max_length=64)
    box: tuple[float, float, float, float] | None = None


class ProposeRequest(BaseModel):
    concept: str = Field("wall", min_length=1, max_length=60)
    max_results: int = Field(5, ge=1, le=20)


class AnchorRequest(BaseModel):
    mask_png: str = Field(..., description="base64 PNG, white = selected surface, full image size")
    quad: list[tuple[float, float]] | None = Field(
        None, min_length=4, max_length=4, description="user-corrected corners TL, TR, BR, BL; overrides the fit"
    )
    seed: tuple[float, float] | None = Field(
        None, description="a point on the wanted face (the first click); picks one face when the selection spans several"
    )


class AnchorOut(BaseModel):
    kind: str
    quad: list[tuple[float, float]]  # TL, TR, BR, BL image corners
    size: tuple[float, float]  # surface (u, v) extent; u spans 1 unit
    homography: list[float]  # 3x3 row-major, surface (u, v) -> image (x, y)
    normal: tuple[float, float, float]
    fit_score: float  # 1 = the outline is a clean four-sided shape
    depth_check: dict | None  # agreement with the depth model's plane, when one ran
    appearance: dict
    notes: list[str]
    visible_png: str  # base64 PNG: where ink may appear (surface minus occluders)


class MaskOut(BaseModel):
    mask_png: str  # base64 PNG, single channel, 255 = selected
    bbox: tuple[int, int, int, int] | None  # x0, y0, x1, y1 (exclusive)
    area_px: int
    score: float
    source: str
    label: str | None = None


def _png_b64(mask: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255).save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()


def _mask_out(r: SegmentResult) -> MaskOut:
    m = r.mask.astype(bool)
    ys, xs = np.nonzero(m)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if xs.size else None
    return MaskOut(
        mask_png=_png_b64(m),
        bbox=bbox,
        area_px=int(m.sum()),
        score=round(r.score, 4),
        source=r.source,
        label=r.label,
    )


def _camera(store: ImageStore, image_id: str) -> np.ndarray | None:
    """Intrinsics from the depth model, if it ran; otherwise the anchor estimates focal length
    from the surface's own corners."""
    a = store.load_analysis(image_id)
    if not a or not a["geometry"]["metric"]:
        return None
    return np.array(a["camera"]["intrinsics"], dtype=np.float64)


def _depth_check(store: ImageStore, image_id: str, mask: np.ndarray, normal: np.ndarray) -> dict | None:
    a = store.load_analysis(image_id)
    if not a or not a["geometry"]["metric"]:
        return None
    depth = store.load_array(image_id, "depth")
    valid = store.load_array(image_id, "valid")
    s = a["analysis_size"]["scale"]
    K = np.array(a["camera"]["intrinsics"], dtype=np.float64)
    K[:2] *= s
    small = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(depth.shape[::-1], Image.NEAREST)) > 127
    fit = plane_from_points(unproject(depth, K), small, valid)
    if fit is None:
        return None
    n, inliers = fit
    angle = float(np.degrees(np.arccos(np.clip(abs(n @ normal), 0, 1))))
    return {"angle_deg": round(angle, 1), "inlier_ratio": round(inliers, 3), "normal": [float(v) for v in n]}


def _trim_to_plane(store: ImageStore, image_id: str, mask: np.ndarray, seeds: list[tuple[float, float]]) -> np.ndarray | None:
    """Cut a click selection down to the flat surface under the clicks, when a depth model ran."""
    a = store.load_analysis(image_id)
    if not a or not a["geometry"]["metric"]:
        return None
    try:
        depth = store.load_array(image_id, "depth")
        normals = store.load_array(image_id, "normals")
        valid = store.load_array(image_id, "valid")
    except Exception:
        return None
    K = np.array(a["camera"]["intrinsics"], dtype=np.float64)
    K[:2] *= a["analysis_size"]["scale"]
    trim = restrict_to_plane(mask, seeds, depth, normals, valid, K)
    return trim.mask if trim is not None else None


def _measured_face(store: ImageStore, image_id: str, mask: np.ndarray,
                   seed: tuple[float, float] | None, rgb: np.ndarray | None = None):
    """One planar face of the selection, measured from the depth model: the face under `seed`,
    without other faces, things in front (trees, poles) or recesses (windows, doors).
    Returns (anchor, full-resolution visible mask) or None when there is no usable depth."""
    a = store.load_analysis(image_id)
    if not a or not a["geometry"]["metric"]:
        return None
    try:
        depth = store.load_array(image_id, "depth")
        normals = store.load_array(image_id, "normals")
        valid = store.load_array(image_id, "valid").astype(bool)
    except (NotFound, StoreError, OSError):
        return None
    s = a["analysis_size"]["scale"]
    K = np.array(a["camera"]["intrinsics"], dtype=np.float64)
    K[:2] *= s
    h, w = depth.shape
    H_full, W_full = mask.shape
    small = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.5
    if seed is None:
        sx, sy = interior_point(mask)
    else:
        sx, sy = seed
    found = planar_region(unproject(depth, K), normals, valid, small, (int(sx * w / W_full), int(sy * h / H_full)))
    if found is None:
        return None
    region, n, c = found
    if region.sum() < 0.02 * small.sum() or region.sum() < 100:
        return None
    up = cv2.resize(region.astype(np.float32), (W_full, H_full), interpolation=cv2.INTER_LINEAR) > 0.5
    visible = up & mask
    if visible.sum() < 100:
        return None
    try:
        anchor = metric_anchor(region, n, c, K, visible)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not np.all(np.isfinite(anchor.H)) or min(anchor.size) <= 0:
        return None
    if rgb is not None:
        anchor = refine_with_lines(anchor, rgb, visible) or anchor
    dropped = 1 - visible.sum() / mask.sum()
    if dropped > 0.05:
        anchor.notes.append(f"kept the clicked face only: {dropped:.0%} of the selection is another face, "
                            "in front of the wall or set back from it")
    return anchor, visible


def create_app(settings: Settings = default_settings) -> FastAPI:
    app = FastAPI(title="SurfaceType", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    store = ImageStore(settings.data_dir, settings.upload_max_pixels)
    models = ModelRegistry(settings)

    @app.exception_handler(NotFound)
    async def _nf(_, exc):  # type: ignore[no-untyped-def]
        from fastapi.responses import JSONResponse

        return JSONResponse({"detail": f"not found: {exc}"}, status_code=404)

    @app.exception_handler(StoreError)
    async def _bad(_, exc):  # type: ignore[no-untyped-def]
        from fastapi.responses import JSONResponse

        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.get("/api/health")
    def health() -> dict:
        return {
            "version": __version__,
            "analysis_version": ANALYSIS_VERSION,
            "models": models.status or {"geometry": "not loaded yet", "segmenter": "not loaded yet"},
        }

    @app.post("/api/images")
    async def upload(file: UploadFile = File(...)) -> dict:
        data = bytearray()
        while chunk := await file.read(1 << 20):
            data += chunk
            if len(data) > settings.upload_max_bytes:
                raise HTTPException(413, "image too large")
        img = store.put(bytes(data), file.filename or "upload")
        return {"id": img.id, "width": img.width, "height": img.height}

    @app.get("/api/images/{image_id}")
    def meta(image_id: str) -> dict:
        img = store.get(image_id)
        return {"id": img.id, "width": img.width, "height": img.height, "analysis": store.load_analysis(image_id)}

    @app.get("/api/images/{image_id}/image.png")
    def image_file(image_id: str) -> FileResponse:
        return FileResponse(store.get(image_id).path, media_type="image/png")

    @app.post("/api/images/{image_id}/analyze")
    def run_analysis(image_id: str, force: bool = False) -> dict:
        cached = store.load_analysis(image_id)
        if cached and cached.get("version") == ANALYSIS_VERSION and not force:
            return cached
        return analyze(store, models, image_id, settings.analysis_max_side)

    @app.get("/api/images/{image_id}/layers/{name}.png")
    def layer(image_id: str, name: str) -> FileResponse:
        p = store.layer_path(image_id, name, "png")
        if not p.exists():
            raise HTTPException(404, "layer not computed; run analyze first")
        return FileResponse(p, media_type="image/png")

    @app.post("/api/images/{image_id}/segment", response_model=MaskOut)
    def segment(image_id: str, req: SegmentRequest) -> MaskOut:
        if not req.points and req.box is None:
            raise HTTPException(422, "give at least one point or a box")
        img = store.get(image_id)
        for p in req.points:
            if not (0 <= p.x < img.width and 0 <= p.y < img.height):
                raise HTTPException(422, "point outside the image")
        rgb = store.load_rgb(image_id)
        prompt = Prompt(
            points=[(p.x, p.y) for p in req.points],
            labels=[p.label for p in req.points],
            box=req.box,
        )
        result = models.segmenter().segment(image_id, rgb, prompt)
        seeds = [(p.x, p.y) for p in req.points if p.label == 1]
        trimmed = _trim_to_plane(store, image_id, result.mask, seeds) if seeds else None
        if trimmed is not None:
            result = SegmentResult(mask=trimmed, score=result.score, source=result.source, logits=result.logits,
                                   label=result.label)
        return _mask_out(result)

    @app.post("/api/images/{image_id}/anchors", response_model=AnchorOut)
    def make_anchor(image_id: str, req: AnchorRequest) -> AnchorOut:
        img = store.get(image_id)
        try:
            raw = Image.open(io.BytesIO(base64.b64decode(req.mask_png, validate=True))).convert("L")
        except Exception as exc:
            raise HTTPException(422, f"mask_png is not a PNG: {exc}") from exc
        if raw.size != (img.width, img.height):
            raw = raw.resize((img.width, img.height), Image.NEAREST)
        mask = np.asarray(raw) > 127
        if mask.sum() < 100:
            raise HTTPException(422, "selection is too small")
        rgb = store.load_rgb(image_id)
        if req.quad is not None:
            quad = order_quad(np.array(req.quad, dtype=np.float64))
            visible = visible_with_corrected_corners(mask, quad, rgb)
        else:
            measured = _measured_face(store, image_id, mask, req.seed, rgb)
            if measured is not None:
                anchor, region = measured
                app_ = surface_appearance(rgb, region)
                return AnchorOut(
                    kind="plane",
                    quad=[tuple(map(float, p)) for p in anchor.quad],
                    size=anchor.size,
                    homography=[float(v) for v in anchor.H.ravel()],
                    normal=tuple(float(v) for v in anchor.normal),
                    fit_score=round(quad_fit_score(region, anchor.quad), 3),
                    depth_check={"angle_deg": 0.0, "inlier_ratio": 1.0, "normal": [float(v) for v in anchor.normal]},
                    appearance={"surface_albedo": app_.surface_albedo, "illuminant": [float(c) for c in app_.illuminant]},
                    notes=anchor.notes,
                    visible_png=_png_b64(region),
                )
            quad = fit_quad(mask)
            visible = mask
        anchor = planar_anchor_from_quad(quad, (img.width, img.height), visible, _camera(store, image_id))
        notes = list(anchor.notes)
        if req.quad is not None:
            notes.append("corners set by hand")
        depth_check = _depth_check(store, image_id, mask, anchor.normal)
        if depth_check and depth_check["angle_deg"] > 20:
            notes.append("the depth model disagrees with the outline: the surface may be curved or not rectangular")
        app_ = surface_appearance(rgb, mask)
        return AnchorOut(
            kind="plane",
            quad=[tuple(map(float, p)) for p in anchor.quad],
            size=anchor.size,
            homography=[float(v) for v in anchor.H.ravel()],
            normal=tuple(float(v) for v in anchor.normal),
            fit_score=round(quad_fit_score(mask, quad), 3),
            depth_check=depth_check,
            appearance={"surface_albedo": app_.surface_albedo, "illuminant": [float(c) for c in app_.illuminant]},
            notes=notes,
            visible_png=_png_b64(visible),
        )

    @app.post("/api/images/{image_id}/propose", response_model=list[MaskOut])
    def propose(image_id: str, req: ProposeRequest) -> list[MaskOut]:
        rgb = store.load_rgb(image_id)
        results = models.segmenter().propose(image_id, rgb, req.concept)
        return [_mask_out(r) for r in results[: req.max_results]]

    return app


app = create_app()
