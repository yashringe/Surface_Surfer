"""On-disk store for uploaded images and their cached analysis layers.

Layout, one folder per image (id = first 16 hex chars of the content hash):

    data/images/<id>/original.<ext>   the untouched upload
    data/images/<id>/image.png        EXIF-corrected RGB working copy
    data/images/<id>/meta.json        size, source name
    data/images/<id>/analysis.json    scene analysis summary, once analysed
    data/images/<id>/layers/*.npy     float layers (depth, normals, shading...)
    data/images/<id>/layers/*.png     8-bit previews for the debug overlays
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

_ID_RE = re.compile(r"^[0-9a-f]{16}$")
_LAYER_RE = re.compile(r"^[a-z0-9_]{1,40}$")


class StoreError(ValueError):
    """The request names something invalid (bad id, unreadable image...)."""


class NotFound(LookupError):
    pass


@dataclass(frozen=True)
class StoredImage:
    id: str
    width: int
    height: int
    path: Path


class ImageStore:
    def __init__(self, root: Path, max_pixels: int = 64_000_000):
        self.root = Path(root) / "images"
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_pixels = max_pixels

    # ---- paths -----------------------------------------------------------
    def _dir(self, image_id: str) -> Path:
        if not _ID_RE.match(image_id):
            raise StoreError("invalid image id")
        return self.root / image_id

    def _existing_dir(self, image_id: str) -> Path:
        d = self._dir(image_id)
        if not (d / "image.png").exists():
            raise NotFound(image_id)
        return d

    def layer_path(self, image_id: str, name: str, ext: str) -> Path:
        if not _LAYER_RE.match(name) or ext not in ("npy", "png", "json"):
            raise StoreError("invalid layer name")
        return self._existing_dir(image_id) / "layers" / f"{name}.{ext}"

    # ---- images ----------------------------------------------------------
    def put(self, data: bytes, filename: str = "upload") -> StoredImage:
        image_id = hashlib.sha256(data).hexdigest()[:16]
        d = self._dir(image_id)
        if (d / "image.png").exists():
            return self.get(image_id)

        Image.MAX_IMAGE_PIXELS = self.max_pixels
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except Exception as exc:  # PIL raises many types for bad input
            raise StoreError(f"not a readable image: {exc}") from exc
        fmt = (img.format or "bin").lower()
        img = ImageOps.exif_transpose(img).convert("RGB")

        (d / "layers").mkdir(parents=True, exist_ok=True)
        (d / f"original.{fmt}").write_bytes(data)
        img.save(d / "image.png", optimize=False, compress_level=3)
        meta = {"id": image_id, "width": img.width, "height": img.height, "source_name": Path(filename).name}
        (d / "meta.json").write_text(json.dumps(meta))
        return StoredImage(image_id, img.width, img.height, d / "image.png")

    def get(self, image_id: str) -> StoredImage:
        d = self._existing_dir(image_id)
        meta = json.loads((d / "meta.json").read_text())
        return StoredImage(image_id, meta["width"], meta["height"], d / "image.png")

    def load_rgb(self, image_id: str) -> np.ndarray:
        """HxWx3 uint8 RGB."""
        return np.asarray(Image.open(self.get(image_id).path).convert("RGB"))

    # ---- layers ----------------------------------------------------------
    def save_array(self, image_id: str, name: str, arr: np.ndarray) -> None:
        np.save(self.layer_path(image_id, name, "npy"), arr)

    def load_array(self, image_id: str, name: str) -> np.ndarray:
        p = self.layer_path(image_id, name, "npy")
        if not p.exists():
            raise NotFound(f"{image_id}/{name}")
        return np.load(p)

    def save_preview(self, image_id: str, name: str, rgb_or_gray: np.ndarray) -> None:
        Image.fromarray(rgb_or_gray).save(self.layer_path(image_id, name, "png"))

    def save_json(self, image_id: str, name: str, obj: Any) -> None:
        self.layer_path(image_id, name, "json").write_text(json.dumps(obj))

    def load_json(self, image_id: str, name: str) -> Any | None:
        p = self.layer_path(image_id, name, "json")
        return json.loads(p.read_text()) if p.exists() else None

    # ---- analysis summary ------------------------------------------------
    def save_analysis(self, image_id: str, summary: dict[str, Any]) -> None:
        (self._existing_dir(image_id) / "analysis.json").write_text(json.dumps(summary, indent=2))

    def load_analysis(self, image_id: str) -> dict[str, Any] | None:
        p = self._existing_dir(image_id) / "analysis.json"
        return json.loads(p.read_text()) if p.exists() else None
