"""MoGe-2 / MoGe-3 (Microsoft, MIT) adapter: metric point map, depth, normals, intrinsics.

`MoGeModel.infer` returns points (H,W,3), depth (H,W), intrinsics (3,3, normalised to image
size), mask (H,W) and, for the *-normal checkpoints, normal (H,W,3), all in OpenCV camera
coordinates.
"""

from __future__ import annotations

import numpy as np

from .base import GeometryResult
from ..vision.geometry_utils import normals_from_points


class MoGeGeometry:
    def __init__(self, device: str, model_name: str = "microsoft/moge-2-vits-normal",
                 num_tokens: int | None = None, model=None):
        import torch

        self.torch = torch
        self.device = torch.device(device)
        if model is None:
            if "moge-3" in model_name:
                from moge.model.v3 import MoGeModel
            else:
                from moge.model.v2 import MoGeModel
            model = MoGeModel.from_pretrained(model_name)
        self.model = model.to(self.device).eval()
        self.num_tokens = num_tokens
        self.name = model_name.split("/")[-1]

    def estimate(self, rgb: np.ndarray) -> GeometryResult:
        torch = self.torch
        h, w = rgb.shape[:2]
        x = torch.tensor(rgb, dtype=torch.float32, device=self.device).permute(2, 0, 1) / 255.0
        with torch.inference_mode():
            kw = {"num_tokens": self.num_tokens} if self.num_tokens else {}
            out = self.model.infer(x, use_fp16=self.device.type == "cuda", **kw)
        to_np = lambda t: t.float().cpu().numpy() if hasattr(t, "cpu") else np.asarray(t)  # noqa: E731
        points = to_np(out["points"]).astype(np.float32)
        depth = to_np(out["depth"]).astype(np.float32)
        valid = to_np(out["mask"]).astype(bool) & np.isfinite(depth)
        K = to_np(out["intrinsics"]).astype(np.float64).copy()
        K[0] *= w
        K[1] *= h

        far = float(np.nanmax(np.where(valid, depth, np.nan))) if valid.any() else 1.0
        depth = np.where(valid, depth, far).astype(np.float32)
        points = np.where(valid[..., None], points, 0).astype(np.float32)
        if "normal" in out and out["normal"] is not None:
            normals = to_np(out["normal"]).astype(np.float32)
            flip = np.sum(normals * points, -1) > 0
            normals[flip] *= -1
        else:
            normals = normals_from_points(points)
        normals[~valid] = (0.0, 0.0, -1.0)

        # Confidence falls at depth discontinuities, where monocular depth is least reliable.
        log_d = np.log(np.maximum(depth, 1e-3))
        gy, gx = np.gradient(log_d)
        conf = np.clip(1.0 - 8.0 * np.hypot(gx, gy), 0.1, 0.95).astype(np.float32)
        conf[~valid] = 0.0
        return GeometryResult(points, depth, normals, valid, K, conf, True, self.name)
