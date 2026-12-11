"""Model adapters, exercised without downloading weights: SAM 2.1 with a randomly initialised
network (checks shapes and the prompt plumbing), MoGe with a stub returning its documented
output format (checks post-processing)."""

import numpy as np
import pytest

from surfacetype.models.base import Prompt
from synthetic import building_scene

torch = pytest.importorskip("torch")


def test_sam2_adapter_plumbing():
    transformers = pytest.importorskip("transformers")
    from transformers.models.sam2.image_processing_sam2 import Sam2ImageProcessor

    from surfacetype.models.sam2_adapter import Sam2Segmenter

    torch.manual_seed(0)
    model = transformers.Sam2Model(transformers.Sam2Config())
    proc = transformers.Sam2Processor(image_processor=Sam2ImageProcessor())
    seg = Sam2Segmenter("cpu", model=model, processor=proc)
    img = building_scene()["image"]
    r = seg.segment("k", img, Prompt(points=[(300, 330), (530, 330)], labels=[1, 0]))
    assert r.mask.shape == img.shape[:2] and r.mask.dtype == bool and 0 <= r.score <= 1
    r = seg.segment("k", img, Prompt(box=(100, 80, 890, 600)))
    assert r.mask.shape == img.shape[:2]
    assert len(seg._cache) == 1  # the photo was encoded once


class _StubMoGe(torch.nn.Module):
    def infer(self, x, use_fp16=False, **kw):
        _, h, w = x.shape
        depth = torch.full((h, w), 5.0)
        depth[:, : w // 2] = 4.0
        mask = torch.ones(h, w, dtype=torch.bool)
        mask[:20] = False  # sky
        f = 0.8
        u, v = torch.meshgrid(torch.arange(w) + 0.5, torch.arange(h) + 0.5, indexing="xy")
        pts = torch.stack([(u / w - 0.5) / f * depth, (v / h - 0.5) / f * depth * h / w, depth], -1)
        normal = torch.zeros(h, w, 3)
        normal[..., 2] = 1.0  # deliberately facing away: the adapter must flip it
        K = torch.tensor([[f, 0, 0.5], [0, f * w / h, 0.5], [0, 0, 1.0]])
        return {"points": pts, "depth": depth, "mask": mask, "intrinsics": K, "normal": normal}


def test_moge_adapter_postprocessing():
    from surfacetype.models.moge_adapter import MoGeGeometry

    g = MoGeGeometry("cpu", "microsoft/moge-2-vits-normal", model=_StubMoGe()).estimate(building_scene()["image"])
    assert g.metric and g.depth.shape == (640, 960)
    assert not g.valid[:20].any() and g.valid[20:].all()
    assert np.isfinite(g.depth).all() and g.depth[0, 0] == 5.0  # invalid filled with far depth
    assert abs(g.intrinsics[0, 0] - 0.8 * 960) < 1e-3 and abs(g.intrinsics[1, 2] - 320) < 1e-3
    assert (g.normals[..., 2] < 0).all()  # valid and invalid pixels alike  # oriented towards the camera
    edge = g.confidence[100, 478:482].min()
    assert edge < g.confidence[100, 200]  # less confident at the depth step
