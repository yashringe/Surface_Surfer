"""SAM 2.1 (Meta) adapter through Hugging Face transformers: the CPU-friendly segmenter.

The tiny checkpoint (39M parameters) encodes a photo in a few seconds on a laptop CPU; each
click afterwards only runs the small mask decoder, so refinement feels interactive.
API checked against transformers 5.27 (Sam2Model, Sam2Processor).
"""

from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np

from .base import Prompt, SegmentResult, pick_surface_mask


class Sam2Segmenter:
    name = "sam2.1"

    def __init__(self, device: str = "cpu", model_id: str = "facebook/sam2.1-hiera-tiny",
                 cache_size: int = 4, model=None, processor=None):
        import torch
        from transformers import Sam2Model, Sam2Processor

        self.torch = torch
        self.device = torch.device(device)
        self.model = (model or Sam2Model.from_pretrained(model_id)).to(self.device).eval()
        self.processor = processor or Sam2Processor.from_pretrained(model_id)
        self.name = f"sam2.1 ({model_id.split('/')[-1]})"
        self._cache: OrderedDict[str, tuple[list, object]] = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()

    def _embedding(self, key: str, rgb: np.ndarray):
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        from PIL import Image

        inputs = self.processor(images=Image.fromarray(rgb), return_tensors="pt")
        with self.torch.inference_mode():
            emb = self.model.get_image_embeddings(inputs["pixel_values"].to(self.device))
        entry = (emb, inputs["original_sizes"])
        self._cache[key] = entry
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return entry

    def prepare(self, key: str, rgb: np.ndarray) -> None:
        with self._lock:
            self._embedding(key, rgb)

    def propose(self, key: str, rgb: np.ndarray, concept: str) -> list[SegmentResult]:
        return []  # SAM 2 has no text prompts; automatic selection needs SAM 3

    def segment(self, key: str, rgb: np.ndarray, prompt: Prompt) -> SegmentResult:
        with self._lock:
            emb, original_sizes = self._embedding(key, rgb)
            kwargs: dict = {"original_sizes": original_sizes, "return_tensors": "pt"}
            if prompt.points:
                kwargs["input_points"] = [[[list(map(float, p)) for p in prompt.points]]]
                kwargs["input_labels"] = [[[int(l) for l in prompt.labels]]]
            if prompt.box is not None:
                kwargs["input_boxes"] = [[list(map(float, prompt.box))]]
            enc = self.processor(**kwargs)
            model_in = {k: enc[k].to(self.device) for k in ("input_points", "input_labels", "input_boxes") if k in enc}
            single = len(prompt.points) == 1 and prompt.box is None
            with self.torch.inference_mode():
                out = self.model(image_embeddings=emb, multimask_output=single, **model_in)
            masks = self.processor.post_process_masks(out.pred_masks.cpu(), original_sizes)[0]  # (1, M, H, W)
            ious = out.iou_scores[0, 0].float().cpu().numpy()  # (M,)
        m = masks[0].numpy().astype(bool)
        best = pick_surface_mask(m, ious) if single else int(np.argmax(ious))
        return SegmentResult(
            mask=m[best],
            score=float(np.clip(ious[best], 0, 1)),
            source=self.name,
        )
