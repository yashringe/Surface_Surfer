"""SAM 3 (Meta, Nov 2025) adapter: click / box refinement and text-concept proposals.

API verified against the `sam3` 0.1.4 package: Sam3Processor.set_image / set_text_prompt and
Sam3Image.predict_inst (the SAM-1 style point and box task, enabled with
enable_inst_interactivity=True).
"""

from __future__ import annotations

import threading
from collections import OrderedDict

import numpy as np

from .base import Prompt, SegmentResult, pick_surface_mask


class Sam3Segmenter:
    name = "sam3"

    def __init__(self, device: str, checkpoint: str | None = None, cache_size: int = 4):
        from PIL import Image  # noqa: F401  (fail fast if missing)
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.device = device
        self.model = build_sam3_image_model(
            device=device,
            checkpoint_path=checkpoint,
            load_from_HF=checkpoint is None,
            enable_inst_interactivity=True,
        )
        self.processor = Sam3Processor(self.model, device=device)
        self._states: OrderedDict[str, dict] = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()

    def _state(self, key: str, rgb: np.ndarray) -> dict:
        from PIL import Image

        if key in self._states:
            self._states.move_to_end(key)
            return self._states[key]
        state = self.processor.set_image(Image.fromarray(rgb))
        self._states[key] = state
        while len(self._states) > self._cache_size:
            self._states.popitem(last=False)
        return state

    def prepare(self, key: str, rgb: np.ndarray) -> None:
        with self._lock:
            self._state(key, rgb)

    def segment(self, key: str, rgb: np.ndarray, prompt: Prompt) -> SegmentResult:
        with self._lock:
            state = self._state(key, rgb)
            kwargs: dict = {}
            if prompt.points:
                kwargs["point_coords"] = np.asarray(prompt.points, np.float32)
                kwargs["point_labels"] = np.asarray(prompt.labels, np.int32)
            if prompt.box is not None:
                kwargs["box"] = np.asarray(prompt.box, np.float32)
            single = len(prompt.points) == 1 and prompt.box is None
            masks, ious, low_res = self.model.predict_inst(state, multimask_output=single, **kwargs)
        m = np.asarray(masks) > 0.5
        best = pick_surface_mask(m, np.asarray(ious)) if single else int(np.argmax(ious))
        return SegmentResult(
            mask=m[best],
            score=float(ious[best]),
            source=self.name,
            logits=np.asarray(low_res[best]),
        )

    def propose(self, key: str, rgb: np.ndarray, concept: str) -> list[SegmentResult]:
        with self._lock:
            state = self._state(key, rgb)
            self.processor.reset_all_prompts(state)
            state = self.processor.set_text_prompt(concept, state)
            masks = state["masks"].squeeze(1).cpu().numpy()
            scores = state["scores"].float().cpu().numpy()
            self.processor.reset_all_prompts(state)
        order = np.argsort(-scores)
        return [SegmentResult(masks[i], float(scores[i]), self.name, label=concept) for i in order]
