"""Runtime settings, read from environment variables prefixed SURFACETYPE_."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SURFACETYPE_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    # "auto" uses the learned model when it imports and loads, else the classical fallback.
    segmenter: Literal["auto", "sam3", "sam2", "classic"] = "auto"
    geometry: Literal["auto", "moge", "classic"] = "auto"
    device: str = "auto"  # "auto", "cuda", "cpu"
    # "auto": the large model on a GPU, the small one on a CPU.
    moge_model: str = "auto"
    sam2_model: str = "facebook/sam2.1-hiera-tiny"
    # MoGe token budget; fewer tokens is faster and coarser. "auto": 1200 on CPU, model default on GPU.
    moge_tokens: int | None = None
    sam3_checkpoint: str | None = None  # local path; None downloads from Hugging Face
    # Longest side used for model inference. Outputs are upsampled back to full size.
    analysis_max_side: int = 1024
    upload_max_bytes: int = 40 * 1024 * 1024
    upload_max_pixels: int = 64_000_000
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]


settings = Settings()
