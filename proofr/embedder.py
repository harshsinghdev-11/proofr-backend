"""SentenceTransformer embedding loader and text encoder."""

import os
import threading
from typing import Any

from proofr.config import (
    get_embed_model_name,
    get_local_embed_model_path,
    is_embed_offline,
)

_model_lock = threading.Lock()
_cached_model: Any = None
_cached_key: str = ""


def _apply_offline_env() -> None:
    if is_embed_offline():
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def get_embed_model(model_name: str | None = None) -> Any:
    """Load and cache the SentenceTransformer model lazily."""
    global _cached_model, _cached_key

    resolved_name = model_name or get_embed_model_name()
    local_path = get_local_embed_model_path()
    cache_key = str(local_path) if local_path else resolved_name

    with _model_lock:
        if _cached_model is not None and _cached_key == cache_key:
            return _cached_model

        _apply_offline_env()
        import torch
        from sentence_transformers import SentenceTransformer

        kwargs: dict[str, Any] = {}
        if is_embed_offline():
            kwargs["local_files_only"] = True

        if local_path:
            if not local_path.is_dir():
                raise FileNotFoundError(
                    f"LOCAL_EMBED_MODEL_PATH not found: {local_path}"
                )
            model = SentenceTransformer(str(local_path), **kwargs)
        else:
            model = SentenceTransformer(resolved_name, **kwargs)

        if torch.cuda.is_available():
            model = model.to("cuda")

        _cached_model = model
        _cached_key = cache_key
        return _cached_model


def embed_text(text: str, model_name: str | None = None) -> tuple[list[float], str]:
    """Return a normalized embedding vector and model name for the given text."""
    cleaned = text.strip()
    resolved_name = model_name or get_embed_model_name()
    if not cleaned:
        return [], resolved_name

    model = get_embed_model(resolved_name)
    vector = model.encode(
        cleaned,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return [float(x) for x in vector], resolved_name
