"""Runtime configuration loaded from environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

MATCH_VERSION = "1"
MAX_CV_BYTES = 10 * 1024 * 1024  # 10 MB

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMAIL_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_DB_NAME = "proofr"
DEFAULT_VECTOR_INDEX = "founder_embedding_vector"

FACT_WEIGHT = 0.75
EMBED_WEIGHT = 0.25
FACT_TYPE_WEIGHTS: dict[str, float] = {
    "skill": 3.0,
    "education": 2.5,
    "company": 2.0,
    "interest": 1.0,
}
FACT_SCORE_CAP_DIVISOR = 15.0
DEFAULT_TOP_K = 10
MAX_TOP_K = 50


def get_mongo_uri() -> str:
    return os.getenv("MONGO_URI", "").strip()


def get_mongo_db_name() -> str:
    return os.getenv("MONGO_DB_NAME", DEFAULT_DB_NAME).strip() or DEFAULT_DB_NAME


def get_embed_model_name() -> str:
    return os.getenv("EMBED_MODEL_NAME", DEFAULT_EMBED_MODEL).strip() or DEFAULT_EMBED_MODEL


def get_email_model_name() -> str:
    return os.getenv("EMAIL_MODEL_NAME", DEFAULT_EMAIL_MODEL).strip() or DEFAULT_EMAIL_MODEL


def get_local_embed_model_path() -> Path | None:
    raw = os.getenv("LOCAL_EMBED_MODEL_PATH", "").strip()
    return Path(raw) if raw else None


def is_embed_offline() -> bool:
    return os.getenv("EMBED_OFFLINE", "0").strip().lower() in {"1", "true", "yes"}


def get_vector_search_index() -> str:
    return os.getenv("VECTOR_SEARCH_INDEX", DEFAULT_VECTOR_INDEX).strip() or DEFAULT_VECTOR_INDEX


def get_vector_search_limit() -> int:
    return int(os.getenv("VECTOR_SEARCH_LIMIT", "100"))


def get_vector_search_candidates() -> int:
    return int(os.getenv("VECTOR_SEARCH_CANDIDATES", "200"))
