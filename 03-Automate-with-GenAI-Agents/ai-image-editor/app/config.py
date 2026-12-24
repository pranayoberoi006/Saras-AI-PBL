"""Central configuration. Every value can be overridden with an AIE_* env var."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class Config:
    DATA_DIR = Path(os.environ.get("AIE_DATA_DIR", BASE_DIR / "data"))
    MAX_UPLOAD_MB = int(os.environ.get("AIE_MAX_UPLOAD_MB", 15))
    MAX_CONTENT_LENGTH = MAX_UPLOAD_MB * 1024 * 1024 * 4  # request cap (multi-file)
    MAX_IMAGE_SIDE = int(os.environ.get("AIE_MAX_IMAGE_SIDE", 4096))
    ALLOWED_EXT = {"png", "jpg", "jpeg", "webp", "bmp", "gif"}

    EMBEDDER = os.environ.get("AIE_EMBEDDER", "hashing")        # hashing | sbert
    VECTOR_STORE = os.environ.get("AIE_VECTOR_STORE", "json")   # json | faiss | chroma
    CAPTIONER = os.environ.get("AIE_CAPTIONER", "heuristic")    # heuristic | blip
    MIN_SCORE = float(os.environ.get("AIE_MIN_SCORE", 0.15))    # hide weak matches
