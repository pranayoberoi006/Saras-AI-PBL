"""Search index: glues the embedder, the vector store and the library records."""
import logging
import re
from pathlib import Path

import numpy as np

from .embeddings import make_embedder
from .errors import IndexUnavailable, ValidationError
from .vectorstore import make_store

log = logging.getLogger("aie.search")


FIELD_WEIGHTS = (("user_caption", 1.0), ("name", 0.8), ("auto_caption", 0.7))


def document_fields(rec):
    """Searchable text of an image's CURRENT version, as (text, weight) fields.
    Fields are embedded separately so a short human caption is not drowned out
    by a long automatic one."""
    cur = next(v for v in rec["versions"] if v["version"] == rec["current_version"])
    texts = {"user_caption": rec.get("user_caption", ""),
             "name": re.sub(r"[_\-.]+", " ", Path(rec["name"]).stem),
             "auto_caption": cur.get("auto_caption", "")}
    return [(texts[k], w) for k, w in FIELD_WEIGHTS if texts[k].strip()]


def document_text(rec):
    return " . ".join(t for t, _ in document_fields(rec))


class SearchIndex:
    def __init__(self, data_dir, embedder_name="hashing", store_name="json"):
        self.embedder = make_embedder(embedder_name)
        self.store = make_store(store_name, data_dir, self.embedder.name, self.embedder.dim)

    def needs_rebuild(self, records):
        return self.store.stale or self.store.ids() != {r["id"] for r in records}

    def document_vector(self, rec):
        fields = document_fields(rec)
        vecs = self.embedder.embed([t for t, _ in fields])
        total = sum(w * v for (_, w), v in zip(fields, vecs))
        norm = np.linalg.norm(total)
        return (total / norm if norm else total).astype(np.float32)

    def index(self, rec):
        try:
            self.store.upsert(rec["id"], self.document_vector(rec))
            return True
        except Exception as exc:  # never lose an upload because indexing failed
            log.exception("Indexing failed for %s: %s", rec["id"], exc)
            return False

    def remove(self, image_id):
        try:
            self.store.delete(image_id)
        except Exception:
            log.exception("Could not remove %s from index", image_id)

    def rebuild(self, records):
        self.store.clear()
        ok = 0
        for rec in records:
            ok += bool(self.index(rec))
        return ok

    def query(self, text, k=12, min_score=0.15):
        text = (text or "").strip()
        if not text:
            raise ValidationError("Search text is empty. Try something like 'sunset' or 'mountain'.")
        if len(text) > 200:
            raise ValidationError("Search text is too long (max 200 characters).")
        try:
            hits = self.store.search(self.embedder.embed([text])[0], k)
        except Exception as exc:
            raise IndexUnavailable("The search index is temporarily unavailable. Try POST /api/reindex.") from exc
        return [(i, s) for i, s in hits if s >= min_score]
