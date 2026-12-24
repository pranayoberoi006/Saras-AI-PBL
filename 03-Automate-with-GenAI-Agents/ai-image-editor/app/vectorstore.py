"""Vector stores. All implement: upsert(id, vec), delete(id), search(vec, k), ids(), clear().

JsonVectorStore    default. One human-readable JSON file, searched with NumPy.
                   Plenty for thousands of images, zero dependencies.
FaissVectorStore   optional (AIE_VECTOR_STORE=faiss). Same JSON persistence,
                   FAISS inner-product index for large libraries.
ChromaVectorStore  optional (AIE_VECTOR_STORE=chroma). Chroma persistent client.

A store remembers which embedder produced its vectors. If the embedder
changes, the store reports `stale` and the app rebuilds it automatically.
"""
import json
import logging
import os
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger("aie.vectors")


class JsonVectorStore:
    name = "json"

    def __init__(self, data_dir, embedder_name, dim):
        self.path = Path(data_dir) / "vectors.json"
        self.embedder_name, self.dim = embedder_name, dim
        self._lock = threading.RLock()
        self._vecs = {}
        self.stale = False
        self._load()

    def _load(self):
        if not self.path.is_file():
            return
        try:
            blob = json.loads(self.path.read_text("utf-8"))
            if blob.get("embedder") != self.embedder_name or blob.get("dim") != self.dim:
                log.info("Embedder changed (%s -> %s); index marked stale.", blob.get("embedder"), self.embedder_name)
                self.stale = True
                return
            self._vecs = {k: np.asarray(v, dtype=np.float32) for k, v in blob["vectors"].items()}
        except (json.JSONDecodeError, KeyError, ValueError, OSError) as exc:
            log.error("Vector file unreadable (%s); will rebuild.", exc)
            self.stale = True

    def _save(self):
        blob = {"embedder": self.embedder_name, "dim": self.dim,
                "vectors": {k: [round(float(x), 5) for x in v] for k, v in self._vecs.items()}}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(blob), "utf-8")
        os.replace(tmp, self.path)

    def ids(self):
        return set(self._vecs)

    def clear(self):
        with self._lock:
            self._vecs = {}
            self.stale = False
            self._save()

    def upsert(self, image_id, vec):
        with self._lock:
            self._vecs[image_id] = np.asarray(vec, dtype=np.float32)
            self._save()

    def delete(self, image_id):
        with self._lock:
            if self._vecs.pop(image_id, None) is not None:
                self._save()

    def search(self, vec, k):
        with self._lock:
            if not self._vecs:
                return []
            keys = list(self._vecs)
            mat = np.vstack([self._vecs[x] for x in keys])
            scores = mat @ np.asarray(vec, dtype=np.float32)
            order = np.argsort(-scores)[:k]
            return [(keys[i], float(scores[i])) for i in order]


class FaissVectorStore(JsonVectorStore):  # pragma: no cover - optional dependency
    name = "faiss"

    def __init__(self, *a, **kw):
        import faiss  # noqa: F401  (fail early with ImportError if missing)
        super().__init__(*a, **kw)
        self._index, self._keys, self._dirty = None, [], True

    def upsert(self, image_id, vec):
        super().upsert(image_id, vec)
        self._dirty = True

    def delete(self, image_id):
        super().delete(image_id)
        self._dirty = True

    def clear(self):
        super().clear()
        self._dirty = True

    def search(self, vec, k):
        import faiss
        with self._lock:
            if not self._vecs:
                return []
            if self._dirty:
                self._keys = list(self._vecs)
                self._index = faiss.IndexFlatIP(self.dim)
                self._index.add(np.vstack([self._vecs[x] for x in self._keys]).astype(np.float32))
                self._dirty = False
            scores, idx = self._index.search(np.asarray(vec, dtype=np.float32)[None, :], min(k, len(self._keys)))
            return [(self._keys[i], float(s)) for s, i in zip(scores[0], idx[0]) if i >= 0]


class ChromaVectorStore:  # pragma: no cover - optional dependency
    name = "chroma"

    def __init__(self, data_dir, embedder_name, dim):
        import chromadb
        self._client = chromadb.PersistentClient(path=str(Path(data_dir) / "chroma"))
        coll = f"images_{embedder_name}_{dim}".replace("-", "_")
        self._col = self._client.get_or_create_collection(coll, metadata={"hnsw:space": "cosine"})
        self.embedder_name, self.dim, self.stale = embedder_name, dim, False

    def ids(self):
        return set(self._col.get(include=[])["ids"])

    def clear(self):
        ids = list(self.ids())
        if ids:
            self._col.delete(ids=ids)

    def upsert(self, image_id, vec):
        self._col.upsert(ids=[image_id], embeddings=[np.asarray(vec).tolist()])

    def delete(self, image_id):
        self._col.delete(ids=[image_id])

    def search(self, vec, k):
        n = self._col.count()
        if not n:
            return []
        res = self._col.query(query_embeddings=[np.asarray(vec).tolist()], n_results=min(k, n))
        return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]


def make_store(name, data_dir, embedder_name, dim):
    if name in ("faiss", "chroma"):
        try:
            cls = FaissVectorStore if name == "faiss" else ChromaVectorStore
            return cls(data_dir, embedder_name, dim)
        except ImportError:
            log.warning("%s not installed; falling back to the JSON vector store.", name)
    return JsonVectorStore(data_dir, embedder_name, dim)
