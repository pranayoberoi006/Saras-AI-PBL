"""Text -> vector embeddings for captions and search queries.

HashingEmbedder (default, no downloads, deterministic)
    Bag of words + bigrams + character trigrams hashed into 512 dimensions,
    plus a small concept lexicon so related words land together
    ("dusk", "golden hour" and "sunset" all share the concept 'sunset').
    Character trigrams give typo tolerance ("mountian" still finds mountains).

SbertEmbedder (optional, AIE_EMBEDDER=sbert)
    sentence-transformers all-MiniLM-L6-v2 for true semantic similarity.

Both return L2-normalised float32 vectors, so a dot product == cosine similarity.
"""
import difflib
import re
import zlib

import numpy as np

CONCEPTS = {
    "sunset": "sunset sunrise dusk dawn twilight evening golden orange sun glow horizon",
    "mountain": "mountain peak alpine summit ridge rocky hill cliff himalaya",
    "water": "ocean sea beach water wave coast shore lake river sail surf",
    "forest": "forest tree wood jungle leaf foliage green nature grass park",
    "sky": "sky cloud blue heaven clear",
    "night": "night dark star moon midnight galaxy",
    "snow": "snow winter ice frost cold white glacier",
    "desert": "desert sand dune dry arid sahara",
    "city": "city building urban street skyline town tower",
    "flower": "flower bloom petal floral blossom garden",
    "warm": "warm red orange yellow hot fire",
    "cool": "cool blue teal cyan cold",
    "mono": "grayscale gray grey monochrome black white bw",
}


def _stem(tok):
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


_WORD_TO_CONCEPTS = {}
for _c, _words in CONCEPTS.items():
    for _w in _words.split():
        _WORD_TO_CONCEPTS.setdefault(_stem(_w), set()).add(_c)

_STOP = {"a", "an", "the", "of", "and", "in", "on", "with", "to", "is", "it", "image", "photo",
         "picture", "looks", "like", "mostly", "scene", "general"}


_KNOWN = sorted(_WORD_TO_CONCEPTS)


def _correct(tok):
    """Fix small typos by snapping to a known concept word ('mountian' -> 'mountain')."""
    if tok in _WORD_TO_CONCEPTS or len(tok) < 5:
        return tok
    close = difflib.get_close_matches(tok, _KNOWN, n=1, cutoff=0.8)
    return close[0] if close else tok


def tokenize(text):
    return [_correct(_stem(t)) for t in re.findall(r"[a-z]+", text.lower()) if t not in _STOP]


class HashingEmbedder:
    name = "hashing-v1"
    dim = 512

    def _add(self, vec, feature, weight):
        h = zlib.crc32(feature.encode())
        sign = 1.0 if zlib.crc32((feature + "#").encode()) & 1 else -1.0
        vec[h % self.dim] += sign * weight

    def _embed_one(self, text):
        vec = np.zeros(self.dim, dtype=np.float32)
        toks = tokenize(text)
        for i, t in enumerate(toks):
            self._add(vec, "w:" + t, 1.0)
            for c in _WORD_TO_CONCEPTS.get(t, ()):
                self._add(vec, "c:" + c, 1.6)
            if len(t) >= 4:
                padded = f"^{t}$"
                for j in range(len(padded) - 2):
                    self._add(vec, "g:" + padded[j:j + 3], 0.25)
            if i + 1 < len(toks):
                self._add(vec, f"b:{t}_{toks[i + 1]}", 0.5)
        n = np.linalg.norm(vec)
        return vec / n if n else vec

    def embed(self, texts):
        return np.vstack([self._embed_one(t) for t in texts]).astype(np.float32)


class SbertEmbedder:  # pragma: no cover - needs model download
    name = "sbert-minilm"

    def __init__(self):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("AIE_EMBEDDER=sbert needs: pip install sentence-transformers") from exc
        self._model = SentenceTransformer("all-MiniLM-L6-v2")
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts):
        return np.asarray(self._model.encode(list(texts), normalize_embeddings=True), dtype=np.float32)


def make_embedder(name):
    if name == "sbert":
        return SbertEmbedder()
    return HashingEmbedder()
