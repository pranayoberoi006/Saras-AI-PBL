# Lightbench - AI-powered image search and editing

Upload images, **find them by describing them** ("sunset", "mountain", "green trees"),
edit them with sliders, buttons or **plain English** ("make it warmer and sharper"),
and keep a full **version history** of every change.

Week 3 scope: natural-language image search, embeddings for every image, a vector
store, and a hardened backend (data structure, version tracking, error handling).

![architecture](docs/architecture.png)

## Quick start

```bash
git clone <your-repo-url> && cd ai-image-editor
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/seed_demo.py        # optional: loads 6 demo images
python run.py                      # open http://127.0.0.1:5000
```
Run the tests: `python -m unittest discover -s tests -v` (24 tests).

## How search works
1. **Caption**: every image (and every new version after an edit) gets an automatic caption.
2. **Embed**: user caption, file name and auto caption are embedded separately, weighted and blended into one vector.
3. **Store**: vectors live in `data/vectors.json` (default), FAISS or Chroma.
4. **Retrieve**: the query is embedded the same way; cosine similarity ranks images; weak matches (below `AIE_MIN_SCORE`) are hidden.

Editing changes the caption (after "black and white" the image becomes searchable as grayscale) and re-indexes automatically.

### Default vs optional AI components
| Part | Default (no downloads) | Optional upgrade |
|---|---|---|
| Captions | colour/layout heuristics: coarse, fast, offline | `AIE_CAPTIONER=blip` neural captions |
| Embeddings | hashing + concept lexicon + typo correction | `AIE_EMBEDDER=sbert` semantic embeddings |
| Vector DB | JSON + NumPy | `AIE_VECTOR_STORE=faiss` or `chroma` |

The default captioner recognises broad scenes (sunset, mountains, ocean, forest, night, desert, snow, black-and-white). For real photos, add your own caption in the **Caption** tab or enable BLIP. The FAISS / Chroma / SBERT / BLIP paths are written but only the default path was tested.

## Backend design
- **Data structure**: one folder per image with `meta.json`, `v1.png, v2.png, ...` and thumbnails. No global database to corrupt; the library can be rebuilt by scanning folders. Versioned schema (`schema: 2`) with in-memory migration.
- **Version tracking**: each edit creates a new version storing `op`, `params`, `parent`, timestamp and caption. Restore is non-destructive.
- **Error handling**: typed errors, one JSON error shape with request id, atomic writes, partial-success uploads, corrupt records skipped, index auto-rebuilt, indexing failure never loses an upload, internal errors never leak details.

## Configuration
`AIE_DATA_DIR`, `AIE_MAX_UPLOAD_MB` (15), `AIE_MAX_IMAGE_SIDE` (4096), `AIE_EMBEDDER`, `AIE_VECTOR_STORE`, `AIE_CAPTIONER`, `AIE_MIN_SCORE` (0.15), `PORT`.

## Layout
```
app/          routes, services, storage, editing, captioning, embeddings, vectorstore, search
app/static/   web UI
tests/        24 tests
scripts/      make_samples.py, seed_demo.py, make_diagram.py
samples/      6 demo images
docs/         architecture.png, USAGE.md, API.md
```

## Publish to GitHub
```bash
git init && git add . && git commit -m "Week 3: image search + backend enhancements"
git branch -M main && git remote add origin https://github.com/<you>/<repo>.git && git push -u origin main
```
