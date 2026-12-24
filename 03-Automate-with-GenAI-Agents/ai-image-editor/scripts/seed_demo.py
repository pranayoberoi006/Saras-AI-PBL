"""Upload everything in ./samples into the running library (no server needed).
    python scripts/seed_demo.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import Config  # noqa: E402
from app.services import ImageService  # noqa: E402

samples = Path(__file__).resolve().parent.parent / "samples"
if not list(samples.glob("*.jpg")):
    import make_samples  # noqa: F401
    for fn in (make_samples.sunset, make_samples.mountain, make_samples.beach,
               make_samples.forest, make_samples.night, make_samples.desert):
        fn()

svc = ImageService(Config)
existing = {r["name"] for r in svc.library.list()}
added = 0
for p in sorted(samples.glob("*.jpg")):
    if p.name in existing:
        continue
    svc.upload(p.name, p.read_bytes())
    added += 1
print(f"Added {added} image(s); library now has {len(svc.library.list())}.")
