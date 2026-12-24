"""Image library storage with full version tracking.

On-disk layout (one folder per image, each is self-describing):

    data/images/<image_id>/
        meta.json      <- source of truth for this image (record below)
        v1.png         <- version 1 (the upload, normalised to RGB PNG)
        t1.jpg         <- 320px thumbnail of version 1
        v2.png, t2.jpg <- every edit creates a NEW version; nothing is overwritten

Record schema (schema = 2):
    {
      "schema": 2, "id": "img_ab12cd34ef", "name": "beach.jpg",
      "created_at": "...Z", "updated_at": "...Z",
      "current_version": 3, "user_caption": "my holiday",
      "indexed": true,
      "versions": [
        {"version": 1, "file": "v1.png", "thumb": "t1.jpg", "op": "upload",
         "params": {}, "parent": null, "created_at": "...Z",
         "auto_caption": "...", "width": 640, "height": 427}
      ]
    }

Because every folder holds its own meta.json, a damaged record only affects
that one image and the whole library can always be rebuilt by scanning folders.
"""
import copy
import json
import logging
import os
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from .errors import NotFound, ValidationError

log = logging.getLogger("aie.storage")
SCHEMA = 2
THUMB_SIDE = 320


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _atomic_write_bytes(path: Path, data: bytes):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_save_image(img: Image.Image, path: Path, fmt: str, **kw):
    tmp = path.with_suffix(path.suffix + ".tmp")
    img.save(tmp, fmt, **kw)
    os.replace(tmp, path)


class Library:
    def __init__(self, data_dir):
        self.root = Path(data_dir) / "images"
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._records = {}
        self._scan()

    # ------------------------------------------------------------------ load
    def _scan(self):
        for folder in sorted(self.root.iterdir()):
            meta = folder / "meta.json"
            if not meta.is_file():
                continue
            try:
                rec = json.loads(meta.read_text("utf-8"))
                self._records[rec["id"]] = self._migrate(rec)
            except (json.JSONDecodeError, KeyError, OSError) as exc:
                log.error("Skipping unreadable record %s: %s", folder.name, exc)

    @staticmethod
    def _migrate(rec):
        """Upgrade old records in memory so new code can rely on the schema."""
        if rec.get("schema", 1) < SCHEMA:
            rec.setdefault("user_caption", "")
            rec.setdefault("indexed", False)
            for v in rec.get("versions", []):
                v.setdefault("params", {})
                v.setdefault("parent", None)
                v.setdefault("auto_caption", "")
            rec["schema"] = SCHEMA
        return rec

    def _persist(self, rec):
        rec["updated_at"] = now_iso()
        folder = self.root / rec["id"]
        _atomic_write_bytes(folder / "meta.json", json.dumps(rec, indent=2).encode("utf-8"))

    # ---------------------------------------------------------------- access
    def get(self, image_id):
        with self._lock:
            rec = self._records.get(image_id)
            if rec is None:
                raise NotFound(f"Image '{image_id}' does not exist.")
            return copy.deepcopy(rec)

    def list(self):
        with self._lock:
            return sorted((copy.deepcopy(r) for r in self._records.values()),
                          key=lambda r: r["created_at"], reverse=True)

    def version_entry(self, rec, version=None):
        version = rec["current_version"] if version is None else version
        for v in rec["versions"]:
            if v["version"] == version:
                return v
        raise NotFound(f"Image '{rec['id']}' has no version {version}.")

    def file_path(self, rec, version=None, thumb=False):
        v = self.version_entry(rec, version)
        return self.root / rec["id"] / (v["thumb"] if thumb else v["file"])

    def load_image(self, rec, version=None) -> Image.Image:
        path = self.file_path(rec, version)
        try:
            img = Image.open(path)
            img.load()
            return img
        except (OSError, FileNotFoundError) as exc:
            raise NotFound(f"File for version {version or rec['current_version']} is missing or damaged.",
                           details={"path": path.name}) from exc

    # ---------------------------------------------------------------- writes
    def _write_version_files(self, image_id, version, img):
        folder = self.root / image_id
        _atomic_save_image(img, folder / f"v{version}.png", "PNG")
        thumb = img.copy()
        thumb.thumbnail((THUMB_SIDE, THUMB_SIDE))
        _atomic_save_image(thumb, folder / f"t{version}.jpg", "JPEG", quality=82)
        return f"v{version}.png", f"t{version}.jpg"

    def create(self, name, img, auto_caption, user_caption=""):
        with self._lock:
            image_id = "img_" + uuid.uuid4().hex[:10]
            (self.root / image_id).mkdir(parents=True)
            try:
                f, t = self._write_version_files(image_id, 1, img)
                ts = now_iso()
                rec = {
                    "schema": SCHEMA, "id": image_id, "name": name,
                    "created_at": ts, "updated_at": ts, "current_version": 1,
                    "user_caption": user_caption.strip(), "indexed": False,
                    "versions": [{
                        "version": 1, "file": f, "thumb": t, "op": "upload", "params": {},
                        "parent": None, "created_at": ts, "auto_caption": auto_caption,
                        "width": img.width, "height": img.height,
                    }],
                }
                self._persist(rec)
            except Exception:
                shutil.rmtree(self.root / image_id, ignore_errors=True)  # no half-made images
                raise
            self._records[image_id] = rec
            return copy.deepcopy(rec)

    def add_version(self, image_id, img, op, params, auto_caption, parent):
        with self._lock:
            rec = self._records.get(image_id)
            if rec is None:
                raise NotFound(f"Image '{image_id}' does not exist.")
            version = max(v["version"] for v in rec["versions"]) + 1
            f, t = self._write_version_files(image_id, version, img)
            rec["versions"].append({
                "version": version, "file": f, "thumb": t, "op": op, "params": params,
                "parent": parent, "created_at": now_iso(), "auto_caption": auto_caption,
                "width": img.width, "height": img.height,
            })
            rec["current_version"] = version
            rec["indexed"] = False
            self._persist(rec)
            return copy.deepcopy(rec)

    def update(self, image_id, **fields):
        with self._lock:
            rec = self._records.get(image_id)
            if rec is None:
                raise NotFound(f"Image '{image_id}' does not exist.")
            allowed = {"user_caption", "indexed", "current_version"}
            bad = set(fields) - allowed
            if bad:
                raise ValidationError(f"Cannot update fields: {sorted(bad)}")
            if "current_version" in fields:
                self.version_entry(rec, fields["current_version"])
            rec.update(fields)
            self._persist(rec)
            return copy.deepcopy(rec)

    def delete(self, image_id):
        with self._lock:
            if image_id not in self._records:
                raise NotFound(f"Image '{image_id}' does not exist.")
            shutil.rmtree(self.root / image_id, ignore_errors=True)
            del self._records[image_id]
