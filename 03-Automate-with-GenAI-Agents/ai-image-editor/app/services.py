"""Business logic: upload, edit, restore, caption, search. Routes stay thin."""
import io
import logging
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.utils import secure_filename

from .captioning import make_captioner
from .editing import apply_operations, describe, parse_instruction
from .errors import NotFound, TooLarge, UnsupportedMedia, ValidationError
from .search import SearchIndex
from .storage import Library

log = logging.getLogger("aie.service")
Image.MAX_IMAGE_PIXELS = 60_000_000  # decompression-bomb guard


class ImageService:
    def __init__(self, config):
        self.cfg = config
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.library = Library(config.DATA_DIR)
        self.captioner = make_captioner(config.CAPTIONER)
        self.index = SearchIndex(config.DATA_DIR, config.EMBEDDER, config.VECTOR_STORE)
        self._heal_index()

    # -------------------------------------------------------------- helpers
    def _heal_index(self):
        records = self.library.list()
        if self.index.needs_rebuild(records):
            log.info("Rebuilding search index for %d image(s).", len(records))
            self.reindex()

    def _index_record(self, rec):
        ok = self.index.index(rec)
        return self.library.update(rec["id"], indexed=ok)

    def reindex(self):
        records = self.library.list()
        self.index.rebuild(records)
        for rec in records:
            self.library.update(rec["id"], indexed=True)
        return {"images": len(records), "embedder": self.index.embedder.name, "store": self.index.store.name}

    # --------------------------------------------------------------- upload
    def decode_upload(self, filename, data):
        name = secure_filename(filename or "")
        ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
        if ext not in self.cfg.ALLOWED_EXT:
            raise UnsupportedMedia(f"'{filename}': file type .{ext or '?'} is not supported.",
                                   details={"allowed": sorted(self.cfg.ALLOWED_EXT)})
        if len(data) > self.cfg.MAX_UPLOAD_MB * 1024 * 1024:
            raise TooLarge(f"'{filename}' is larger than {self.cfg.MAX_UPLOAD_MB} MB.")
        if not data:
            raise ValidationError(f"'{filename}' is empty.")
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise UnsupportedMedia(f"'{filename}' is not a readable image.") from exc
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "P"):
            rgba = img.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[3])
            img = bg
        img = img.convert("RGB")
        side = self.cfg.MAX_IMAGE_SIDE
        if max(img.size) > side:
            img.thumbnail((side, side), Image.LANCZOS)
        return name, img

    def upload(self, filename, data, caption=""):
        name, img = self.decode_upload(filename, data)
        rec = self.library.create(name, img, self.captioner.caption(img), caption or "")
        return self._index_record(rec)

    # ----------------------------------------------------------------- edit
    def edit(self, image_id, operations, base_version=None):
        rec = self.library.get(image_id)
        base = rec["current_version"] if base_version is None else int(base_version)
        src = self.library.load_image(rec, base)
        out = apply_operations(src, operations)
        rec = self.library.add_version(image_id, out, describe(operations), operations,
                                      self.captioner.caption(out), parent=base)
        return self._index_record(rec)

    def edit_text(self, image_id, instruction):
        ops, used = parse_instruction(instruction)
        rec = self.edit(image_id, ops)
        return rec, {"matched": used, "operations": ops}

    def restore(self, image_id, version):
        """Non-destructive 'undo': copies an old version forward as the newest one."""
        rec = self.library.get(image_id)
        try:
            version = int(version)
        except (TypeError, ValueError):
            raise ValidationError("'version' must be an integer.")
        entry = self.library.version_entry(rec, version)
        img = self.library.load_image(rec, version)
        rec = self.library.add_version(image_id, img, f"restore v{version}", {"from": version},
                                       entry["auto_caption"], parent=version)
        return self._index_record(rec)

    def set_caption(self, image_id, caption):
        if not isinstance(caption, str) or len(caption) > 500:
            raise ValidationError("Caption must be text up to 500 characters.")
        rec = self.library.update(image_id, user_caption=caption.strip())
        return self._index_record(rec)

    def delete(self, image_id):
        self.library.delete(image_id)
        self.index.remove(image_id)

    # --------------------------------------------------------------- search
    def search(self, text, k=12):
        hits = self.index.query(text, k=k, min_score=self.cfg.MIN_SCORE)
        results = []
        for image_id, score in hits:
            try:
                results.append((self.library.get(image_id), score))
            except NotFound:       # index entry outlived its image; drop it
                self.index.remove(image_id)
        return results
