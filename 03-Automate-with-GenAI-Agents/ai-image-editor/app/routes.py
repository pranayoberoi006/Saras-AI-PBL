"""HTTP API. See docs/API.md for the full reference."""
from flask import Blueprint, current_app, jsonify, request, send_file

from .errors import NotFound, ValidationError
from .editing import OPERATIONS

bp = Blueprint("api", __name__)


def svc():
    return current_app.extensions["image_service"]


def serialize(rec, score=None):
    cur = svc().library.version_entry(rec)
    cv = rec["current_version"]
    base = f"/api/images/{rec['id']}"
    out = {
        "id": rec["id"], "name": rec["name"], "created_at": rec["created_at"],
        "updated_at": rec["updated_at"], "current_version": cv,
        "user_caption": rec["user_caption"], "caption": cur["auto_caption"],
        "width": cur["width"], "height": cur["height"], "indexed": rec["indexed"],
        "url": f"{base}/file?v={cv}", "thumb_url": f"{base}/thumb?v={cv}",
        "versions": [{
            "version": v["version"], "op": v["op"], "params": v["params"], "parent": v["parent"],
            "created_at": v["created_at"], "width": v["width"], "height": v["height"],
            "thumb_url": f"{base}/thumb?v={v['version']}", "url": f"{base}/file?v={v['version']}",
            "current": v["version"] == cv,
        } for v in reversed(rec["versions"])],
    }
    if score is not None:
        out["score"] = round(max(0.0, min(1.0, score)), 4)
    return out


def _json_body():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise ValidationError("Request body must be a JSON object.")
    return body


def _version_arg():
    raw = request.args.get("v")
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        raise ValidationError("Query parameter 'v' must be an integer.")


@bp.get("/health")
def health():
    s = svc()
    return jsonify(status="ok", images=len(s.library.list()), embedder=s.index.embedder.name,
                   vector_store=s.index.store.name, captioner=s.captioner.name)


@bp.get("/operations")
def operations():
    return jsonify(operations=sorted(OPERATIONS))


@bp.post("/images")
def upload():
    files = request.files.getlist("file")
    if not files:
        raise ValidationError("Send one or more files in the multipart field named 'file'.")
    caption = request.form.get("caption", "")
    done, failed = [], []
    for f in files:
        try:
            done.append(serialize(svc().upload(f.filename, f.read(), caption)))
        except Exception as exc:
            if not hasattr(exc, "message"):
                raise
            failed.append({"name": f.filename, "code": exc.code, "error": exc.message})
    if not done:
        return jsonify(error={"code": "upload_failed", "message": failed[0]["error"],
                              "details": {"failed": failed}}), 422
    return jsonify(uploaded=done, failed=failed), 201


@bp.get("/images")
def list_images():
    return jsonify(images=[serialize(r) for r in svc().library.list()])


@bp.get("/images/<image_id>")
def get_image(image_id):
    return jsonify(serialize(svc().library.get(image_id)))


@bp.get("/images/<image_id>/file")
def image_file(image_id):
    s = svc()
    rec = s.library.get(image_id)
    path = s.library.file_path(rec, _version_arg())
    if not path.is_file():
        raise NotFound("Image file is missing on disk.")
    resp = send_file(path, mimetype="image/png", download_name=f"{rec['name'].rsplit('.', 1)[0]}_v{_version_arg() or rec['current_version']}.png",
                     as_attachment=request.args.get("download") == "1")
    resp.headers["Cache-Control"] = "private, max-age=3600"
    return resp


@bp.get("/images/<image_id>/thumb")
def image_thumb(image_id):
    s = svc()
    rec = s.library.get(image_id)
    path = s.library.file_path(rec, _version_arg(), thumb=True)
    if not path.is_file():
        raise NotFound("Thumbnail is missing on disk.")
    resp = send_file(path, mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "private, max-age=3600"
    return resp


@bp.patch("/images/<image_id>")
def patch_image(image_id):
    body = _json_body()
    if "caption" not in body:
        raise ValidationError("Provide 'caption' to update.")
    return jsonify(serialize(svc().set_caption(image_id, body["caption"])))


@bp.delete("/images/<image_id>")
def delete_image(image_id):
    svc().delete(image_id)
    return "", 204


@bp.post("/images/<image_id>/edit")
def edit_image(image_id):
    body = _json_body()
    rec = svc().edit(image_id, body.get("operations"), body.get("base_version"))
    return jsonify(serialize(rec)), 201


@bp.post("/images/<image_id>/edit-text")
def edit_text(image_id):
    rec, info = svc().edit_text(image_id, _json_body().get("instruction"))
    return jsonify(image=serialize(rec), interpreted=info), 201


@bp.post("/images/<image_id>/restore")
def restore(image_id):
    rec = svc().restore(image_id, _json_body().get("version"))
    return jsonify(serialize(rec)), 201


@bp.get("/search")
def search():
    q = request.args.get("q", "")
    try:
        k = int(request.args.get("k", 12))
    except ValueError:
        raise ValidationError("'k' must be an integer.")
    if not 1 <= k <= 50:
        raise ValidationError("'k' must be between 1 and 50.")
    results = svc().search(q, k)
    return jsonify(query=q, count=len(results), results=[serialize(r, s) for r, s in results])


@bp.post("/reindex")
def reindex():
    return jsonify(svc().reindex())
