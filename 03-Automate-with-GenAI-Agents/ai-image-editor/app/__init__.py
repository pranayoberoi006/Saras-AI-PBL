"""Flask application factory with request IDs, logging and uniform JSON errors."""
import logging
import uuid

from flask import Flask, g, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

from .config import Config
from .errors import AppError
from .routes import bp
from .services import ImageService

log = logging.getLogger("aie")


def create_app(overrides=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = Flask(__name__, static_folder="static", static_url_path="/static")
    app.config.from_object(Config)
    if overrides:
        app.config.update(overrides)

    class Cfg:  # snapshot of the config the service needs (honours overrides)
        pass
    cfg = Cfg()
    for key in dir(Config):
        if key.isupper():
            setattr(cfg, key, app.config[key])
    app.extensions["image_service"] = ImageService(cfg)
    app.register_blueprint(bp, url_prefix="/api")

    @app.before_request
    def _rid():
        g.request_id = uuid.uuid4().hex[:8]

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    def _err(status, code, message, details=None):
        body = {"error": {"code": code, "message": message, "details": details or {},
                          "request_id": getattr(g, "request_id", None)}}
        return jsonify(body), status

    @app.errorhandler(AppError)
    def _app_error(e):
        log.warning("[%s] %s %s -> %s %s", g.request_id, request.method, request.path, e.status, e.message)
        return _err(e.status, e.code, e.message, e.details)

    @app.errorhandler(HTTPException)
    def _http_error(e):
        code = {413: "payload_too_large", 404: "not_found", 405: "method_not_allowed"}.get(e.code, "http_error")
        msg = "Upload is too large." if e.code == 413 else e.description
        return _err(e.code, code, msg)

    @app.errorhandler(Exception)
    def _unexpected(e):
        log.exception("[%s] Unhandled error on %s %s", g.request_id, request.method, request.path)
        return _err(500, "internal_error", "Something went wrong on our side. Quote the request id if you report it.")

    return app
