"""Typed application errors. Every error becomes the same JSON shape:
{"error": {"code": "...", "message": "...", "details": {...}, "request_id": "..."}}"""


class AppError(Exception):
    status = 400
    code = "bad_request"

    def __init__(self, message, *, details=None, status=None, code=None):
        super().__init__(message)
        self.message = message
        self.details = details or {}
        if status:
            self.status = status
        if code:
            self.code = code


class ValidationError(AppError):
    status, code = 422, "validation_error"


class NotFound(AppError):
    status, code = 404, "not_found"


class UnsupportedMedia(AppError):
    status, code = 415, "unsupported_media"


class TooLarge(AppError):
    status, code = 413, "payload_too_large"


class IndexUnavailable(AppError):
    status, code = 503, "index_unavailable"
