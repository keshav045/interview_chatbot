"""Standardized API exceptions and JSON error response handlers."""

import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging import get_logger, redact_sensitive, request_id_ctx
from app.llm.base import LLMError

logger = get_logger("app.errors")


class AppError(Exception):
    """Domain error mapped directly to the v1 error JSON envelope."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def _get_request_id(request: Request) -> str:
    rid = getattr(request.state, "request_id", None) or request_id_ctx.get()
    if not rid or rid == "-":
        return uuid.uuid4().hex
    return str(rid)


def build_error_response(
    status_code: int, code: str, message: str, request_id: str
) -> JSONResponse:
    """Return a JSONResponse matching {"error": {"code", "message", "request_id"}}."""
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "code": code,
                "message": message,
                "request_id": request_id,
            }
        },
        headers={"X-Request-ID": request_id},
    )


def _http_status_to_code(status_code: int) -> str:
    mapping = {
        400: "BAD_REQUEST",
        401: "UNAUTHORIZED",
        403: "FORBIDDEN",
        404: "NOT_FOUND",
        409: "CONFLICT",
        413: "PAYLOAD_TOO_LARGE",
        415: "UNSUPPORTED_MEDIA_TYPE",
        422: "VALIDATION_ERROR",
        429: "RATE_LIMITED",
        502: "BAD_GATEWAY",
        503: "SERVICE_UNAVAILABLE",
    }
    return mapping.get(status_code, f"HTTP_{status_code}")


def register_exception_handlers(app: FastAPI) -> None:
    """Register unified exception handlers on the FastAPI instance."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        rid = _get_request_id(request)
        return build_error_response(exc.status_code, exc.code, exc.message, rid)

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        rid = _get_request_id(request)
        code = _http_status_to_code(exc.status_code)
        detail = exc.detail if isinstance(exc.detail, str) else code
        return build_error_response(exc.status_code, code, detail, rid)

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        rid = _get_request_id(request)
        first_err = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(part) for part in first_err.get("loc", ()))
        msg = first_err.get("msg", "Invalid request input")
        detail = f"{loc}: {msg}" if loc else msg
        return build_error_response(422, "VALIDATION_ERROR", detail, rid)

    @app.exception_handler(LLMError)
    async def handle_llm_error(request: Request, exc: LLMError) -> JSONResponse:
        rid = _get_request_id(request)
        logger.error(
            "llm_unavailable",
            request_id=rid,
            error_type=type(exc).__name__,
            detail=redact_sensitive(str(exc)),
        )
        return build_error_response(
            503,
            "LLM_UNAVAILABLE",
            f"Configured LLM provider could not complete the request: {exc}",
            rid,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        rid = _get_request_id(request)
        logger.error(
            "unhandled_exception",
            request_id=rid,
            error_type=type(exc).__name__,
            detail=redact_sensitive(str(exc)),
        )
        return build_error_response(
            500, "INTERNAL_ERROR", "An internal server error occurred.", rid
        )
