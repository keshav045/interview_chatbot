"""Optional Sentry and Langfuse observability hooks with strict PII scrubbing."""

from typing import Any

from app.config import Settings
from app.core.logging import get_logger, redact_sensitive

_logger = get_logger("app.observability")


def _scrub_sentry_event(event: dict[str, Any], _hint: dict[str, Any]) -> dict[str, Any]:
    """Redact tokens, emails, and phones from Sentry exception and request payloads."""
    request = event.get("request")
    if isinstance(request, dict):
        headers = request.get("headers")
        if isinstance(headers, dict):
            for sensitive_key in ("authorization", "Authorization", "cookie", "Cookie"):
                if sensitive_key in headers:
                    headers[sensitive_key] = "[REDACTED]"

    exc_info = event.get("exception")
    if isinstance(exc_info, dict):
        values = exc_info.get("values")
        if isinstance(values, list):
            for item in values:
                if isinstance(item, dict) and isinstance(item.get("value"), str):
                    item["value"] = redact_sensitive(item["value"])

    msg = event.get("message")
    if isinstance(msg, str):
        event["message"] = redact_sensitive(msg)
    return event


def init_observability(settings: Settings) -> bool:
    """Initialize optional Sentry error reporting when SENTRY_DSN is set."""
    if not settings.sentry_dsn.strip():
        return False
    try:
        import importlib

        sentry_sdk = importlib.import_module("sentry_sdk")
        sentry_sdk.init(
            dsn=settings.sentry_dsn.strip(),
            environment=settings.env,
            send_default_pii=False,
            before_send=_scrub_sentry_event,
        )
        _logger.info("sentry_initialized", env=settings.env)
        return True
    except ImportError:
        _logger.warning("sentry_sdk_not_installed")
        return False


def emit_llm_observability_span(
    settings: Settings,
    *,
    name: str,
    model: str,
    prompt_version: str,
    latency_ms: float,
    usage: dict[str, int],
) -> None:
    """Emit metadata-only LLM telemetry to Langfuse when explicitly configured."""
    if not (settings.langfuse_public_key.strip() and settings.langfuse_secret_key.strip()):
        return
    try:
        import importlib

        langfuse_mod = importlib.import_module("langfuse")
        client_cls = getattr(langfuse_mod, "Langfuse", None)
        if client_cls is None:
            return
        client = client_cls(
            public_key=settings.langfuse_public_key.strip(),
            secret_key=settings.langfuse_secret_key.strip(),
            host=settings.langfuse_host.strip() or "https://cloud.langfuse.com",
        )
        client.trace(
            name=name,
            metadata={
                "model": model,
                "prompt_version": prompt_version,
                "latency_ms": latency_ms,
                "usage": usage,
            },
        )
    except Exception as exc:
        _logger.warning("langfuse_emit_skipped", reason=redact_sensitive(str(exc)))
