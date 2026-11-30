"""Langfuse observability and tracing helpers for the RAG pipeline.

Provides centralized lifecycle management (setup, flush, shutdown) and
thin, fail-safe wrappers around the Langfuse v3 OpenTelemetry-native SDK
so tracing degrades gracefully when disabled or unconfigured.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from functools import wraps
import inspect
import os
from typing import Any, Literal, TypeVar

from loguru import logger

try:
    from langfuse import (
        Langfuse,
        get_client as _langfuse_get_client,
        observe as _langfuse_observe,
        propagate_attributes as _langfuse_propagate_attributes,
    )

    _LANGFUSE_AVAILABLE = True
except ImportError:
    Langfuse = None  # type: ignore[assignment]
    _langfuse_get_client = None  # type: ignore[assignment]
    _langfuse_observe = None  # type: ignore[assignment]
    _langfuse_propagate_attributes = None  # type: ignore[assignment]
    _LANGFUSE_AVAILABLE = False

ObservationType = Literal[
    "span",
    "generation",
    "event",
    "agent",
    "tool",
    "chain",
    "retriever",
    "evaluator",
    "embedding",
    "guardrail",
]

F = TypeVar("F", bound=Callable[..., Any])

_tracing_enabled: bool = False
_langfuse_client: Any = None


def is_tracing_enabled() -> bool:
    """Return True if Langfuse tracing is initialized and active."""
    return _tracing_enabled and _LANGFUSE_AVAILABLE


def setup_tracing(
    public_key: str | None,
    secret_key: str | None,
    base_url: str | None = None,
    enabled: bool = True,
) -> bool:
    """Initialize the Langfuse client and verify connectivity.

    Syncs credentials into process environment variables so the Langfuse v3
    OpenTelemetry tracer picks them up consistently across all spans.

    Args:
        public_key: Langfuse project public key.
        secret_key: Langfuse project secret key.
        base_url: Langfuse server base URL (e.g. ``http://localhost:3001``).
        enabled: Master toggle for enabling or disabling tracing.

    Returns:
        True if tracing was initialized successfully, False otherwise.
    """
    global _tracing_enabled, _langfuse_client

    if not enabled:
        _tracing_enabled = False
        os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
        logger.info("Langfuse tracing is disabled via configuration")
        return False

    if not _LANGFUSE_AVAILABLE:
        _tracing_enabled = False
        logger.warning(
            "Langfuse package is not installed; LLM and retrieval tracing disabled"
        )
        return False

    if not public_key or not secret_key:
        _tracing_enabled = False
        os.environ["LANGFUSE_TRACING_ENABLED"] = "false"
        logger.warning(
            "Langfuse API keys are not configured; LLM and retrieval tracing disabled"
        )
        return False

    os.environ["LANGFUSE_PUBLIC_KEY"] = public_key
    os.environ["LANGFUSE_SECRET_KEY"] = secret_key
    os.environ["LANGFUSE_TRACING_ENABLED"] = "true"
    if base_url:
        os.environ["LANGFUSE_BASE_URL"] = base_url

    try:
        init_kwargs: dict[str, Any] = {
            "public_key": public_key,
            "secret_key": secret_key,
            "tracing_enabled": True,
        }
        if base_url:
            init_kwargs["base_url"] = base_url

        _langfuse_client = Langfuse(**init_kwargs)
        _tracing_enabled = True

        if _langfuse_client.auth_check():
            logger.info(
                "Langfuse tracing initialized and authenticated (base_url={})",
                base_url or "default",
            )
        else:
            logger.warning(
                "Langfuse auth check failed (base_url={}); traces may not be delivered",
                base_url or "default",
            )
        return True
    except Exception:
        _tracing_enabled = False
        _langfuse_client = None
        logger.exception(
            "Failed to initialize Langfuse tracing (base_url={}); continuing without tracing",
            base_url or "default",
        )
        return False


def shutdown_tracing() -> None:
    """Flush buffered traces and shut down the Langfuse client cleanly."""
    global _tracing_enabled, _langfuse_client

    if not _tracing_enabled:
        return

    try:
        client = _get_active_client()
        if client is not None:
            client.flush()
            client.shutdown()
            logger.info("Langfuse tracing flushed and shut down")
    except Exception:
        logger.exception("Error while shutting down Langfuse tracing")
    finally:
        _tracing_enabled = False
        _langfuse_client = None


def _get_active_client() -> Any:
    """Return the active Langfuse client instance, or None when disabled."""
    if not is_tracing_enabled():
        return None
    if _langfuse_client is not None:
        return _langfuse_client
    if _langfuse_get_client is not None:
        return _langfuse_get_client()
    return None


def observe(
    *,
    name: str | None = None,
    as_type: ObservationType | None = None,
    capture_input: bool = True,
    capture_output: bool = True,
) -> Callable[[F], F]:
    """Decorate a sync or async function as a Langfuse observation.

    Evaluates ``is_tracing_enabled()`` dynamically at call time so decorated
    functions incur negligible overhead and produce no warnings when tracing
    is disabled or unconfigured.

    Args:
        name: Display name for the observation in Langfuse.
        as_type: Semantic observation type (e.g. ``generation``, ``retriever``,
            ``embedding``, ``span``).
        capture_input: Whether Langfuse should auto-capture function arguments.
        capture_output: Whether Langfuse should auto-capture return values.

    Returns:
        Wrapped callable preserving the original signature.
    """

    def decorator(func: F) -> F:
        if not _LANGFUSE_AVAILABLE or _langfuse_observe is None:
            return func

        observe_kwargs: dict[str, Any] = {
            "capture_input": capture_input,
            "capture_output": capture_output,
        }
        if name is not None:
            observe_kwargs["name"] = name
        if as_type is not None:
            observe_kwargs["as_type"] = as_type

        observed_func = _langfuse_observe(**observe_kwargs)(func)

        if inspect.iscoroutinefunction(func):

            @wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                if not is_tracing_enabled():
                    return await func(*args, **kwargs)
                return await observed_func(*args, **kwargs)

            return async_wrapper  # type: ignore[return-value]

        @wraps(func)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            if not is_tracing_enabled():
                return func(*args, **kwargs)
            return observed_func(*args, **kwargs)

        return sync_wrapper  # type: ignore[return-value]

    return decorator


def propagate_attributes(
    *,
    trace_name: str | None = None,
    metadata: dict[str, str] | None = None,
    tags: list[str] | None = None,
    user_id: str | None = None,
    session_id: str | None = None,
) -> AbstractContextManager[Any]:
    """Propagate trace-level attributes to the current and all child observations.

    Returns a no-op context manager when Langfuse tracing is disabled.

    Args:
        trace_name: Optional trace name override.
        metadata: String key-value metadata propagated to all nested spans.
        tags: List of string tags attached to the trace.
        user_id: Optional end-user identifier.
        session_id: Optional session identifier.

    Returns:
        Context manager applying the attributes while active.
    """
    if not is_tracing_enabled() or _langfuse_propagate_attributes is None:
        return nullcontext()

    payload = _drop_none(
        {
            "trace_name": trace_name,
            "metadata": metadata,
            "tags": tags,
            "user_id": user_id,
            "session_id": session_id,
        }
    )
    if not payload:
        return nullcontext()

    try:
        return _langfuse_propagate_attributes(**payload)
    except Exception:
        logger.debug("Failed to propagate Langfuse attributes", exc_info=True)
        return nullcontext()


def update_current_span(
    *,
    input: Any = None,
    output: Any = None,
    metadata: dict[str, Any] | None = None,
    level: str | None = None,
    status_message: str | None = None,
) -> None:
    """Safely enrich the active Langfuse span (including retriever/embedding)."""
    client = _get_active_client()
    if client is None:
        return

    payload = _drop_none(
        {
            "input": input,
            "output": output,
            "metadata": metadata,
            "level": level,
            "status_message": status_message,
        }
    )
    if not payload:
        return

    try:
        client.update_current_span(**payload)
    except Exception:
        logger.debug("Failed to update current Langfuse span", exc_info=True)


def update_current_generation(
    *,
    model: str | None = None,
    model_parameters: dict[str, Any] | None = None,
    input: Any = None,
    output: Any = None,
    usage_details: dict[str, int] | None = None,
    metadata: dict[str, Any] | None = None,
    level: str | None = None,
    status_message: str | None = None,
) -> None:
    """Safely enrich the active Langfuse generation with model and usage data."""
    client = _get_active_client()
    if client is None:
        return

    payload = _drop_none(
        {
            "model": model,
            "model_parameters": model_parameters,
            "input": input,
            "output": output,
            "usage_details": usage_details,
            "metadata": metadata,
            "level": level,
            "status_message": status_message,
        }
    )
    if not payload:
        return

    try:
        client.update_current_generation(**payload)
    except Exception:
        logger.debug("Failed to update current Langfuse generation", exc_info=True)


def _drop_none(data: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of ``data`` omitting keys whose value is None."""
    return {key: value for key, value in data.items() if value is not None}
