import logging
import sys
import time
import uuid
from pathlib import Path
from typing import Iterable

from fastapi import FastAPI, Request, Response
from loguru import logger
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.types import ASGIApp

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent

CONSOLE_LOG_FORMAT: str = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{extra[request_id]}</cyan> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
    "<level>{message}</level>"
)

FILE_LOG_FORMAT: str = (
    "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
    "{level: <8} | "
    "pid={process} | "
    "req={extra[request_id]} | "
    "{name}:{function}:{line} - "
    "{message}"
)

DEFAULT_REQUEST_ID: str = "-"


class InterceptHandler(logging.Handler):
    """Route standard-library logging records into Loguru."""

    def emit(self, record: logging.LogRecord) -> None:
        """Forward a standard logging record to Loguru with accurate caller depth."""
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        frame, depth = logging.currentframe(), 2
        while frame is not None and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )


def _resolve_log_path(log_dir: str | Path, log_file_name: str) -> Path:
    """Resolve and create the target log directory, returning the full log file path."""
    dir_path = Path(log_dir)
    if not dir_path.is_absolute():
        dir_path = PROJECT_ROOT / dir_path
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path / log_file_name


def _intercept_stdlib_logging(log_level: str) -> None:
    """Redirect Python standard logging and server loggers to Loguru."""
    intercept_handler = InterceptHandler()
    logging.basicConfig(handlers=[intercept_handler], level=0, force=True)

    for logger_name in ("uvicorn", "uvicorn.error", "fastapi", "alembic"):
        stdlib_logger = logging.getLogger(logger_name)
        stdlib_logger.handlers = [intercept_handler]
        stdlib_logger.propagate = False

    # Suppress duplicate Uvicorn access logs; RequestLoggingMiddleware handles HTTP logging.
    access_logger = logging.getLogger("uvicorn.access")
    access_logger.handlers = [intercept_handler]
    access_logger.propagate = False
    access_logger.setLevel(logging.WARNING)

    # Keep SQLAlchemy engine logs quiet unless DEBUG is requested.
    sql_logger = logging.getLogger("sqlalchemy.engine")
    sql_logger.handlers = [intercept_handler]
    sql_logger.propagate = False
    sql_logger.setLevel(
        logging.INFO if log_level.upper() == "DEBUG" else logging.WARNING
    )


def setup_logging(
    log_level: str = "INFO",
    log_dir: str | Path = "logs",
    log_file_name: str = "app.log",
    rotation: str = "10 MB",
    retention: str = "14 days",
    compression: str = "zip",
    serialize: bool = False,
) -> Path:
    """Configure centralized Loguru logging to stdout and a rotating file sink.

    Args:
        log_level: Minimum log level (e.g., DEBUG, INFO, WARNING, ERROR).
        log_dir: Directory path for the central log file (relative to project root if not absolute).
        log_file_name: Name of the central log file inside ``log_dir``.
        rotation: Loguru rotation policy (e.g., ``"10 MB"``, ``"00:00"``).
        retention: Loguru retention policy (e.g., ``"14 days"``).
        compression: Compression format for rotated files (e.g., ``"zip"``, ``"gz"``).
        serialize: Emit JSON-formatted log records when True (ideal for Loki/Grafana).

    Returns:
        Path: Resolved path to the central log file.
    """
    normalized_level = log_level.upper()
    log_file_path = _resolve_log_path(log_dir=log_dir, log_file_name=log_file_name)

    logger.remove()
    logger.configure(extra={"request_id": DEFAULT_REQUEST_ID})

    logger.add(
        sys.stdout,
        level=normalized_level,
        format=CONSOLE_LOG_FORMAT,
        colorize=not serialize,
        serialize=serialize,
        backtrace=True,
        diagnose=False,
        enqueue=True,
    )

    logger.add(
        str(log_file_path),
        level=normalized_level,
        format=FILE_LOG_FORMAT,
        rotation=rotation,
        retention=retention,
        compression=compression or None,
        encoding="utf-8",
        serialize=serialize,
        backtrace=True,
        diagnose=False,
        enqueue=True,
    )

    _intercept_stdlib_logging(normalized_level)

    logger.info(
        "Logging initialized (level={}, file={}, serialize={})",
        normalized_level,
        log_file_path,
        serialize,
    )
    return log_file_path


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Middleware that assigns a request ID and logs HTTP request lifecycle."""

    def __init__(
        self,
        app: ASGIApp,
        excluded_paths: Iterable[str] = ("/metrics",),
    ) -> None:
        super().__init__(app)
        self.excluded_paths = set(excluded_paths)

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        """Bind a correlation request_id, measure latency, and log outcome."""
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        path = request.url.path
        method = request.method
        client_ip = request.client.host if request.client else "unknown"
        is_excluded = path in self.excluded_paths

        start_time = time.perf_counter()

        with logger.contextualize(request_id=request_id):
            if not is_excluded:
                logger.debug(
                    "HTTP request started: method={} path={} client={}",
                    method,
                    path,
                    client_ip,
                )

            try:
                response = await call_next(request)
            except Exception:
                duration_ms = (time.perf_counter() - start_time) * 1000
                logger.exception(
                    "HTTP request failed with unhandled exception: method={} path={} duration_ms={:.2f} client={}",
                    method,
                    path,
                    duration_ms,
                    client_ip,
                )
                raise

            duration_ms = (time.perf_counter() - start_time) * 1000
            response.headers["X-Request-ID"] = request_id

            if is_excluded:
                logger.debug(
                    "HTTP request completed: method={} path={} status={} duration_ms={:.2f}",
                    method,
                    path,
                    response.status_code,
                    duration_ms,
                )
            elif response.status_code >= 500:
                logger.error(
                    "HTTP request completed: method={} path={} status={} duration_ms={:.2f} client={}",
                    method,
                    path,
                    response.status_code,
                    duration_ms,
                    client_ip,
                )
            elif response.status_code >= 400:
                logger.warning(
                    "HTTP request completed: method={} path={} status={} duration_ms={:.2f} client={}",
                    method,
                    path,
                    response.status_code,
                    duration_ms,
                    client_ip,
                )
            else:
                logger.info(
                    "HTTP request completed: method={} path={} status={} duration_ms={:.2f} client={}",
                    method,
                    path,
                    response.status_code,
                    duration_ms,
                    client_ip,
                )

            return response


def setup_request_logging(
    app: FastAPI,
    excluded_paths: Iterable[str] = ("/metrics",),
) -> None:
    """Attach HTTP request/response correlation logging middleware to FastAPI.

    Args:
        app: FastAPI application instance.
        excluded_paths: Paths logged only at DEBUG level (e.g., Prometheus scrape path).
    """
    app.add_middleware(RequestLoggingMiddleware, excluded_paths=excluded_paths)
