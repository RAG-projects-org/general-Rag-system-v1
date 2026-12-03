from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from enum import StrEnum
import hashlib
import json
from typing import Any
import uuid

from loguru import logger
from sqlalchemy import and_, delete, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from src.models.db_schemas.rag_data_postgres.schemas import TaskExecution

DEFAULT_TASK_TIME_LIMIT_SECONDS = 600
DEFAULT_TASK_RETENTION_SECONDS = 86400


class TaskExecutionStatus(StrEnum):
    """Supported execution lifecycle statuses for idempotent Celery tasks."""

    PENDING = "PENDING"
    STARTED = "STARTED"
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"
    RETRY = "RETRY"


_IN_PROGRESS_STATUSES: frozenset[str] = frozenset(
    {
        TaskExecutionStatus.PENDING,
        TaskExecutionStatus.STARTED,
        TaskExecutionStatus.RETRY,
    }
)

_TERMINAL_STATUSES: frozenset[str] = frozenset(
    {
        TaskExecutionStatus.SUCCESS,
        TaskExecutionStatus.FAILURE,
    }
)


class TaskExecutionNotFoundError(Exception):
    """Raised when a task execution record cannot be found by its identifier."""


class IdempotencyManager:
    """Manages idempotency tracking for Celery task executions in PostgreSQL."""

    def __init__(
        self,
        db_client: async_sessionmaker[AsyncSession],
        db_engine: AsyncEngine | None = None,
    ) -> None:
        """Initialize the idempotency manager with database dependencies.

        Args:
            db_client: Async SQLAlchemy session factory (or session instance).
            db_engine: Optional async SQLAlchemy database engine.
        """
        self.db_client = db_client
        self.db_engine = db_engine

    def _get_session(self) -> AsyncSession:
        """Return a new AsyncSession from the configured session factory."""
        if callable(self.db_client):
            return self.db_client()
        return self.db_client

    @staticmethod
    def extract_celery_task_id(task_instance: Any) -> str | uuid.UUID | None:
        """Safely extract a UUID task ID from a Celery task instance's request."""
        request = getattr(task_instance, "request", None)
        raw_id = getattr(request, "id", None)
        return raw_id if isinstance(raw_id, (str, uuid.UUID)) else None

    @staticmethod
    def resolve_task_time_limit(settings: Any) -> int:
        """Read CELERY_TASK_TIME_LIMIT from settings, falling back to the default."""
        configured = getattr(settings, "CELERY_TASK_TIME_LIMIT", None)
        if isinstance(configured, int) and configured > 0:
            return configured
        return DEFAULT_TASK_TIME_LIMIT_SECONDS

    @staticmethod
    def _parse_uuid(value: str | uuid.UUID | None) -> uuid.UUID | None:
        """Validate and normalize an optional Celery task ID into a UUID."""
        if value is None or isinstance(value, uuid.UUID):
            return value
        try:
            return uuid.UUID(value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid celery_task_id '{value}': expected a valid UUID string."
            ) from exc

    @staticmethod
    def _is_task_stale(task: TaskExecution, task_time_limit: int) -> bool:
        """Return True if an in-progress task has exceeded the configured time limit."""
        reference_time = task.started_at or task.created_at
        if reference_time is None:
            return False

        if reference_time.tzinfo is None:
            reference_time = reference_time.replace(tzinfo=timezone.utc)

        elapsed = datetime.now(timezone.utc) - reference_time
        return elapsed > timedelta(seconds=task_time_limit)

    def create_args_hash(self, task_name: str, task_args: dict[str, Any]) -> str:
        """Create a deterministic SHA-256 hash from a task name and its arguments.

        Args:
            task_name: Name of the Celery task.
            task_args: Dictionary of arguments passed to the task.

        Returns:
            Hexadecimal SHA-256 digest string.
        """
        combined_data = {
            **task_args,
            "task_name": task_name,
        }

        json_string = json.dumps(combined_data, sort_keys=True, default=str)
        return hashlib.sha256(json_string.encode()).hexdigest()

    async def create_task_record(
        self,
        task_name: str,
        task_args: dict[str, Any],
        celery_task_id: str | uuid.UUID | None = None,
    ) -> TaskExecution:
        """Create a new task execution record, or reset an existing failed/stale one.

        Args:
            task_name: Registered Celery task name.
            task_args: Task input arguments used for idempotency hashing.
            celery_task_id: Optional Celery task UUID.

        Returns:
            Persisted ``TaskExecution`` ORM instance.
        """
        args_hash = self.create_args_hash(task_name, task_args)
        parsed_task_id = self._parse_uuid(celery_task_id)
        now = datetime.now(timezone.utc)

        async with self._get_session() as session:
            existing_record = await self._fetch_by_hash(session, task_name, args_hash)
            if existing_record is not None:
                return await self._reset_task_record(
                    session=session,
                    task_record=existing_record,
                    task_args=task_args,
                    celery_task_id=parsed_task_id,
                    started_at=now,
                )

            task_record = TaskExecution(
                task_name=task_name,
                task_args_hash=args_hash,
                celery_task_id=parsed_task_id,
                status=TaskExecutionStatus.PENDING,
                task_args=task_args,
                started_at=now,
            )
            session.add(task_record)

            try:
                await session.commit()
            except IntegrityError:
                await session.rollback()
                logger.warning(
                    "Concurrent task record creation detected (task_name={} hash={})",
                    task_name,
                    args_hash,
                )
                concurrent_record = await self._fetch_by_hash(
                    session, task_name, args_hash
                )
                if concurrent_record is not None:
                    return concurrent_record
                raise

            await session.refresh(task_record)
            logger.info(
                "Created task execution record (execution_id={} task_name={} celery_task_id={})",
                task_record.execution_id,
                task_name,
                parsed_task_id,
            )
            return task_record

    async def update_task_status(
        self,
        execution_id: int,
        status: str,
        result: dict[str, Any] | None = None,
    ) -> TaskExecution:
        """Update the lifecycle status, timestamps, and optional result of a task record.

        Args:
            execution_id: Primary key of the ``TaskExecution`` record.
            status: New status value (e.g., PENDING, STARTED, SUCCESS, FAILURE, RETRY).
            result: Optional JSON-serializable result or error payload.

        Returns:
            Updated ``TaskExecution`` ORM instance.

        Raises:
            TaskExecutionNotFoundError: If no record exists for ``execution_id``.
        """
        normalized_status = status.upper()
        now = datetime.now(timezone.utc)

        async with self._get_session() as session:
            stmt = select(TaskExecution).where(
                TaskExecution.execution_id == execution_id
            )
            query_result = await session.execute(stmt)
            task_record = query_result.scalar_one_or_none()

            if task_record is None:
                raise TaskExecutionNotFoundError(
                    f"TaskExecution record with execution_id={execution_id} was not found."
                )

            task_record.status = normalized_status
            if result is not None:
                task_record.result = result

            if (
                normalized_status == TaskExecutionStatus.STARTED
                and task_record.started_at is None
            ):
                task_record.started_at = now

            if normalized_status in _TERMINAL_STATUSES:
                task_record.completed_at = now

            task_record.updated_at = now
            await session.commit()
            await session.refresh(task_record)

            logger.info(
                "Updated task execution status (execution_id={} status={})",
                execution_id,
                normalized_status,
            )
            return task_record

    async def get_existing_task(
        self,
        task_name: str,
        task_args: dict[str, Any],
        celery_task_id: str | uuid.UUID | None = None,
    ) -> TaskExecution | None:
        """Retrieve an existing task execution record by (task_name, args_hash) or celery_task_id.

        Args:
            task_name: Registered Celery task name.
            task_args: Task input arguments used to compute the lookup hash.
            celery_task_id: Optional Celery task UUID to also check against.

        Returns:
            Matching ``TaskExecution`` record if found, otherwise ``None``.
        """
        args_hash = self.create_args_hash(task_name, task_args)
        parsed_task_id = self._parse_uuid(celery_task_id)

        hash_match = and_(
            TaskExecution.task_name == task_name,
            TaskExecution.task_args_hash == args_hash,
        )
        condition = (
            or_(hash_match, TaskExecution.celery_task_id == parsed_task_id)
            if parsed_task_id is not None
            else hash_match
        )
        stmt = (
            select(TaskExecution)
            .where(condition)
            .order_by(TaskExecution.created_at.desc())
            .limit(1)
        )
        async with self._get_session() as session:
            result = await session.execute(stmt)
            return result.scalar_one_or_none()

    async def should_execute_task(
        self,
        task_name: str,
        task_args: dict[str, Any],
        celery_task_id: str | uuid.UUID | None = None,
        task_time_limit: int = DEFAULT_TASK_TIME_LIMIT_SECONDS,
    ) -> tuple[bool, TaskExecution | None]:
        """Determine whether a task should execute based on prior execution history.

        Decision rules:
        - No prior record: execute (``(True, None)``).
        - Prior ``SUCCESS``: skip and return cached execution (``(False, record)``).
        - Prior in-progress (``PENDING``, ``STARTED``, ``RETRY``):
          - Within ``task_time_limit``: skip (``(False, record)``).
          - Exceeded ``task_time_limit`` (stale/crashed worker): allow re-execution (``(True, record)``).
        - Prior ``FAILURE`` (or any other status): allow re-execution (``(True, record)``).

        Args:
            task_name: Registered Celery task name.
            task_args: Task input arguments.
            celery_task_id: Optional Celery task UUID to include in the lookup.
            task_time_limit: Maximum seconds an in-progress task is considered active.

        Returns:
            Tuple of ``(should_execute, existing_task)``.
        """
        existing_task = await self.get_existing_task(
            task_name=task_name,
            task_args=task_args,
            celery_task_id=celery_task_id,
        )
        if existing_task is None:
            return True, None

        current_status = (existing_task.status or "").upper()

        if current_status == TaskExecutionStatus.SUCCESS:
            logger.info(
                "Skipping already succeeded task (execution_id={} task_name={})",
                existing_task.execution_id,
                task_name,
            )
            return False, existing_task

        if current_status in _IN_PROGRESS_STATUSES:
            if not self._is_task_stale(existing_task, task_time_limit):
                logger.info(
                    "Skipping active in-progress task (execution_id={} task_name={} status={})",
                    existing_task.execution_id,
                    task_name,
                    current_status,
                )
                return False, existing_task

            logger.warning(
                "Existing task exceeded time limit; allowing re-execution "
                "(execution_id={} task_name={} status={} limit_seconds={})",
                existing_task.execution_id,
                task_name,
                current_status,
                task_time_limit,
            )
            return True, existing_task

        logger.info(
            "Previous task did not succeed; allowing re-execution "
            "(execution_id={} task_name={} status={})",
            existing_task.execution_id,
            task_name,
            current_status,
        )
        return True, existing_task

    async def execute_idempotent_task(
        self,
        task_name: str,
        task_args: dict[str, Any],
        operation: Callable[[], Awaitable[dict[str, Any]]],
        celery_task_id: str | uuid.UUID | None = None,
        task_time_limit: int = DEFAULT_TASK_TIME_LIMIT_SECONDS,
    ) -> dict[str, Any]:
        """Run an async task operation guarded by PostgreSQL idempotency tracking.

        Args:
            task_name: Registered Celery task name.
            task_args: Task input arguments used for idempotency hashing.
            operation: Zero-argument async callable executing the task body.
            celery_task_id: Optional Celery task UUID.
            task_time_limit: Maximum seconds an in-progress task is considered active.

        Returns:
            Result dictionary from the executed operation or cached/skipped execution.
        """
        should_execute, existing_task = await self.should_execute_task(
            task_name=task_name,
            task_args=task_args,
            celery_task_id=celery_task_id,
            task_time_limit=task_time_limit,
        )
        if not should_execute and existing_task is not None:
            return self._build_skipped_response(existing_task)

        task_record = await self.create_task_record(
            task_name=task_name,
            task_args=task_args,
            celery_task_id=celery_task_id,
        )
        await self.update_task_status(
            execution_id=task_record.execution_id,
            status=TaskExecutionStatus.STARTED,
        )

        try:
            result = await operation()
        except Exception as exc:
            await self._record_failure_safely(task_record.execution_id, exc)
            raise

        await self.update_task_status(
            execution_id=task_record.execution_id,
            status=TaskExecutionStatus.SUCCESS,
            result=result,
        )
        return result

    async def cleanup_old_tasks(
        self,
        time_retention: int = DEFAULT_TASK_RETENTION_SECONDS,
    ) -> int:
        """Delete task execution records older than ``time_retention`` seconds.

        Args:
            time_retention: Retention window in seconds (default: 86400 = 24 hours).

        Returns:
            Number of deleted task execution records.

        Raises:
            ValueError: If ``time_retention`` is negative.
        """
        if time_retention < 0:
            raise ValueError(
                f"time_retention must be non-negative, got {time_retention}."
            )

        cutoff_time = datetime.now(timezone.utc) - timedelta(seconds=time_retention)
        stmt = delete(TaskExecution).where(TaskExecution.created_at < cutoff_time)

        async with self._get_session() as session:
            result = await session.execute(stmt)
            await session.commit()
            deleted_count = int(result.rowcount or 0)

        logger.info(
            "Cleaned up old task execution records (deleted={} retention_seconds={} cutoff={})",
            deleted_count,
            time_retention,
            cutoff_time.isoformat(),
        )
        return deleted_count

    @staticmethod
    def _build_skipped_response(existing_task: TaskExecution) -> dict[str, Any]:
        """Build the return payload when a duplicate execution is skipped."""
        status = (existing_task.status or "").upper()
        if status == TaskExecutionStatus.SUCCESS and isinstance(
            existing_task.result, dict
        ):
            return existing_task.result

        signal = (
            "TASK_ALREADY_COMPLETED"
            if status == TaskExecutionStatus.SUCCESS
            else "TASK_ALREADY_IN_PROGRESS"
        )
        return {
            "signal": signal,
            "status": status,
            "execution_id": existing_task.execution_id,
        }

    async def _record_failure_safely(
        self,
        execution_id: int,
        exc: Exception,
    ) -> None:
        """Persist FAILURE status without masking the original task exception."""
        error_payload: dict[str, Any] = {
            "error": str(exc),
            "error_type": type(exc).__name__,
        }
        signal = getattr(exc, "signal", None)
        if signal is not None:
            error_payload["signal"] = getattr(signal, "value", str(signal))

        try:
            await self.update_task_status(
                execution_id=execution_id,
                status=TaskExecutionStatus.FAILURE,
                result=error_payload,
            )
        except Exception:
            logger.exception(
                "Failed to persist FAILURE status for execution_id={}",
                execution_id,
            )

    @staticmethod
    async def _fetch_by_hash(
        session: AsyncSession,
        task_name: str,
        args_hash: str,
    ) -> TaskExecution | None:
        """Fetch a single task execution record by its unique (task_name, task_args_hash) key."""
        stmt = select(TaskExecution).where(
            TaskExecution.task_name == task_name,
            TaskExecution.task_args_hash == args_hash,
        )
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    @staticmethod
    async def _reset_task_record(
        session: AsyncSession,
        task_record: TaskExecution,
        task_args: dict[str, Any],
        celery_task_id: uuid.UUID | None,
        started_at: datetime,
    ) -> TaskExecution:
        """Reset an existing task record for re-execution without violating uniqueness."""
        task_record.celery_task_id = celery_task_id
        task_record.status = TaskExecutionStatus.PENDING
        task_record.task_args = task_args
        task_record.result = None
        task_record.started_at = started_at
        task_record.completed_at = None
        task_record.updated_at = started_at

        await session.commit()
        await session.refresh(task_record)
        logger.info(
            "Reset existing task execution record for retry (execution_id={} task_name={})",
            task_record.execution_id,
            task_record.task_name,
        )
        return task_record
