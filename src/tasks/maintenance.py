import asyncio

from celery import Task
from loguru import logger

from celery_app import celery_app
from src.core.resources import create_app_resources
from src.helpers.config import get_settings
from src.helpers.idempotency_manager import (
    DEFAULT_TASK_RETENTION_SECONDS,
    IdempotencyManager,
)

CLEAN_CELERY_EXECUTIONS_TASK_NAME = "maintenance.clean_celery_executions_table"


async def _clean_celery_executions_table(
    task_instance: Task,
    time_retention: int = DEFAULT_TASK_RETENTION_SECONDS,
) -> dict[str, int | str]:
    """Async implementation that deletes expired Celery task execution records.

    Opens a lightweight PostgreSQL-only resource context with ``NullPool`` so
    asyncpg connections are never reused across separate ``asyncio.run`` loops.

    Args:
        task_instance: Bound Celery task instance for reporting state updates.
        time_retention: Retention window in seconds (default: 86400 = 24 hours).

    Returns:
        JSON-serializable summary containing the cleanup status and deleted row count.
    """
    settings = get_settings()

    task_instance.update_state(
        state="PROGRESS",
        meta={
            "status": "Cleaning old Celery task execution records",
            "time_retention_seconds": time_retention,
        },
    )

    async with create_app_resources(
        settings,
        use_null_pool=True,
        include_vector_db=False,
        include_llm=False,
        include_templates=False,
    ) as resources:
        idempotency_manager = IdempotencyManager(
            db_client=resources.db_client,
            db_engine=resources.postgres_async_engine,
        )
        try:
            deleted_records = await idempotency_manager.cleanup_old_tasks(
                time_retention=time_retention,
            )
            return {
                "signal": "CLEANUP_SUCCESS",
                "deleted_records": deleted_records,
                "time_retention_seconds": time_retention,
            }
        except Exception as exc:
            logger.exception(
                "Failed to clean celery_task_executions table (time_retention={} error={})",
                time_retention,
                str(exc),
            )
            raise


@celery_app.task(
    bind=True,
    name=CLEAN_CELERY_EXECUTIONS_TASK_NAME,
    autoretry_for=(Exception,),
    dont_autoretry_for=(ValueError,),
    retry_kwargs={"max_retries": 3, "countdown": 30},
)
def clean_celery_executions_table(
    self: Task,
    time_retention: int = DEFAULT_TASK_RETENTION_SECONDS,
) -> dict[str, int | str]:
    """Scheduled maintenance task that removes old records from ``celery_task_executions``.

    Args:
        time_retention: Retention window in seconds (default: 86400 = 24 hours).

    Returns:
        JSON-serializable summary dictionary stored in the Celery result backend.
    """
    return asyncio.run(
        _clean_celery_executions_table(
            task_instance=self,
            time_retention=time_retention,
        )
    )
