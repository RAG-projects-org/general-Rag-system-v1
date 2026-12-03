import asyncio
from typing import Any

from celery import Task
from loguru import logger

from celery_app import celery_app
from src.core.resources import create_app_resources
from src.helpers.config import get_settings
from src.helpers.idempotency_manager import IdempotencyManager
from src.services.file_processing_service import (
    FileProcessingError,
    FileProcessingService,
)

PROCESS_PROJECT_FILES_TASK_NAME = "src.tasks.file_processing.process_project_files"


async def _process_project_files(
    task_instance: Task,
    project_id: int,
    file_id: str | None = None,
    chunk_size: int = 100,
    overlap_size: int = 20,
    do_reset: bool | int = False,
) -> dict[str, int | str]:
    """
    Async implementation executed inside the Celery task event loop.

    Opens an isolated per-task resource context with ``NullPool`` so asyncpg
    connections are never reused across separate ``asyncio.run`` event loops.
    """
    settings = get_settings()

    def _report_progress(meta: dict[str, Any]) -> None:
        task_instance.update_state(state="PROGRESS", meta=meta)

    _report_progress(
        {
            "project_id": project_id,
            "status": "Starting file processing",
        }
    )

    async with create_app_resources(
        settings,
        use_null_pool=True,
        include_vector_db=bool(do_reset),
        include_llm=False,
        include_templates=False,
    ) as resources:
        idempotency_manager = IdempotencyManager(
            db_client=resources.db_client,
            db_engine=resources.postgres_async_engine,
        )
        service = FileProcessingService(
            db_client=resources.db_client,
            vector_db_client=resources.vector_db_client,
        )
        task_args: dict[str, Any] = {
            "project_id": project_id,
            "file_id": file_id,
            "chunk_size": chunk_size,
            "overlap_size": overlap_size,
            "do_reset": bool(do_reset),
        }

        async def _run_processing() -> dict[str, int | str]:
            try:
                result = await service.process_project_files(
                    project_id=project_id,
                    file_id=file_id,
                    chunk_size=chunk_size,
                    overlap_size=overlap_size,
                    do_reset=do_reset,
                    on_progress=_report_progress,
                )
                return result.to_dict()
            except FileProcessingError as exc:
                logger.warning(
                    "File processing ended with domain error (project_id={} signal={} error={})",
                    project_id,
                    exc.signal.value,
                    str(exc),
                )
                raise
            except Exception as exc:
                logger.exception(
                    "File processing failed (project_id={} error={})",
                    project_id,
                    str(exc),
                )
                raise

        return await idempotency_manager.execute_idempotent_task(
            task_name=PROCESS_PROJECT_FILES_TASK_NAME,
            task_args=task_args,
            operation=_run_processing,
            celery_task_id=IdempotencyManager.extract_celery_task_id(task_instance),
            task_time_limit=IdempotencyManager.resolve_task_time_limit(settings),
        )


@celery_app.task(
    bind=True,
    name=PROCESS_PROJECT_FILES_TASK_NAME,
    autoretry_for=(Exception,),
    dont_autoretry_for=(FileProcessingError,),
    retry_kwargs={"max_retries": 3, "countdown": 30},
)
def process_project_files(
    self: Task,
    project_id: int,
    file_id: str | None = None,
    chunk_size: int = 100,
    overlap_size: int = 20,
    do_reset: bool | int = False,
) -> dict[str, int | str]:
    """
    Celery task that chunks and persists files for a given project.

    Args:
        project_id: Identifier of the target project.
        file_id: Optional single file asset name to process.
        chunk_size: Target character size per chunk.
        overlap_size: Overlap size between consecutive chunks.
        do_reset: Whether to clear existing chunks and vector collection first.

    Returns:
        JSON-serializable summary dictionary stored in the Celery result backend.
    """
    return asyncio.run(
        _process_project_files(
            task_instance=self,
            project_id=project_id,
            file_id=file_id,
            chunk_size=chunk_size,
            overlap_size=overlap_size,
            do_reset=do_reset,
        )
    )
