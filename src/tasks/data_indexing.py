import asyncio
from typing import Any

from celery import Task
from celery.exceptions import Ignore
from loguru import logger

from celery_app import celery_app
from src.core.resources import create_app_resources
from src.helpers.config import get_settings
from src.services.data_indexing_service import (
    DataIndexingService,
    ProjectNotFoundForIndexingError,
)


async def _index_documents_to_vector_db(
    task_instance: Task,
    project_id: int,
    do_reset: bool = False,
) -> dict[str, int | str]:
    """
    Async implementation executed inside the Celery task event loop.

    Opens an isolated per-task resource context with ``NullPool`` and only the
    dependencies required for indexing (PostgreSQL, vector DB, and embedding client).
    """
    settings = get_settings()

    def _report_progress(meta: dict[str, Any]) -> None:
        task_instance.update_state(state="PROGRESS", meta=meta)

    def _report_failure(meta: dict[str, Any]) -> None:
        task_instance.update_state(state="FAILURE", meta=meta)

    _report_progress(
        {
            "project_id": project_id,
            "status": "Starting data indexing",
        }
    )

    async with create_app_resources(
        settings,
        use_null_pool=True,
        include_vector_db=True,
        include_generation=False,
        include_embedding=True,
        include_templates=False,
    ) as resources:
        if resources.vector_db_client is None or resources.embedding_client is None:
            raise RuntimeError(
                "Vector DB and embedding clients must be initialized for data indexing."
            )

        service = DataIndexingService(
            db_client=resources.db_client,
            vector_db_client=resources.vector_db_client,
            embedding_client=resources.embedding_client,
        )
        try:
            result = await service.index_project_chunks(
                project_id=project_id,
                do_reset=do_reset,
                on_progress=_report_progress,
            )
            return result.to_dict()
        except ProjectNotFoundForIndexingError as exc:
            logger.warning(
                "Data indexing ended with non-retryable domain error (project_id={} signal={} error={})",
                project_id,
                exc.signal.value,
                str(exc),
            )
            _report_failure(
                {
                    "signal": exc.signal.value,
                    "project_id": project_id,
                    "error": str(exc),
                }
            )
            raise Ignore() from exc
        except Exception as exc:
            logger.exception(
                "Data indexing failed (project_id={} error={})",
                project_id,
                str(exc),
            )
            _report_failure(
                {
                    "project_id": project_id,
                    "error": str(exc),
                }
            )
            raise


@celery_app.task(
    bind=True,
    name="src.tasks.data_indexing.index_documents_to_vector_db",
    autoretry_for=(Exception,),
    retry_kwargs={"max_retries": 3, "countdown": 30},
)
def index_documents_to_vector_db(
    self: Task,
    project_id: int,
    do_reset: bool = False,
) -> dict[str, int | str]:
    """
    Celery task that embeds and indexes all chunks for a project into the vector DB.

    Args:
        project_id: Identifier of the target project.
        do_reset: Whether to recreate the vector collection before indexing.

    Returns:
        JSON-serializable summary dictionary stored in the Celery result backend.
    """
    return asyncio.run(
        _index_documents_to_vector_db(
            task_instance=self,
            project_id=project_id,
            do_reset=do_reset,
        )
    )
