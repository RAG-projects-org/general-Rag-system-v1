from celery import chain
from loguru import logger

from src.tasks.data_indexing import index_documents_to_vector_db
from src.tasks.file_processing import process_project_files


def process_and_push_to_vector_db_workflow(
    project_id: int,
    file_id: str | None = None,
    do_reset: bool = False,
    chunk_size: int = 1000,
    overlap_size: int = 200,
) -> dict[str, str | list[str]]:
    """
    Dispatch a Celery chain that processes project files and indexes them into the vector DB.

    Args:
        project_id: Identifier of the target project.
        file_id: Optional single file asset name to process.
        do_reset: Whether to clear existing chunks and recreate the vector collection first.
        chunk_size: Target character size per chunk.
        overlap_size: Overlap size between consecutive chunks.

    Returns:
        A dictionary containing the workflow signal, workflow task ID, and task names.
    """
    logger.info(
        "Dispatching process and push to vector DB workflow (project_id={} file_id={} do_reset={} chunk_size={} overlap_size={})",
        project_id,
        file_id,
        do_reset,
        chunk_size,
        overlap_size,
    )
    workflow = chain(
        process_project_files.s(
            project_id=project_id,
            file_id=file_id,
            chunk_size=chunk_size,
            overlap_size=overlap_size,
            do_reset=do_reset,
        ),
        index_documents_to_vector_db.si(
            project_id=project_id,
            do_reset=do_reset,
        ),
    )
    result = workflow.apply_async()

    return {
        "signal": "WORKFLOW_STARTED",
        "workflow_id": result.id,
        "tasks": ["process_project_files", "index_documents_to_vector_db"],
    }
