from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.blocks.llm_block.llm_interface import LLMInterface
from src.blocks.vectordb_block.vectordb_interface import VectorDBInterface
from src.controllers.nlp_controller import NLPController
from src.models.chunk_data_base_model import ChunkDataBaseModel
from src.models.db_schemas.rag_data_postgres.schemas import Projects
from src.models.enums.response_enum import ResponseSignal
from src.models.project_data_base_model import ProjectDataBaseModel

DEFAULT_INDEXING_BATCH_SIZE = 50


class DataIndexingError(Exception):
    """Base domain exception raised when vector database indexing fails."""

    def __init__(self, signal: ResponseSignal, message: str) -> None:
        super().__init__(message)
        self.signal = signal


class ProjectNotFoundForIndexingError(DataIndexingError):
    """Raised when the target project cannot be retrieved for indexing."""

    def __init__(self, project_id: int) -> None:
        super().__init__(
            signal=ResponseSignal.PROJECT_NOT_FOUND,
            message=f"Project {project_id} was not found for vector indexing.",
        )


class VectorIndexingBatchError(DataIndexingError):
    """Raised when embedding or persisting a batch of chunks into the vector DB fails."""

    def __init__(self, project_id: int, page_no: int) -> None:
        super().__init__(
            signal=ResponseSignal.INDEXING_FAILED,
            message=(
                f"Failed to index chunk batch on page {page_no} "
                f"for project {project_id}."
            ),
        )


@dataclass(frozen=True, slots=True)
class DataIndexingResult:
    """Structured outcome of a project vector indexing run."""

    signal: str
    project_id: int
    collection_name: str
    inserted_chunks_count: int

    def to_dict(self) -> dict[str, int | str]:
        """Serialize the indexing result to a JSON-compatible dictionary."""
        return {
            "signal": self.signal,
            "project_id": self.project_id,
            "collection_name": self.collection_name,
            "inserted_chunks_count": self.inserted_chunks_count,
        }


ProgressCallback = Callable[[dict[str, Any]], None]
NLPControllerFactory = Callable[[VectorDBInterface, LLMInterface], NLPController]


def _default_nlp_controller_factory(
    vector_db_client: VectorDBInterface,
    embedding_client: LLMInterface,
) -> NLPController:
    """Build an NLPController configured only with the clients needed for indexing."""
    return NLPController(
        vector_db_client=vector_db_client,
        generation_client=None,
        embedding_client=embedding_client,
        template_parser=None,
    )


class DataIndexingService:
    """
    Framework-agnostic service responsible for embedding project chunks and
    indexing them into the configured vector database.
    """

    def __init__(
        self,
        db_client: async_sessionmaker[AsyncSession],
        vector_db_client: VectorDBInterface,
        embedding_client: LLMInterface,
        nlp_controller_factory: NLPControllerFactory = _default_nlp_controller_factory,
    ) -> None:
        """
        Initialize the service with its required dependencies.

        Args:
            db_client: Async SQLAlchemy session factory.
            vector_db_client: Connected vector database client.
            embedding_client: Configured embedding LLM client.
            nlp_controller_factory: Factory building an ``NLPController`` for
                embedding and vector DB operations.
        """
        self._db_client = db_client
        self._vector_db_client = vector_db_client
        self._embedding_client = embedding_client
        self._nlp_controller_factory = nlp_controller_factory

    async def index_project_chunks(
        self,
        project_id: int,
        do_reset: bool = False,
        batch_size: int = DEFAULT_INDEXING_BATCH_SIZE,
        on_progress: ProgressCallback | None = None,
    ) -> DataIndexingResult:
        """
        Embed and push all stored chunks for a project into the vector database.

        Args:
            project_id: Identifier of the target project.
            do_reset: Whether to recreate the vector collection before indexing.
            batch_size: Number of chunks fetched and indexed per batch.
            on_progress: Optional callback invoked after each indexed batch.

        Returns:
            ``DataIndexingResult`` summarizing the indexed collection and count.

        Raises:
            ProjectNotFoundForIndexingError: If the project cannot be retrieved.
            VectorIndexingBatchError: If a chunk batch fails to embed or insert.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        project_model = await ProjectDataBaseModel.create_instance(
            db_client=self._db_client
        )
        chunk_model = await ChunkDataBaseModel.create_instance(
            db_client=self._db_client
        )

        project = await project_model.get_project_or_create_one(project_id=project_id)
        if not project:
            logger.warning("Project not found for indexing (project_id={})", project_id)
            raise ProjectNotFoundForIndexingError(project_id=project_id)

        nlp_controller = self._nlp_controller_factory(
            self._vector_db_client,
            self._embedding_client,
        )

        collection_name = await self._prepare_collection(
            nlp_controller=nlp_controller,
            project_id=project.project_id,
            do_reset=do_reset,
        )

        total_chunks = (
            await chunk_model.get_total_project_chunks_count(
                project_id=project.project_id
            )
            or 0
        )
        logger.info(
            "Starting vector indexing batches (project_id={} collection={} total_chunks={})",
            project.project_id,
            collection_name,
            total_chunks,
        )

        inserted_chunks_count = await self._index_batches(
            project=project,
            chunk_model=chunk_model,
            nlp_controller=nlp_controller,
            collection_name=collection_name,
            total_chunks=total_chunks,
            batch_size=batch_size,
            on_progress=on_progress,
        )

        logger.info(
            "Project indexing completed (project_id={} collection={} inserted_chunks_count={})",
            project.project_id,
            collection_name,
            inserted_chunks_count,
        )

        return DataIndexingResult(
            signal=ResponseSignal.INDEXING_SUCCESS.value,
            project_id=project.project_id,
            collection_name=collection_name,
            inserted_chunks_count=inserted_chunks_count,
        )

    async def _prepare_collection(
        self,
        nlp_controller: NLPController,
        project_id: int,
        do_reset: bool,
    ) -> str:
        """Resolve the project collection name and ensure the collection exists."""
        collection_name = nlp_controller.create_collection_name(project_id=project_id)
        await self._vector_db_client.create_collection(
            collection_name=collection_name,
            embedding_size=self._embedding_client.embedding_size,
            do_reset=bool(do_reset),
        )
        return collection_name

    async def _index_batches(
        self,
        project: Projects,
        chunk_model: ChunkDataBaseModel,
        nlp_controller: NLPController,
        collection_name: str,
        total_chunks: int,
        batch_size: int,
        on_progress: ProgressCallback | None,
    ) -> int:
        """Paginate through project chunks and index each batch into the vector DB."""
        page_no = 1
        inserted_chunks_count = 0

        while True:
            page_chunks = await chunk_model.get_project_chunks(
                project_id=project.project_id,
                page_no=page_no,
                page_size=batch_size,
            )
            if not page_chunks:
                break

            inserted = await nlp_controller.index_into_vector_db(
                project=project,
                chunks=page_chunks,
            )
            if not inserted:
                logger.error(
                    "Failed to index chunk batch (project_id={} page_no={} batch_size={})",
                    project.project_id,
                    page_no,
                    len(page_chunks),
                )
                raise VectorIndexingBatchError(
                    project_id=project.project_id,
                    page_no=page_no,
                )

            inserted_chunks_count += inserted
            logger.debug(
                "Indexed chunk batch (project_id={} page_no={} inserted={})",
                project.project_id,
                page_no,
                inserted,
            )

            if on_progress is not None:
                on_progress(
                    {
                        "project_id": project.project_id,
                        "collection_name": collection_name,
                        "page_no": page_no,
                        "indexed_chunks": inserted_chunks_count,
                        "total_chunks": total_chunks,
                    }
                )

            page_no += 1

        return inserted_chunks_count
