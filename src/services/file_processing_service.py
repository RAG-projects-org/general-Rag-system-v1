from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from loguru import logger
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.blocks.vectordb_block.vectordb_interface import VectorDBInterface
from src.controllers.process_controller import ProcessController
from src.models.asset_data_base_model import AssetDataBaseModel
from src.models.chunk_data_base_model import ChunkDataBaseModel
from src.models.db_schemas.rag_data_postgres.schemas import Chunks
from src.models.enums.asset_type_enum import AssetTypeEnum
from src.models.enums.response_enum import ResponseSignal
from src.models.project_data_base_model import ProjectDataBaseModel


class FileProcessingError(Exception):
    """Base domain exception raised when project file processing cannot complete."""

    def __init__(self, signal: ResponseSignal, message: str) -> None:
        super().__init__(message)
        self.signal = signal


class FileNotFoundForProcessingError(FileProcessingError):
    """Raised when a specifically requested file asset does not exist."""

    def __init__(self, project_id: int, file_id: str) -> None:
        super().__init__(
            signal=ResponseSignal.FILE_NOT_FOUND,
            message=f"File '{file_id}' not found for project {project_id}.",
        )


class NoFilesToProcessError(FileProcessingError):
    """Raised when a project has no file assets available for processing."""

    def __init__(self, project_id: int) -> None:
        super().__init__(
            signal=ResponseSignal.NO_FILES_TO_PROCESS,
            message=f"No files available to process for project {project_id}.",
        )


class FileChunkingError(FileProcessingError):
    """Raised when chunking a file yields zero chunks."""

    def __init__(self, project_id: int, file_id: str) -> None:
        super().__init__(
            signal=ResponseSignal.PROCESSING_FAILED,
            message=f"File '{file_id}' in project {project_id} produced no chunks.",
        )


@dataclass(frozen=True, slots=True)
class FileProcessingResult:
    """Structured outcome of a project file processing run."""

    signal: str
    project_id: int
    inserted_chunks: int
    files_processed: int
    do_reset: bool

    def to_dict(self) -> dict[str, int | str]:
        """Serialize the processing result to a JSON-compatible dictionary."""
        return {
            "signal": self.signal,
            "project_id": self.project_id,
            "inserted_chunks": self.inserted_chunks,
            "files_processed": self.files_processed,
        }


ProgressCallback = Callable[[dict[str, Any]], None]


class FileProcessingService:
    """
    Framework-agnostic service responsible for loading, chunking, and persisting
    project files.
    """

    def __init__(
        self,
        db_client: async_sessionmaker[AsyncSession],
        vector_db_client: VectorDBInterface | None = None,
        process_controller_factory: Callable[
            [int], ProcessController
        ] = ProcessController,
    ) -> None:
        """
        Initialize the service with its required dependencies.

        Args:
            db_client: Async SQLAlchemy session factory.
            vector_db_client: Optional vector database client (required when
                ``do_reset`` is enabled).
            process_controller_factory: Factory creating a ``ProcessController``
                for a given project ID.
        """
        self._db_client = db_client
        self._vector_db_client = vector_db_client
        self._process_controller_factory = process_controller_factory

    async def process_project_files(
        self,
        project_id: int,
        file_id: str | None = None,
        chunk_size: int = 100,
        overlap_size: int = 20,
        do_reset: bool | int = False,
        on_progress: ProgressCallback | None = None,
    ) -> FileProcessingResult:
        """
        Process one or all files belonging to a project into database chunks.

        Args:
            project_id: Identifier of the target project.
            file_id: Optional single file asset name to process; processes all
                project file assets when ``None``.
            chunk_size: Target character size for each chunk.
            overlap_size: Overlap size between consecutive chunks.
            do_reset: Whether to clear existing project chunks and vector
                collection before processing.
            on_progress: Optional callback invoked with progress metadata.

        Returns:
            ``FileProcessingResult`` summarizing processed files and inserted chunks.

        Raises:
            FileNotFoundForProcessingError: If ``file_id`` does not exist.
            NoFilesToProcessError: If the project has no files to process.
            FileChunkingError: If chunking a loaded file produces no chunks.
            RuntimeError: If ``do_reset`` is enabled without a ``vector_db_client``.
        """
        project_model = await ProjectDataBaseModel.create_instance(
            db_client=self._db_client
        )
        chunk_db_model = await ChunkDataBaseModel.create_instance(
            db_client=self._db_client
        )
        asset_model = await AssetDataBaseModel.create_instance(
            db_client=self._db_client
        )

        project = await project_model.get_project_or_create_one(project_id=project_id)
        project_files = await self._resolve_project_files(
            asset_model=asset_model,
            project_id=project.project_id,
            file_id=file_id,
        )

        if bool(do_reset):
            await self._reset_project_data(
                chunk_db_model=chunk_db_model,
                project_id=project.project_id,
            )

        process_controller = self._process_controller_factory(project.project_id)
        total_files = len(project_files)
        inserted_chunks = 0
        files_processed = 0

        for asset_id, current_file_id in project_files.items():
            file_inserted = await self._process_single_file(
                process_controller=process_controller,
                chunk_db_model=chunk_db_model,
                project_id=project.project_id,
                asset_id=asset_id,
                file_id=current_file_id,
                chunk_size=chunk_size,
                overlap_size=overlap_size,
            )
            if file_inserted is None:
                continue

            inserted_chunks += file_inserted
            files_processed += 1

            if on_progress is not None:
                on_progress(
                    {
                        "project_id": project.project_id,
                        "files_processed": files_processed,
                        "total_files": total_files,
                        "inserted_chunks": inserted_chunks,
                    }
                )

        logger.info(
            "File processing completed (project_id={} files_processed={} inserted_chunks={})",
            project.project_id,
            files_processed,
            inserted_chunks,
        )

        return FileProcessingResult(
            signal=ResponseSignal.PROCESSING_SUCCESS.value,
            project_id=project.project_id,
            inserted_chunks=inserted_chunks,
            files_processed=files_processed,
            do_reset=do_reset,
        )

    async def _resolve_project_files(
        self,
        asset_model: AssetDataBaseModel,
        project_id: int,
        file_id: str | None,
    ) -> dict[int, str]:
        """Resolve asset IDs to file names for either a single file or the full project."""
        if file_id:
            asset_record = await asset_model.get_asset_by_name(
                asset_project_id=project_id, asset_name=file_id
            )
            if asset_record is None:
                logger.warning(
                    "Requested file not found in assets (project_id={} file_id={})",
                    project_id,
                    file_id,
                )
                raise FileNotFoundForProcessingError(
                    project_id=project_id, file_id=file_id
                )
            return {int(asset_record.asset_id): str(asset_record.asset_name)}

        project_assets = await asset_model.get_all_project_assets(
            asset_project_id=project_id, asset_type=AssetTypeEnum.FILE.value
        )
        project_files = {
            int(asset.asset_id): str(asset.asset_name) for asset in project_assets
        }

        if not project_files:
            logger.warning("No files available to process (project_id={})", project_id)
            raise NoFilesToProcessError(project_id=project_id)

        return project_files

    async def _reset_project_data(
        self,
        chunk_db_model: ChunkDataBaseModel,
        project_id: int,
    ) -> None:
        """Delete existing vector collection and database chunks for the project."""
        if self._vector_db_client is None:
            raise RuntimeError(
                "vector_db_client must be provided when do_reset is enabled."
            )

        collection_name = self._build_collection_name(project_id=project_id)
        await self._vector_db_client.delete_collection(collection_name=collection_name)
        deleted_count = await chunk_db_model.delete_chunks_by_project_id(project_id)
        logger.info(
            "Reset project chunks and vector collection (project_id={} collection={} deleted_chunks={})",
            project_id,
            collection_name,
            deleted_count,
        )

    def _build_collection_name(self, project_id: int) -> str:
        """Build the vector collection name matching NLPController conventions."""
        return (
            f"collection_{self._vector_db_client.default_vector_size}_{project_id}"
        ).strip()

    async def _process_single_file(
        self,
        process_controller: ProcessController,
        chunk_db_model: ChunkDataBaseModel,
        project_id: int,
        asset_id: int,
        file_id: str,
        chunk_size: int,
        overlap_size: int,
    ) -> int | None:
        """Load, split, and persist chunks for a single project file."""
        file_content = process_controller.get_file_content(file_id=file_id)
        if file_content is None:
            logger.error(
                "File content not found or could not be loaded (project_id={} file_id={})",
                project_id,
                file_id,
            )
            return None

        file_chunks = process_controller.process_file_content(
            file_content=file_content,
            file_id=file_id,
            chunk_size=chunk_size,
            overlap_size=overlap_size,
        )
        if not file_chunks:
            logger.error(
                "File chunking produced no chunks (project_id={} file_id={})",
                project_id,
                file_id,
            )
            raise FileChunkingError(project_id=project_id, file_id=file_id)

        chunk_records = [
            Chunks(
                chunk_text=chunk.page_content,
                chunk_metadata=chunk.metadata,
                chunk_order=index + 1,
                chunk_project_id=project_id,
                chunk_asset_id=asset_id,
            )
            for index, chunk in enumerate(file_chunks)
        ]

        inserted = await chunk_db_model.insert_many_chunks(chunk_records)
        logger.info(
            "Processed file into chunks (project_id={} file_id={} chunks_inserted={})",
            project_id,
            file_id,
            inserted,
        )
        return inserted
