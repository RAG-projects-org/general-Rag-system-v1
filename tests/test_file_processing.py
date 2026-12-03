import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from celery.exceptions import Ignore

from src.core.resources import AppResources, create_app_resources
from src.models.enums.response_enum import ResponseSignal
from src.services.file_processing_service import (
    FileChunkingError,
    FileNotFoundForProcessingError,
    FileProcessingService,
    NoFilesToProcessError,
)
from src.tasks.file_processing import _process_project_files


class TestFileProcessingService(unittest.IsolatedAsyncioTestCase):
    """Unit tests for FileProcessingService business logic."""

    async def test_process_single_file_success(self) -> None:
        # Arrange
        db_client = MagicMock()
        vector_db_client = MagicMock()
        vector_db_client.default_vector_size = 768
        vector_db_client.delete_collection = AsyncMock()

        project_model = MagicMock()
        project_model.get_project_or_create_one = AsyncMock(
            return_value=SimpleNamespace(project_id=42)
        )

        asset_model = MagicMock()
        asset_model.get_asset_by_name = AsyncMock(
            return_value=SimpleNamespace(asset_id=7, asset_name="doc.txt")
        )

        chunk_model = MagicMock()
        chunk_model.insert_many_chunks = AsyncMock(return_value=2)
        chunk_model.delete_chunks_by_project_id = AsyncMock(return_value=5)

        fake_controller = MagicMock()
        fake_controller.get_file_content.return_value = [
            SimpleNamespace(page_content="hello world", metadata={"source": "doc.txt"})
        ]
        fake_controller.process_file_content.return_value = [
            SimpleNamespace(page_content="chunk 1", metadata={}),
            SimpleNamespace(page_content="chunk 2", metadata={}),
        ]

        progress_updates: list[dict] = []

        service = FileProcessingService(
            db_client=db_client,
            vector_db_client=vector_db_client,
            process_controller_factory=lambda _project_id: fake_controller,
        )

        # Act
        with (
            patch(
                "src.services.file_processing_service.ProjectDataBaseModel.create_instance",
                new=AsyncMock(return_value=project_model),
            ),
            patch(
                "src.services.file_processing_service.AssetDataBaseModel.create_instance",
                new=AsyncMock(return_value=asset_model),
            ),
            patch(
                "src.services.file_processing_service.ChunkDataBaseModel.create_instance",
                new=AsyncMock(return_value=chunk_model),
            ),
        ):
            result = await service.process_project_files(
                project_id=42,
                file_id="doc.txt",
                chunk_size=100,
                overlap_size=20,
                do_reset=True,
                on_progress=progress_updates.append,
            )

        # Assert
        self.assertEqual(result.signal, ResponseSignal.PROCESSING_SUCCESS.value)
        self.assertEqual(result.project_id, 42)
        self.assertEqual(result.inserted_chunks, 2)
        self.assertEqual(result.files_processed, 1)
        vector_db_client.delete_collection.assert_awaited_once_with(
            collection_name="collection_768_42"
        )
        chunk_model.delete_chunks_by_project_id.assert_awaited_once_with(42)
        chunk_model.insert_many_chunks.assert_awaited_once()
        self.assertEqual(len(progress_updates), 1)
        self.assertEqual(progress_updates[0]["files_processed"], 1)

    async def test_raises_when_requested_file_not_found(self) -> None:
        # Arrange
        project_model = MagicMock()
        project_model.get_project_or_create_one = AsyncMock(
            return_value=SimpleNamespace(project_id=1)
        )
        asset_model = MagicMock()
        asset_model.get_asset_by_name = AsyncMock(return_value=None)
        chunk_model = MagicMock()

        service = FileProcessingService(db_client=MagicMock())

        # Act & Assert
        with (
            patch(
                "src.services.file_processing_service.ProjectDataBaseModel.create_instance",
                new=AsyncMock(return_value=project_model),
            ),
            patch(
                "src.services.file_processing_service.AssetDataBaseModel.create_instance",
                new=AsyncMock(return_value=asset_model),
            ),
            patch(
                "src.services.file_processing_service.ChunkDataBaseModel.create_instance",
                new=AsyncMock(return_value=chunk_model),
            ),
        ):
            with self.assertRaises(FileNotFoundForProcessingError) as ctx:
                await service.process_project_files(project_id=1, file_id="missing.pdf")

        self.assertEqual(ctx.exception.signal, ResponseSignal.FILE_NOT_FOUND)

    async def test_raises_when_project_has_no_files(self) -> None:
        # Arrange
        project_model = MagicMock()
        project_model.get_project_or_create_one = AsyncMock(
            return_value=SimpleNamespace(project_id=2)
        )
        asset_model = MagicMock()
        asset_model.get_all_project_assets = AsyncMock(return_value=[])
        chunk_model = MagicMock()

        service = FileProcessingService(db_client=MagicMock())

        # Act & Assert
        with (
            patch(
                "src.services.file_processing_service.ProjectDataBaseModel.create_instance",
                new=AsyncMock(return_value=project_model),
            ),
            patch(
                "src.services.file_processing_service.AssetDataBaseModel.create_instance",
                new=AsyncMock(return_value=asset_model),
            ),
            patch(
                "src.services.file_processing_service.ChunkDataBaseModel.create_instance",
                new=AsyncMock(return_value=chunk_model),
            ),
        ):
            with self.assertRaises(NoFilesToProcessError) as ctx:
                await service.process_project_files(project_id=2)

        self.assertEqual(ctx.exception.signal, ResponseSignal.NO_FILES_TO_PROCESS)

    async def test_raises_when_chunking_returns_empty(self) -> None:
        # Arrange
        project_model = MagicMock()
        project_model.get_project_or_create_one = AsyncMock(
            return_value=SimpleNamespace(project_id=3)
        )
        asset_model = MagicMock()
        asset_model.get_asset_by_name = AsyncMock(
            return_value=SimpleNamespace(asset_id=9, asset_name="empty.txt")
        )
        chunk_model = MagicMock()

        fake_controller = MagicMock()
        fake_controller.get_file_content.return_value = [
            SimpleNamespace(page_content="", metadata={})
        ]
        fake_controller.process_file_content.return_value = []

        service = FileProcessingService(
            db_client=MagicMock(),
            process_controller_factory=lambda _project_id: fake_controller,
        )

        # Act & Assert
        with (
            patch(
                "src.services.file_processing_service.ProjectDataBaseModel.create_instance",
                new=AsyncMock(return_value=project_model),
            ),
            patch(
                "src.services.file_processing_service.AssetDataBaseModel.create_instance",
                new=AsyncMock(return_value=asset_model),
            ),
            patch(
                "src.services.file_processing_service.ChunkDataBaseModel.create_instance",
                new=AsyncMock(return_value=chunk_model),
            ),
        ):
            with self.assertRaises(FileChunkingError) as ctx:
                await service.process_project_files(project_id=3, file_id="empty.txt")

        self.assertEqual(ctx.exception.signal, ResponseSignal.PROCESSING_FAILED)


class TestAppResourcesAndCeleryTask(unittest.IsolatedAsyncioTestCase):
    """Unit tests for resource lifecycle and Celery task adapter."""

    async def test_create_app_resources_uses_null_pool_and_disposes_on_exit(self) -> None:
        # Arrange
        fake_settings = SimpleNamespace(
            POSTGRES_USERNAME="u",
            POSTGRES_PASSWORD="p",
            POSTGRES_HOST="localhost",
            POSTGRES_PORT="5432",
            POSTGRES_MAIN_DB="rag",
        )
        fake_engine = MagicMock()
        fake_engine.dispose = AsyncMock()
        fake_connect_cm = MagicMock()
        fake_connect_cm.__aenter__ = AsyncMock(return_value=MagicMock())
        fake_connect_cm.__aexit__ = AsyncMock(return_value=False)
        fake_engine.connect.return_value = fake_connect_cm

        # Act
        with patch(
            "src.core.resources.create_async_engine", return_value=fake_engine
        ) as create_engine_mock:
            async with create_app_resources(
                fake_settings,
                use_null_pool=True,
                include_vector_db=False,
                include_llm=False,
                include_templates=False,
            ) as resources:
                self.assertIsInstance(resources, AppResources)
                self.assertIsNone(resources.vector_db_client)
                self.assertIsNone(resources.generation_client)
                self.assertIsNone(resources.embedding_client)
                self.assertIsNone(resources.template_parser)

        # Assert
        _, kwargs = create_engine_mock.call_args
        self.assertIn("poolclass", kwargs)
        fake_engine.dispose.assert_awaited_once()

    async def test_celery_task_returns_structured_domain_error(self) -> None:
        # Arrange
        task_instance = MagicMock()
        fake_resources = AppResources(
            postgres_async_engine=MagicMock(),
            db_client=MagicMock(),
            vector_db_client=None,
        )

        @asynccontextmanager
        async def fake_resources_cm(*_args, **_kwargs):
            yield fake_resources

        # Act & Assert
        with (
            patch("src.tasks.file_processing.get_settings", return_value=MagicMock()),
            patch(
                "src.tasks.file_processing.create_app_resources",
                side_effect=fake_resources_cm,
            ),
            patch(
                "src.tasks.file_processing.FileProcessingService.process_project_files",
                new=AsyncMock(side_effect=NoFilesToProcessError(project_id=10)),
            ),
        ):
            with self.assertRaises(Ignore):
                await _process_project_files(
                    task_instance=task_instance,
                    project_id=10,
                    do_reset=False,
                )

        task_instance.update_state.assert_any_call(
            state="FAILURE",
            meta={
                "signal": ResponseSignal.NO_FILES_TO_PROCESS.value,
                "project_id": 10,
                "error": "No files available to process for project 10.",
            },
        )


if __name__ == "__main__":
    unittest.main()
