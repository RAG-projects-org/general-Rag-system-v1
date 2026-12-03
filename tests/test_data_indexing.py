import unittest
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from celery.exceptions import Ignore

from src.core.resources import AppResources, create_app_resources
from src.models.enums.response_enum import ResponseSignal
from src.services.data_indexing_service import (
    DataIndexingResult,
    DataIndexingService,
    ProjectNotFoundForIndexingError,
    VectorIndexingBatchError,
)
from src.tasks.data_indexing import _index_documents_to_vector_db


class TestDataIndexingService(unittest.IsolatedAsyncioTestCase):
    """Unit tests for DataIndexingService business logic."""

    async def test_index_project_chunks_paginates_and_reports_progress(self) -> None:
        # Arrange
        db_client = MagicMock()
        vector_db_client = MagicMock()
        vector_db_client.create_collection = AsyncMock()

        embedding_client = MagicMock()
        embedding_client.embedding_size = 768

        project = SimpleNamespace(project_id=12)
        project_model = MagicMock()
        project_model.get_project_or_create_one = AsyncMock(return_value=project)

        page_1 = [SimpleNamespace(chunk_id=1), SimpleNamespace(chunk_id=2)]
        page_2 = [SimpleNamespace(chunk_id=3)]

        chunk_model = MagicMock()
        chunk_model.get_total_project_chunks_count = AsyncMock(return_value=3)
        chunk_model.get_project_chunks = AsyncMock(side_effect=[page_1, page_2, []])

        fake_controller = MagicMock()
        fake_controller.create_collection_name.return_value = "collection_768_12"
        fake_controller.index_into_vector_db = AsyncMock(side_effect=[2, 1])

        progress_updates: list[dict] = []

        service = DataIndexingService(
            db_client=db_client,
            vector_db_client=vector_db_client,
            embedding_client=embedding_client,
            nlp_controller_factory=lambda _vdb, _emb: fake_controller,
        )

        # Act
        with (
            patch(
                "src.services.data_indexing_service.ProjectDataBaseModel.create_instance",
                new=AsyncMock(return_value=project_model),
            ),
            patch(
                "src.services.data_indexing_service.ChunkDataBaseModel.create_instance",
                new=AsyncMock(return_value=chunk_model),
            ),
        ):
            result = await service.index_project_chunks(
                project_id=12,
                do_reset=True,
                batch_size=2,
                on_progress=progress_updates.append,
            )

        # Assert
        self.assertEqual(result.signal, ResponseSignal.INDEXING_SUCCESS.value)
        self.assertEqual(result.project_id, 12)
        self.assertEqual(result.collection_name, "collection_768_12")
        self.assertEqual(result.inserted_chunks_count, 3)
        vector_db_client.create_collection.assert_awaited_once_with(
            collection_name="collection_768_12",
            embedding_size=768,
            do_reset=True,
        )
        self.assertEqual(len(progress_updates), 2)
        self.assertEqual(progress_updates[-1]["indexed_chunks"], 3)
        self.assertEqual(progress_updates[-1]["total_chunks"], 3)

    async def test_raises_when_project_not_found(self) -> None:
        # Arrange
        project_model = MagicMock()
        project_model.get_project_or_create_one = AsyncMock(return_value=None)
        chunk_model = MagicMock()

        service = DataIndexingService(
            db_client=MagicMock(),
            vector_db_client=MagicMock(),
            embedding_client=MagicMock(),
        )

        # Act & Assert
        with (
            patch(
                "src.services.data_indexing_service.ProjectDataBaseModel.create_instance",
                new=AsyncMock(return_value=project_model),
            ),
            patch(
                "src.services.data_indexing_service.ChunkDataBaseModel.create_instance",
                new=AsyncMock(return_value=chunk_model),
            ),
        ):
            with self.assertRaises(ProjectNotFoundForIndexingError) as ctx:
                await service.index_project_chunks(project_id=99)

        self.assertEqual(ctx.exception.signal, ResponseSignal.PROJECT_NOT_FOUND)

    async def test_raises_when_batch_indexing_returns_zero(self) -> None:
        # Arrange
        vector_db_client = MagicMock()
        vector_db_client.create_collection = AsyncMock()
        embedding_client = MagicMock(embedding_size=768)

        project_model = MagicMock()
        project_model.get_project_or_create_one = AsyncMock(
            return_value=SimpleNamespace(project_id=5)
        )
        chunk_model = MagicMock()
        chunk_model.get_total_project_chunks_count = AsyncMock(return_value=1)
        chunk_model.get_project_chunks = AsyncMock(
            return_value=[SimpleNamespace(chunk_id=1)]
        )

        fake_controller = MagicMock()
        fake_controller.create_collection_name.return_value = "collection_768_5"
        fake_controller.index_into_vector_db = AsyncMock(return_value=0)

        service = DataIndexingService(
            db_client=MagicMock(),
            vector_db_client=vector_db_client,
            embedding_client=embedding_client,
            nlp_controller_factory=lambda _vdb, _emb: fake_controller,
        )

        # Act & Assert
        with (
            patch(
                "src.services.data_indexing_service.ProjectDataBaseModel.create_instance",
                new=AsyncMock(return_value=project_model),
            ),
            patch(
                "src.services.data_indexing_service.ChunkDataBaseModel.create_instance",
                new=AsyncMock(return_value=chunk_model),
            ),
        ):
            with self.assertRaises(VectorIndexingBatchError) as ctx:
                await service.index_project_chunks(project_id=5)

        self.assertEqual(ctx.exception.signal, ResponseSignal.INDEXING_FAILED)


class TestResourcesGranularFlagsAndIndexingTask(unittest.IsolatedAsyncioTestCase):
    """Unit tests for granular resource initialization, cleanup, and Celery task adapter."""

    async def test_create_app_resources_initializes_embedding_only_and_always_disposes(
        self,
    ) -> None:
        # Arrange
        fake_settings = SimpleNamespace(
            POSTGRES_USERNAME="u",
            POSTGRES_PASSWORD="p",
            POSTGRES_HOST="localhost",
            POSTGRES_PORT="5432",
            POSTGRES_MAIN_DB="rag",
            EMBEDDING_PROVIDER="openai",
            EMBEDDING_MODEL_ID="text-embedding-3-small",
            EMBEDDING_MODEL_SIZE=1536,
            VECTOR_DB_PROVIDER="pgvector",
        )
        fake_engine = MagicMock()
        fake_engine.dispose = AsyncMock()
        fake_connect_cm = MagicMock()
        fake_connect_cm.__aenter__ = AsyncMock(return_value=MagicMock())
        fake_connect_cm.__aexit__ = AsyncMock(return_value=False)
        fake_engine.connect.return_value = fake_connect_cm

        fake_vector_db = MagicMock()
        fake_vector_db.disconnect = AsyncMock(side_effect=RuntimeError("disconnect fail"))
        fake_embedding = MagicMock()

        # Act & Assert
        with (
            patch("src.core.resources.create_async_engine", return_value=fake_engine),
            patch(
                "src.core.resources._create_embedding_client",
                return_value=fake_embedding,
            ) as emb_mock,
            patch("src.core.resources._create_generation_client") as gen_mock,
            patch(
                "src.core.resources._create_vector_db_client",
                new=AsyncMock(return_value=fake_vector_db),
            ),
        ):
            with self.assertRaises(RuntimeError):
                async with create_app_resources(
                    fake_settings,
                    use_null_pool=True,
                    include_vector_db=True,
                    include_generation=False,
                    include_embedding=True,
                    include_templates=False,
                ) as resources:
                    self.assertIsNone(resources.generation_client)
                    self.assertIs(resources.embedding_client, fake_embedding)
                    self.assertIs(resources.vector_db_client, fake_vector_db)
                    self.assertIsNone(resources.template_parser)

        emb_mock.assert_called_once()
        gen_mock.assert_not_called()
        fake_engine.dispose.assert_awaited_once()

    async def test_celery_indexing_task_returns_result_dict(self) -> None:
        # Arrange
        task_instance = MagicMock()
        fake_resources = AppResources(
            postgres_async_engine=MagicMock(),
            db_client=MagicMock(),
            vector_db_client=MagicMock(),
            embedding_client=MagicMock(),
        )

        @asynccontextmanager
        async def fake_resources_cm(*_args, **_kwargs):
            yield fake_resources

        expected_result = DataIndexingResult(
            signal=ResponseSignal.INDEXING_SUCCESS.value,
            project_id=7,
            collection_name="collection_768_7",
            inserted_chunks_count=15,
        )

        async def _execute_passthrough(**kwargs):
            return await kwargs["operation"]()

        mock_idempotency_manager = MagicMock()
        mock_idempotency_manager.execute_idempotent_task = AsyncMock(
            side_effect=_execute_passthrough
        )

        # Act
        with (
            patch("src.tasks.data_indexing.get_settings", return_value=MagicMock()),
            patch(
                "src.tasks.data_indexing.create_app_resources",
                side_effect=fake_resources_cm,
            ),
            patch(
                "src.tasks.data_indexing.IdempotencyManager",
                return_value=mock_idempotency_manager,
            ),
            patch(
                "src.tasks.data_indexing.DataIndexingService.index_project_chunks",
                new=AsyncMock(return_value=expected_result),
            ),
        ):
            output = await _index_documents_to_vector_db(
                task_instance=task_instance,
                project_id=7,
                do_reset=True,
            )

        # Assert
        self.assertEqual(output, expected_result.to_dict())
        task_instance.update_state.assert_called_once()

    async def test_celery_indexing_task_handles_project_not_found_without_retry(
        self,
    ) -> None:
        # Arrange
        task_instance = MagicMock()
        fake_resources = AppResources(
            postgres_async_engine=MagicMock(),
            db_client=MagicMock(),
            vector_db_client=MagicMock(),
            embedding_client=MagicMock(),
        )

        @asynccontextmanager
        async def fake_resources_cm(*_args, **_kwargs):
            yield fake_resources

        # Act & Assert
        with (
            patch("src.tasks.data_indexing.get_settings", return_value=MagicMock()),
            patch(
                "src.tasks.data_indexing.create_app_resources",
                side_effect=fake_resources_cm,
            ),
            patch(
                "src.tasks.data_indexing.DataIndexingService.index_project_chunks",
                new=AsyncMock(side_effect=ProjectNotFoundForIndexingError(project_id=8)),
            ),
        ):
            with self.assertRaises(Ignore):
                await _index_documents_to_vector_db(
                    task_instance=task_instance,
                    project_id=8,
                    do_reset=False,
                )

        task_instance.update_state.assert_any_call(
            state="FAILURE",
            meta={
                "signal": ResponseSignal.PROJECT_NOT_FOUND.value,
                "project_id": 8,
                "error": "Project 8 was not found for vector indexing.",
            },
        )

    async def test_celery_indexing_task_propagates_batch_error_for_autoretry(
        self,
    ) -> None:
        # Arrange
        task_instance = MagicMock()
        fake_resources = AppResources(
            postgres_async_engine=MagicMock(),
            db_client=MagicMock(),
            vector_db_client=MagicMock(),
            embedding_client=MagicMock(),
        )

        @asynccontextmanager
        async def fake_resources_cm(*_args, **_kwargs):
            yield fake_resources

        # Act & Assert
        with (
            patch("src.tasks.data_indexing.get_settings", return_value=MagicMock()),
            patch(
                "src.tasks.data_indexing.create_app_resources",
                side_effect=fake_resources_cm,
            ),
            patch(
                "src.tasks.data_indexing.DataIndexingService.index_project_chunks",
                new=AsyncMock(
                    side_effect=VectorIndexingBatchError(project_id=9, page_no=2)
                ),
            ),
        ):
            with self.assertRaises(VectorIndexingBatchError):
                await _index_documents_to_vector_db(
                    task_instance=task_instance,
                    project_id=9,
                    do_reset=False,
                )

        task_instance.update_state.assert_any_call(
            state="FAILURE",
            meta={
                "project_id": 9,
                "error": "Failed to index chunk batch on page 2 for project 9.",
            },
        )


if __name__ == "__main__":
    unittest.main()
