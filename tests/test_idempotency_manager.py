from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
import uuid

from celery.schedules import crontab

from celery_app import celery_app
from src.core.resources import AppResources
from src.helpers.idempotency_manager import (
    DEFAULT_TASK_RETENTION_SECONDS,
    IdempotencyManager,
    TaskExecutionNotFoundError,
    TaskExecutionStatus,
)
from src.models.db_schemas.rag_data_postgres.schemas import TaskExecution
from src.services.data_indexing_service import DataIndexingResult
from src.services.file_processing_service import FileProcessingResult
from src.tasks.data_indexing import (
    INDEX_DOCUMENTS_TASK_NAME,
    _index_documents_to_vector_db,
)
from src.tasks.file_processing import (
    PROCESS_PROJECT_FILES_TASK_NAME,
    _process_project_files,
)
from src.tasks.maintenance import (
    CLEAN_CELERY_EXECUTIONS_TASK_NAME,
    _clean_celery_executions_table,
)


def _make_mock_session_factory(execute_return_value: object = None):
    """Build an async session factory returning an AsyncMock session context manager."""
    session = AsyncMock()
    session.add = MagicMock()
    query_result = MagicMock()
    query_result.scalar_one_or_none.return_value = execute_return_value
    session.execute = AsyncMock(return_value=query_result)

    ctx = AsyncMock()
    ctx.__aenter__.return_value = session
    ctx.__aexit__.return_value = None

    factory = MagicMock(return_value=ctx)
    return factory, session


class TestIdempotencyManager(unittest.IsolatedAsyncioTestCase):
    """Unit tests for IdempotencyManager."""

    def test_create_args_hash_is_deterministic_across_key_order(self) -> None:
        # Arrange
        factory, _ = _make_mock_session_factory()
        manager = IdempotencyManager(db_client=factory, db_engine=None)

        # Act
        hash_a = manager.create_args_hash("process_files", {"project_id": 1, "do_reset": False})
        hash_b = manager.create_args_hash("process_files", {"do_reset": False, "project_id": 1})
        hash_other_task = manager.create_args_hash("index_files", {"project_id": 1, "do_reset": False})

        # Assert
        self.assertEqual(hash_a, hash_b)
        self.assertEqual(len(hash_a), 64)
        self.assertNotEqual(hash_a, hash_other_task)

    async def test_create_task_record_inserts_new_record(self) -> None:
        # Arrange
        factory, session = _make_mock_session_factory(execute_return_value=None)
        manager = IdempotencyManager(db_client=factory, db_engine=None)
        task_uuid = str(uuid.uuid4())
        task_args = {"project_id": 7}

        # Act
        record = await manager.create_task_record(
            task_name="src.tasks.data_indexing.index_documents_to_vector_db",
            task_args=task_args,
            celery_task_id=task_uuid,
        )

        # Assert
        self.assertIsInstance(record, TaskExecution)
        self.assertEqual(record.status, TaskExecutionStatus.PENDING)
        self.assertEqual(record.celery_task_id, uuid.UUID(task_uuid))
        self.assertEqual(record.task_args, task_args)
        session.add.assert_called_once_with(record)
        session.commit.assert_awaited_once()
        session.refresh.assert_awaited_once_with(record)

    async def test_create_task_record_resets_existing_record_for_retry(self) -> None:
        # Arrange
        existing = SimpleNamespace(
            execution_id=42,
            task_name="process_files",
            celery_task_id=None,
            status=TaskExecutionStatus.FAILURE,
            task_args={"project_id": 1},
            result={"error": "boom"},
            started_at=datetime.now(timezone.utc) - timedelta(hours=1),
            completed_at=datetime.now(timezone.utc) - timedelta(minutes=50),
            updated_at=None,
        )
        factory, session = _make_mock_session_factory(execute_return_value=existing)
        manager = IdempotencyManager(db_client=factory, db_engine=None)
        new_uuid = uuid.uuid4()

        # Act
        record = await manager.create_task_record(
            task_name="process_files",
            task_args={"project_id": 1},
            celery_task_id=new_uuid,
        )

        # Assert
        self.assertIs(record, existing)
        self.assertEqual(record.status, TaskExecutionStatus.PENDING)
        self.assertEqual(record.celery_task_id, new_uuid)
        self.assertIsNone(record.result)
        self.assertIsNone(record.completed_at)
        session.add.assert_not_called()
        session.commit.assert_awaited_once()

    async def test_create_task_record_rejects_invalid_uuid(self) -> None:
        # Arrange
        factory, _ = _make_mock_session_factory()
        manager = IdempotencyManager(db_client=factory, db_engine=None)

        # Act & Assert
        with self.assertRaises(ValueError):
            await manager.create_task_record(
                task_name="process_files",
                task_args={"project_id": 1},
                celery_task_id="not-a-uuid",
            )

    async def test_update_task_status_sets_result_and_completed_at_on_success(self) -> None:
        # Arrange
        record = SimpleNamespace(
            execution_id=10,
            status=TaskExecutionStatus.STARTED,
            result=None,
            started_at=datetime.now(timezone.utc),
            completed_at=None,
            updated_at=None,
        )
        factory, session = _make_mock_session_factory(execute_return_value=record)
        manager = IdempotencyManager(db_client=factory, db_engine=None)
        payload = {"indexed_chunks": 50}

        # Act
        updated = await manager.update_task_status(
            execution_id=10,
            status="success",
            result=payload,
        )

        # Assert
        self.assertEqual(updated.status, TaskExecutionStatus.SUCCESS)
        self.assertEqual(updated.result, payload)
        self.assertIsNotNone(updated.completed_at)
        session.commit.assert_awaited_once()
        session.refresh.assert_awaited_once_with(record)

    async def test_update_task_status_raises_when_record_missing(self) -> None:
        # Arrange
        factory, _ = _make_mock_session_factory(execute_return_value=None)
        manager = IdempotencyManager(db_client=factory, db_engine=None)

        # Act & Assert
        with self.assertRaises(TaskExecutionNotFoundError):
            await manager.update_task_status(execution_id=999, status="SUCCESS")

    async def test_get_existing_task_includes_celery_task_id_in_query(self) -> None:
        # Arrange
        expected_record = SimpleNamespace(execution_id=12, status=TaskExecutionStatus.SUCCESS)
        factory, session = _make_mock_session_factory(execute_return_value=expected_record)
        manager = IdempotencyManager(db_client=factory, db_engine=None)
        task_uuid = str(uuid.uuid4())

        # Act
        found = await manager.get_existing_task(
            task_name="process_files",
            task_args={"project_id": 1},
            celery_task_id=task_uuid,
        )

        # Assert
        self.assertIs(found, expected_record)
        executed_stmt = session.execute.await_args.args[0]
        compiled_sql = str(executed_stmt.compile())
        self.assertIn("celery_task_id", compiled_sql)
        self.assertIn("task_args_hash", compiled_sql)

    async def test_get_existing_task_rejects_invalid_celery_task_id(self) -> None:
        # Arrange
        factory, _ = _make_mock_session_factory()
        manager = IdempotencyManager(db_client=factory, db_engine=None)

        # Act & Assert
        with self.assertRaises(ValueError):
            await manager.get_existing_task(
                task_name="process_files",
                task_args={"project_id": 1},
                celery_task_id="invalid-uuid",
            )

    async def test_should_execute_task_returns_true_when_no_prior_record(self) -> None:
        # Arrange
        factory, _ = _make_mock_session_factory(execute_return_value=None)
        manager = IdempotencyManager(db_client=factory, db_engine=None)

        # Act
        should_run, existing = await manager.should_execute_task("process_files", {"project_id": 1})

        # Assert
        self.assertTrue(should_run)
        self.assertIsNone(existing)

    async def test_should_execute_task_returns_false_when_already_succeeded(self) -> None:
        # Arrange
        succeeded = SimpleNamespace(
            execution_id=5,
            status=TaskExecutionStatus.SUCCESS,
            result={"ok": True},
        )
        factory, _ = _make_mock_session_factory(execute_return_value=succeeded)
        manager = IdempotencyManager(db_client=factory, db_engine=None)

        # Act
        should_run, existing = await manager.should_execute_task("process_files", {"project_id": 1})

        # Assert
        self.assertFalse(should_run)
        self.assertIs(existing, succeeded)

    async def test_should_execute_task_returns_false_when_in_progress_within_limit(self) -> None:
        # Arrange
        active = SimpleNamespace(
            execution_id=6,
            status=TaskExecutionStatus.STARTED,
            started_at=datetime.now(timezone.utc) - timedelta(seconds=30),
            created_at=datetime.now(timezone.utc) - timedelta(seconds=30),
        )
        factory, _ = _make_mock_session_factory(execute_return_value=active)
        manager = IdempotencyManager(db_client=factory, db_engine=None)

        # Act
        should_run, existing = await manager.should_execute_task(
            "process_files",
            {"project_id": 1},
            task_time_limit=600,
        )

        # Assert
        self.assertFalse(should_run)
        self.assertIs(existing, active)

    async def test_should_execute_task_returns_true_when_in_progress_is_stale(self) -> None:
        # Arrange
        stale = SimpleNamespace(
            execution_id=7,
            status=TaskExecutionStatus.STARTED,
            started_at=datetime.now(timezone.utc) - timedelta(seconds=900),
            created_at=datetime.now(timezone.utc) - timedelta(seconds=900),
        )
        factory, _ = _make_mock_session_factory(execute_return_value=stale)
        manager = IdempotencyManager(db_client=factory, db_engine=None)

        # Act
        should_run, existing = await manager.should_execute_task(
            "process_files",
            {"project_id": 1},
            task_time_limit=600,
        )

        # Assert
        self.assertTrue(should_run)
        self.assertIs(existing, stale)

    async def test_should_execute_task_returns_true_when_previous_failed(self) -> None:
        # Arrange
        failed = SimpleNamespace(
            execution_id=8,
            status=TaskExecutionStatus.FAILURE,
        )
        factory, _ = _make_mock_session_factory(execute_return_value=failed)
        manager = IdempotencyManager(db_client=factory, db_engine=None)

        # Act
        should_run, existing = await manager.should_execute_task("process_files", {"project_id": 1})

        # Assert
        self.assertTrue(should_run)
        self.assertIs(existing, failed)

    async def test_execute_idempotent_task_runs_and_marks_success(self) -> None:
        # Arrange
        factory, _ = _make_mock_session_factory()
        manager = IdempotencyManager(db_client=factory, db_engine=None)
        manager.should_execute_task = AsyncMock(return_value=(True, None))
        manager.create_task_record = AsyncMock(
            return_value=SimpleNamespace(execution_id=101)
        )
        manager.update_task_status = AsyncMock()
        operation = AsyncMock(return_value={"inserted_chunks": 12})

        # Act
        output = await manager.execute_idempotent_task(
            task_name="process_files",
            task_args={"project_id": 1},
            operation=operation,
            celery_task_id=str(uuid.uuid4()),
        )

        # Assert
        self.assertEqual(output, {"inserted_chunks": 12})
        operation.assert_awaited_once()
        manager.update_task_status.assert_any_await(
            execution_id=101,
            status=TaskExecutionStatus.STARTED,
        )
        manager.update_task_status.assert_any_await(
            execution_id=101,
            status=TaskExecutionStatus.SUCCESS,
            result={"inserted_chunks": 12},
        )

    async def test_execute_idempotent_task_returns_cached_result_when_skipped(
        self,
    ) -> None:
        # Arrange
        factory, _ = _make_mock_session_factory()
        manager = IdempotencyManager(db_client=factory, db_engine=None)
        cached = SimpleNamespace(
            execution_id=55,
            status=TaskExecutionStatus.SUCCESS,
            result={"signal": "processing_success", "inserted_chunks": 20},
        )
        manager.should_execute_task = AsyncMock(return_value=(False, cached))
        manager.create_task_record = AsyncMock()
        operation = AsyncMock()

        # Act
        output = await manager.execute_idempotent_task(
            task_name="process_files",
            task_args={"project_id": 1},
            operation=operation,
        )

        # Assert
        self.assertEqual(output, cached.result)
        operation.assert_not_awaited()
        manager.create_task_record.assert_not_awaited()

    async def test_execute_idempotent_task_records_failure_and_reraises(self) -> None:
        # Arrange
        factory, _ = _make_mock_session_factory()
        manager = IdempotencyManager(db_client=factory, db_engine=None)
        manager.should_execute_task = AsyncMock(return_value=(True, None))
        manager.create_task_record = AsyncMock(
            return_value=SimpleNamespace(execution_id=77)
        )
        manager.update_task_status = AsyncMock()
        operation = AsyncMock(side_effect=RuntimeError("db down"))

        # Act & Assert
        with self.assertRaises(RuntimeError):
            await manager.execute_idempotent_task(
                task_name="process_files",
                task_args={"project_id": 1},
                operation=operation,
            )

        manager.update_task_status.assert_any_await(
            execution_id=77,
            status=TaskExecutionStatus.FAILURE,
            result={"error": "db down", "error_type": "RuntimeError"},
        )

    async def test_file_processing_task_links_idempotency_manager(self) -> None:
        # Arrange
        task_uuid = str(uuid.uuid4())
        task_instance = MagicMock()
        task_instance.request.id = task_uuid
        fake_resources = AppResources(
            postgres_async_engine=MagicMock(),
            db_client=MagicMock(),
            vector_db_client=None,
        )

        @asynccontextmanager
        async def fake_resources_cm(*_args, **_kwargs):
            yield fake_resources

        expected = FileProcessingResult(
            signal="processing_success",
            project_id=4,
            inserted_chunks=14,
            files_processed=2,
            do_reset=False,
        )

        async def _execute_passthrough(**kwargs):
            return await kwargs["operation"]()

        mock_manager = MagicMock()
        mock_manager.execute_idempotent_task = AsyncMock(
            side_effect=_execute_passthrough
        )
        fake_settings = SimpleNamespace(CELERY_TASK_TIME_LIMIT=600)

        # Act
        with (
            patch("src.tasks.file_processing.get_settings", return_value=fake_settings),
            patch(
                "src.tasks.file_processing.create_app_resources",
                side_effect=fake_resources_cm,
            ),
            patch(
                "src.tasks.file_processing.IdempotencyManager",
                return_value=mock_manager,
            ) as manager_cls,
            patch(
                "src.tasks.file_processing.FileProcessingService.process_project_files",
                new=AsyncMock(return_value=expected),
            ),
        ):
            manager_cls.extract_celery_task_id = IdempotencyManager.extract_celery_task_id
            manager_cls.resolve_task_time_limit = IdempotencyManager.resolve_task_time_limit
            output = await _process_project_files(
                task_instance=task_instance,
                project_id=4,
                file_id="doc.pdf",
                chunk_size=200,
                overlap_size=40,
                do_reset=0,
            )

        # Assert
        self.assertEqual(output, expected.to_dict())
        manager_cls.assert_called_once_with(
            db_client=fake_resources.db_client,
            db_engine=fake_resources.postgres_async_engine,
        )
        call_kwargs = mock_manager.execute_idempotent_task.await_args.kwargs
        self.assertEqual(call_kwargs["task_name"], PROCESS_PROJECT_FILES_TASK_NAME)
        self.assertEqual(
            call_kwargs["task_args"],
            {
                "project_id": 4,
                "file_id": "doc.pdf",
                "chunk_size": 200,
                "overlap_size": 40,
                "do_reset": False,
            },
        )
        self.assertEqual(call_kwargs["celery_task_id"], task_uuid)
        self.assertEqual(call_kwargs["task_time_limit"], 600)

    async def test_data_indexing_task_links_idempotency_manager(self) -> None:
        # Arrange
        task_uuid = str(uuid.uuid4())
        task_instance = MagicMock()
        task_instance.request.id = task_uuid
        fake_resources = AppResources(
            postgres_async_engine=MagicMock(),
            db_client=MagicMock(),
            vector_db_client=MagicMock(),
            embedding_client=MagicMock(),
        )

        @asynccontextmanager
        async def fake_resources_cm(*_args, **_kwargs):
            yield fake_resources

        expected = DataIndexingResult(
            signal="indexing_success",
            project_id=7,
            collection_name="collection_768_7",
            inserted_chunks_count=15,
        )

        async def _execute_passthrough(**kwargs):
            return await kwargs["operation"]()

        mock_manager = MagicMock()
        mock_manager.execute_idempotent_task = AsyncMock(
            side_effect=_execute_passthrough
        )
        fake_settings = SimpleNamespace(CELERY_TASK_TIME_LIMIT=900)

        # Act
        with (
            patch("src.tasks.data_indexing.get_settings", return_value=fake_settings),
            patch(
                "src.tasks.data_indexing.create_app_resources",
                side_effect=fake_resources_cm,
            ),
            patch(
                "src.tasks.data_indexing.IdempotencyManager",
                return_value=mock_manager,
            ) as manager_cls,
            patch(
                "src.tasks.data_indexing.DataIndexingService.index_project_chunks",
                new=AsyncMock(return_value=expected),
            ),
        ):
            manager_cls.extract_celery_task_id = IdempotencyManager.extract_celery_task_id
            manager_cls.resolve_task_time_limit = IdempotencyManager.resolve_task_time_limit
            output = await _index_documents_to_vector_db(
                task_instance=task_instance,
                project_id=7,
                do_reset=True,
            )

        # Assert
        self.assertEqual(output, expected.to_dict())
        manager_cls.assert_called_once_with(
            db_client=fake_resources.db_client,
            db_engine=fake_resources.postgres_async_engine,
        )
        call_kwargs = mock_manager.execute_idempotent_task.await_args.kwargs
        self.assertEqual(call_kwargs["task_name"], INDEX_DOCUMENTS_TASK_NAME)
        self.assertEqual(
            call_kwargs["task_args"],
            {"project_id": 7, "do_reset": True},
        )
        self.assertEqual(call_kwargs["celery_task_id"], task_uuid)
        self.assertEqual(call_kwargs["task_time_limit"], 900)

    async def test_cleanup_old_tasks_deletes_expired_records_and_returns_count(self) -> None:
        # Arrange
        factory, session = _make_mock_session_factory()
        delete_result = MagicMock()
        delete_result.rowcount = 13
        session.execute = AsyncMock(return_value=delete_result)
        manager = IdempotencyManager(db_client=factory, db_engine=None)

        # Act
        deleted = await manager.cleanup_old_tasks(time_retention=3600)

        # Assert
        self.assertEqual(deleted, 13)
        executed_stmt = session.execute.await_args.args[0]
        compiled_sql = str(executed_stmt.compile())
        self.assertIn("DELETE FROM celery_task_executions", compiled_sql)
        self.assertIn("created_at <", compiled_sql)
        session.commit.assert_awaited_once()

    async def test_cleanup_old_tasks_rejects_negative_retention(self) -> None:
        # Arrange
        factory, _ = _make_mock_session_factory()
        manager = IdempotencyManager(db_client=factory, db_engine=None)

        # Act & Assert
        with self.assertRaises(ValueError):
            await manager.cleanup_old_tasks(time_retention=-1)

    async def test_maintenance_task_runs_cleanup_with_postgres_only_resources(self) -> None:
        # Arrange
        task_instance = MagicMock()
        fake_resources = AppResources(
            postgres_async_engine=MagicMock(),
            db_client=MagicMock(),
        )
        captured_resource_kwargs: dict = {}

        @asynccontextmanager
        async def fake_resources_cm(_settings, **kwargs):
            captured_resource_kwargs.update(kwargs)
            yield fake_resources

        mock_manager = MagicMock()
        mock_manager.cleanup_old_tasks = AsyncMock(return_value=5)

        # Act
        with (
            patch("src.tasks.maintenance.get_settings", return_value=MagicMock()),
            patch(
                "src.tasks.maintenance.create_app_resources",
                side_effect=fake_resources_cm,
            ),
            patch(
                "src.tasks.maintenance.IdempotencyManager",
                return_value=mock_manager,
            ) as manager_cls,
        ):
            output = await _clean_celery_executions_table(
                task_instance=task_instance,
                time_retention=43200,
            )

        # Assert
        self.assertEqual(
            output,
            {
                "signal": "CLEANUP_SUCCESS",
                "deleted_records": 5,
                "time_retention_seconds": 43200,
            },
        )
        self.assertEqual(
            captured_resource_kwargs,
            {
                "use_null_pool": True,
                "include_vector_db": False,
                "include_llm": False,
                "include_templates": False,
            },
        )
        manager_cls.assert_called_once_with(
            db_client=fake_resources.db_client,
            db_engine=fake_resources.postgres_async_engine,
        )
        mock_manager.cleanup_old_tasks.assert_awaited_once_with(time_retention=43200)
        task_instance.update_state.assert_called_once()

    def test_celery_beat_schedule_registers_maintenance_cleanup_cron(self) -> None:
        # Arrange & Act
        schedule_entry = celery_app.conf.beat_schedule.get(
            "cleanup-old-celery-task-executions"
        )

        # Assert
        self.assertIn("src.tasks.maintenance", celery_app.conf.include)
        self.assertIsNotNone(schedule_entry)
        self.assertEqual(schedule_entry["task"], CLEAN_CELERY_EXECUTIONS_TASK_NAME)
        self.assertIsInstance(schedule_entry["schedule"], crontab)
        self.assertEqual(
            schedule_entry["kwargs"],
            {"time_retention": DEFAULT_TASK_RETENTION_SECONDS},
        )


if __name__ == "__main__":
    unittest.main()
