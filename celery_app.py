from celery import Celery
from celery.schedules import crontab
from src.helpers.config import get_settings

settings = get_settings()

celery_app = Celery(
    "general_rag",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=[
        "src.tasks.file_processing",
        "src.tasks.data_indexing",
        "src.tasks.maintenance",
    ],
)


celery_app.conf.update(
    task_serializer=settings.CELERY_TASK_SERIALIZER,
    result_serializer=settings.CELERY_TASK_SERIALIZER,
    accept_content=[settings.CELERY_TASK_SERIALIZER],
    task_acks_late=settings.CELERY_TASK_ACKS_LATE,
    task_time_limit=settings.CELERY_TASK_TIME_LIMIT,
    task_ignore_result=False,
    result_expires=3600,  # One Hour
    worker_concurrency=settings.CELERY_WORKER_CONCURRENCY,
    # connection with broker sittengs
    broker_connection_retry_on_startup=True,
    broker_connection_retry=True,
    broker_connection_max_retries=10,
    worker_cancel_long_running_tasks_on_connection_loss=True,
    task_routes={
        "src.tasks.file_processing.process_project_files": {
            "queue": "file_processing_queue"
        },
        "src.tasks.data_indexing.index_documents_to_vector_db": {
            "queue": "data_indexing_queue"
        },
        "maintenance.clean_celery_executions_table": {"queue": "default"},
    },
    timezone="UTC",
    enable_utc=True,
    beat_schedule={
        "cleanup-old-celery-task-executions": {
            "task": "maintenance.clean_celery_executions_table",
            "schedule": 10,
            "kwargs": {"time_retention": 10},
        },
    },
)


celery_app.conf.task_default_queue = "default"
