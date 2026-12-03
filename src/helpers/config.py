from functools import lru_cache
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration settings loaded from environment variables."""

    APP_NAME: str
    APP_VERSION: str

    FILE_ALLOWED_TYPES: list
    FILE_MAX_SIZE: int
    FILE_DEFAULT_CHUNK_SIZE: int

    GENERATION_PROVIDER: str
    EMBEDDING_PROVIDER: str

    OPENAI_API_KEY: str = None
    OPENAI_BASE_URL: str = None
    GEMINI_API_KEY: str = None
    COHERE_API_KEY: str = None

    GENERATION_MODEL_ID_LITERAL: List[str] = None
    GENERATION_MODEL_ID: str = None
    EMBEDDING_MODEL_ID: str = None
    EMBEDDING_MODEL_SIZE: int = None

    INPUT_DAFAULT_MAX_CHARACTERS: int = None
    GENERATION_DAFAULT_MAX_TOKENS: int = None
    GENERATION_DAFAULT_TEMPERATURE: float = None

    # Vector DB config
    VECTOR_DB_PROVIDER_LITERAL: List[str] = None
    VECTOR_DB_PROVIDER_LITERAL: list = None
    VECTOR_DB_PROVIDER: str
    VECTOR_DB_PATH: str
    VECTOR_DB_DISTANCE_METHOD: str
    VECTOR_DB_PGVEC_INDEX_THRESHOLD: int = 100

    ######### prompt templates config ################
    DEFAULT_LANG: str
    PRIMARY_LANG: str

    # PostGres credentials
    POSTGRES_USERNAME: str
    POSTGRES_PASSWORD: str
    POSTGRES_HOST: str
    POSTGRES_PORT: str
    POSTGRES_MAIN_DB: str

    # Metrics config
    METRICS_PATH: str = "/metrics"

    # Logging config
    LOG_LEVEL: str = "INFO"
    LOG_DIR: str = "logs"
    LOG_FILE_NAME: str = "app.log"
    LOG_ROTATION: str = "10 MB"
    LOG_RETENTION: str = "14 days"
    LOG_COMPRESSION: str = "zip"
    LOG_SERIALIZE: bool = False

    # Langfuse tracing config
    LANGFUSE_TRACING_ENABLED: bool = False
    LANGFUSE_PUBLIC_KEY: str | None = None
    LANGFUSE_SECRET_KEY: str | None = None
    LANGFUSE_BASE_URL: str | None = None

    # Langfuse config
    LANGFUSE_PUBLIC_KEY: str | None = None
    LANGFUSE_SECRET_KEY: str | None = None
    LANGFUSE_BASE_URL: str | None = None

    # RabbitMQ config
    RABBITMQ_DEFAULT_USER: str = "minirag_user"
    RABBITMQ_DEFAULT_PASS: str = ""
    RABBITMQ_DEFAULT_VHOST: str = "minirag_vhost"
    RABBITMQ_MANAGEMENT_ENABLED: bool = True
    RABBITMQ_AUTH_BACKENDS: str = "rabbit_auth_backend_internal"
    RABBITMQ_DISK_FREE_LIMIT: int = 2000000000

    # Redis config
    REDIS_PORT: int = 6380
    REDIS_PASSWORD: str = ""
    REDIS_APPENDONLY: bool = True
    REDIS_MAXMEMORY: str = "512mb"
    REDIS_MAXMEMORY_POLICY: str = "allkeys-lru"
    REDIS_PROTECTED_MODE: bool = True

    # Celery Task Queue config
    CELERY_BROKER_URL: str = ""
    CELERY_RESULT_BACKEND: str = ""
    CELERY_TASK_SERIALIZER: str = "json"
    CELERY_TASK_TIME_LIMIT: int = 600
    CELERY_TASK_ACKS_LATE: bool = True
    CELERY_WORKER_CONCURRENCY: int = 2
    CELERY_FLOWER_PASSWORD: str = ""

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """
    Retrieve cached application settings instance.

    Returns:
        Settings: Application configuration.
    """
    return Settings()
