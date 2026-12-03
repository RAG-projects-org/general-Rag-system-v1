"""Flower monitoring dashboard configuration."""

import os

from dotenv import dotenv_values

config = dotenv_values(".env")

# Flower configuration
port: int = 5555
max_tasks: int = 10000
auto_refresh: bool = True
# db = "flower.db"  # SQLite database for persistent storage

# Authentication
flower_password = config.get("CELERY_FLOWER_PASSWORD") or os.getenv(
    "CELERY_FLOWER_PASSWORD"
)
if not flower_password:
    raise ValueError(
        "CELERY_FLOWER_PASSWORD must be set in .env or environment variables."
    )

basic_auth: list[str] = [f"admin:{flower_password}"]
