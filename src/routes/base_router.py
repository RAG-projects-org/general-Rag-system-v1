from fastapi import APIRouter, Depends
from loguru import logger
from src.helpers.config import Settings, get_settings

from datetime import datetime
base_router = APIRouter(
    prefix="/api/v1",
    tags=["api_v1"],
)


@base_router.get("/")
async def read_root(
    settings: Settings = Depends(get_settings),
) -> dict[str, str]:
    """
    Root endpoint returning basic application metadata.

    Args:
        settings: Application settings instance injected via dependency injection.

    Returns:
        dict[str, str]: Application name and version.
    """
    logger.debug(
        "Root endpoint accessed (app={} version={})",
        settings.APP_NAME,
        settings.APP_VERSION,
    )
    return {
        "APP_NAME": settings.APP_NAME,
        "APP_VERSION": settings.APP_VERSION,
        "Current_Date_Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }


