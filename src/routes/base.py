from fastapi import APIRouter, Depends
from src.helpers.config import Settings, get_settings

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
    return {
        "APP_NAME": settings.APP_NAME,
        "APP_VERSION": settings.APP_VERSION,
    }


