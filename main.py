
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pymongo import AsyncMongoClient

from src.helpers.config import get_settings
from src.routes.base_router import base_router
from src.routes.data_router import data_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()

    # Startup
    client = AsyncMongoClient(settings.MONGODB_URL)

    # Verify connection
    await client.admin.command("ping")

    app.state.mongodb_conn = client
    app.state.db_client = client[settings.MONGODB_DATABASE]

    yield

    # Shutdown
    await client.close()


app = FastAPI(lifespan=lifespan)

app.include_router(base_router)
app.include_router(data_router)

