from typing import List, Optional
from loguru import logger
from sqlalchemy import select

from .base_data_base_model import BaseDataBaseModel
from .db_schemas.rag_data_postgres.schemas import Assets as AssetSchema


class AssetDataBaseModel(BaseDataBaseModel):
    """Repository for PostgreSQL asset operations."""

    def __init__(self, db_client: object):
        super().__init__(db_client=db_client)

    @classmethod
    async def create_instance(cls, db_client: object) -> "AssetDataBaseModel":
        return cls(db_client)

    async def create_asset(self, asset_schema: AssetSchema) -> AssetSchema:
        """Persist a new asset record."""
        async with self.get_session() as session:
            session.add(asset_schema)
            await session.commit()
            await session.refresh(asset_schema)
            logger.debug(
                "Created asset record in DB (asset_id={} project_id={} name={})",
                asset_schema.asset_id,
                asset_schema.asset_project_id,
                asset_schema.asset_name,
            )
            return asset_schema

    async def get_all_project_assets(
        self, asset_project_id: int, asset_type: str
    ) -> List[AssetSchema]:
        """Fetch all assets for a given project and asset type."""
        async with self.get_session() as session:
            result = await session.execute(
                select(AssetSchema).filter(
                    AssetSchema.asset_project_id == asset_project_id,
                    AssetSchema.asset_type == asset_type,
                )
            )
            return list(result.scalars().all())

    async def get_asset_by_name(
        self, asset_project_id: int, asset_name: str
    ) -> Optional[AssetSchema]:
        """Fetch a single asset by project ID and asset name."""
        async with self.get_session() as session:
            result = await session.execute(
                select(AssetSchema).filter(
                    AssetSchema.asset_project_id == asset_project_id,
                    AssetSchema.asset_name == asset_name,
                )
            )
            return result.scalars().first()
