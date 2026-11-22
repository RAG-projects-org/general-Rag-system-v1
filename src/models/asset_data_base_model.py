from .base_data_base_model import BaseDataBaseModel
from .db_schemas.rag_data_postgres.schemas import Assets as AssetSchema
from .enums.data_base_enum import DataBaseEnum
from bson.objectid import ObjectId

class AssetDataBaseModel(BaseDataBaseModel):
    def __init__(self, db_client: object):
        super().__init__(db_client=db_client)

        self.collection = self.db_client[DataBaseEnum.COLLECTION_ASSET_NAME.value]

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        await instance.init_collection()
        return instance
    
    async def init_collection(self):
        all_collections = await self.db_client.list_collection_names()
        if DataBaseEnum.COLLECTION_ASSET_NAME.value not in all_collections:
            self.collection = self.db_client[DataBaseEnum.COLLECTION_ASSET_NAME.value]
            indexes = AssetSchema.get_indexes()
            for index in indexes:
                await self.collection.create_index(index["key"], name=index["name"], unique=index["unique"])

    async def create_asset(self, asset_schema: AssetSchema) -> AssetSchema:
        result = await self.collection.insert_one(asset_schema.model_dump(by_alias=True , exclude_none=True))
        asset_schema.asset_id = result.inserted_id
        return asset_schema

    async def get_all_project_assets(self, asset_project_id: str , asset_type: str):
        records = await self.collection.find(
            {
                "asset_project_id": ObjectId(asset_project_id) if isinstance(asset_project_id, str) else asset_project_id,
                "asset_type": asset_type
            } 
            ).to_list(length=None)
        
        return [AssetSchema(**record) for record in records]
    
    async def get_asset_by_name(self, asset_project_id: str, asset_name: str):
        record = await self.collection.find_one(
            {
                "asset_project_id": ObjectId(asset_project_id) if isinstance(asset_project_id, str) else asset_project_id,
                "asset_name": asset_name
            }
        )
        return AssetSchema(**record) if record else None
    
    