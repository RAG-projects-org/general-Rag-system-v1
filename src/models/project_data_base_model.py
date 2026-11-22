from .base_data_base_model import BaseDataBaseModel
from .db_schemas.rag_data_postgres.schemas import Projects as ProjectSchema
from .enums.data_base_enum import DataBaseEnum


class ProjectDataBaseModel(BaseDataBaseModel):
    def __init__(self, db_client: object):
        super().__init__(db_client=db_client)

        self.collection = self.db_client[DataBaseEnum.COLLECTION_PROJECT_NAME.value]

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        await instance.init_collection()
        return instance

    async def init_collection(self):
        all_collections = await self.db_client.list_collection_names()
        if DataBaseEnum.COLLECTION_PROJECT_NAME.value not in all_collections:
            self.collection = self.db_client[DataBaseEnum.COLLECTION_PROJECT_NAME.value]
            indexes = ProjectSchema.get_indexes()

            for index in indexes:
                await self.collection.create_index(
                    index.get("key"),
                    name=index.get("name"),
                    unique=index.get("unique", True),
                )

    async def create_project(self, project_schema: ProjectSchema) -> ProjectSchema:
        result = await self.collection.insert_one(
            project_schema.model_dump(by_alias=True, exclude_none=True)
        )
        return project_schema.model_copy(update={"id": result.inserted_id})

    async def get_project_or_create_one(self, project_id: str):
        record = await self.collection.find_one({"project_id": project_id})

        if record is None:
            project = ProjectSchema(project_id=project_id)
            return await self.create_project(project_schema=project)

        return ProjectSchema(**record)

    async def get_all_project(self, page: int = 1, page_size: int = 10):
        # count total number of d    ocs
        total_docs = await self.collection.count_documents({})

        # calculate total pages
        total_pages = total_docs // page_size
        if total_docs % page_size > 0:
            total_pages += 1

        cursor = self.collection.find().skip((page - 1) * page_size).limit(page_size)

        project = [ProjectSchema(**project) async for project in cursor]

        return project, total_pages
