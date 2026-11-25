from typing import List, Tuple
from loguru import logger
from sqlalchemy import func, select

from .base_data_base_model import BaseDataBaseModel
from .db_schemas.rag_data_postgres.schemas import Projects as ProjectSchema


class ProjectDataBaseModel(BaseDataBaseModel):
    """Repository for PostgreSQL project operations."""

    def __init__(self, db_client: object):
        super().__init__(db_client=db_client)

    @classmethod
    async def create_instance(cls, db_client: object) -> "ProjectDataBaseModel":
        return cls(db_client)

    async def create_project(self, project_schema: ProjectSchema) -> ProjectSchema:
        """Persist a new project record."""
        async with self.get_session() as session:
            session.add(project_schema)
            await session.commit()
            await session.refresh(project_schema)
            logger.info(
                "Created project record in DB (project_id={})",
                project_schema.project_id,
            )
            return project_schema

    async def get_project_or_create_one(self, project_id: int) -> ProjectSchema:
        """Fetch a project by ID, creating it if it does not exist."""
        async with self.get_session() as session:
            result = await session.execute(
                select(ProjectSchema).filter(ProjectSchema.project_id == project_id)
            )
            project = result.scalar_one_or_none()
            if project is None:
                project = ProjectSchema(project_id=project_id)
                session.add(project)
                await session.commit()
                await session.refresh(project)
                logger.info(
                    "Auto-created missing project record in DB (project_id={})",
                    project.project_id,
                )
            return project

    async def get_all_project(
        self, page: int = 1, page_size: int = 10
    ) -> Tuple[List[ProjectSchema], int]:
        """Return a paginated list of projects and total page count."""
        async with self.get_session() as session:
            count_result = await session.execute(
                select(func.count(ProjectSchema.project_id))
            )
            total_docs = count_result.scalar_one()

            total_pages = total_docs // page_size
            if total_docs % page_size > 0:
                total_pages += 1

            result = await session.execute(
                select(ProjectSchema)
                .offset((page - 1) * page_size)
                .limit(page_size)
            )
            projects = list(result.scalars().all())
            return projects, total_pages
