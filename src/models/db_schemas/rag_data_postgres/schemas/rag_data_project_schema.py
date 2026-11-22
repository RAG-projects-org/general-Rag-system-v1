from .rag_data_base_schema import Base
from sqlalchemy import Column, DateTime, String, Boolean, Text, JSON, Integer
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
import uuid


class Projects(Base):

    __tablename__ = "projects"

    project_id = Column(Integer, primary_key=True, autoincrement=True)
    project_uuid = Column(UUID(as_uuid=True), default=uuid.uuid4, unique=True, nullable=False)

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), onupdate=func.now(), nullable=True)

    assets = relationship("Assets", back_populates="project", cascade="all, delete-orphan")
    chunks = relationship("Chunks", back_populates="project", cascade="all, delete-orphan")

    @property
    def id(self):
        return self.project_id

    @classmethod
    def get_indexes(cls):
        return [
            {"key": [("project_id", 1)], "name": "project_id_index_1", "unique": True}
        ]

