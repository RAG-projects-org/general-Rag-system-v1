from .rag_data_base_schema import Base
from sqlalchemy import Column, DateTime, String, Boolean, Text, JSON, Integer, ForeignKey
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from sqlalchemy import Index
import uuid

class Assets(Base):
    __tablename__ = "assets"

    asset_id = Column(Integer, primary_key=True, autoincrement=True)
    asset_uuid = Column(UUID(as_uuid=True), default=uuid.uuid4, unique=True, nullable=False)

    
    asset_type = Column(String, nullable=False)
    asset_name = Column(String, nullable=False)
    asset_size = Column(Integer, nullable=False)
    asset_config = Column(JSONB, nullable=True)

    asset_project_id = Column(Integer, ForeignKey("projects.project_id"), nullable=False)

    project = relationship("Projects", back_populates="assets")
    chunks = relationship("Chunks", back_populates="asset", cascade="all, delete-orphan")

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), onupdate=func.now(), nullable=True)

    __table_args__ = (
        Index("ix_asset_project_id", asset_project_id),
        Index("ix_asset_type", asset_type),
    )

    @property
    def id(self):
        return self.asset_id

    @classmethod
    def get_indexes(cls):
        return [
            {"key": [("asset_project_id", 1)], "name": "asset_project_id_index_1", "unique": False},
            {"key": [("asset_project_id", 1), ("asset_name", 1)], "name": "asset_project_id_name_index_1", "unique": True},
        ]

