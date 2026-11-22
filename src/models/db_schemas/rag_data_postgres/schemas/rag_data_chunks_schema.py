from sqlalchemy import Column, DateTime, String, Boolean, Text, Integer, ForeignKey
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.sql import func
from sqlalchemy.orm import relationship
from sqlalchemy import Index
import uuid

from pydantic import BaseModel

from .rag_data_base_schema import Base


class Chunks(Base):
    __tablename__ = "chunks"

    chunk_id = Column(Integer, primary_key=True, autoincrement=True)
    chunk_uuid = Column(UUID(as_uuid=True), default=uuid.uuid4, unique=True, nullable=False)

    chunk_text = Column(String, nullable=False)
    chunk_metadata = Column(JSONB, nullable=True)
    chunk_order = Column(Integer, nullable=False)

    chunk_project_id = Column(Integer, ForeignKey("projects.project_id"), nullable=False)
    chunk_asset_id = Column(Integer, ForeignKey("assets.asset_id"), nullable=False)

    chunk_created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    chunk_updated_at = Column(DateTime(timezone=True), onupdate=func.now(), nullable=True)

    project = relationship("Projects", back_populates="chunks")
    asset = relationship("Assets", back_populates="chunks")

    __table_args__ = (
        Index("ix_chunk_project_id", chunk_project_id),
        Index("ix_chunk_asset_id", chunk_asset_id),
    )

    @property
    def id(self):
        return self.chunk_id

    @classmethod
    def get_indexes(cls):
        return [
            {
                "key": [("chunk_project_id", 1)],
                "name": "chunk_project_id_index_1",
                "unique": False,
            }
        ]



class RetrievedDocumentSchema(BaseModel):
    text: str
    score: float
