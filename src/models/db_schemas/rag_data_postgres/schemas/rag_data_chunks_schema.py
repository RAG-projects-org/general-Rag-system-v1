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

    chunk_id = Column(Integer, primary_key=True, default=uuid.uuid4)
    chunk_uuid = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)


    chunk_text = Column(String, nullable=False)
    chunk_metadata = Column(JSONB, nullable=True)
    chunk_order = Column(Integer, nullable=False)

    chunk_project_id = Column(Integer, ForeignKey("projects.project_id") , nullable=False)
    chunk_asset_id = Column(Integer, ForeignKey("assets.asset_id") , nullable=False)

    chunk_created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    chunk_updated_at = Column(DateTime(timezone=True), onupdate=func.now(), nullable=True)

    rel_project = relationship("Projects", back_populates="chunks")
    rel_asset = relationship("Assets", back_populates="chunks")



    __table_args__ = (
        Index("ix_chunk_project_id" , chunk_project_id),
        Index("ix_chunk_asset_id" , chunk_asset_id),
    )


class RetrievedDocumentSchema(BaseModel):
    text: str
    score: float