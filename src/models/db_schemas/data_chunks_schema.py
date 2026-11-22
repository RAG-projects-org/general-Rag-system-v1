from pydantic import BaseModel, Field, validator
from uuid import uuid4
from typing import Optional, List
from bson.objectid import ObjectId


class DataChunkSchema(BaseModel):
    id: Optional[ObjectId] = Field(default=None, alias="_id")
    chunk_text: str = Field(
        ..., description="The actual text content of the chunk", min_length=1
    )
    chunk_metadata: dict = Field(..., description="Additional metadata about the chunk")
    chunk_order: int = Field(..., gt=0)
    chunk_project_id: ObjectId
    chunk_asset_id: ObjectId

    class Config:
        arbitrary_types_allowed = True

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
