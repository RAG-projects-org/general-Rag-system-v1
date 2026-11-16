from pydantic import BaseModel, Field, validator
from typing import Optional
from bson.objectid import ObjectId


class ProjectSchema(BaseModel):
    _id: Optional[ObjectId]
    project_id: str = Field(..., max_length=1)

    @validator("project_id")
    def validate_project_id(cls, value):
        if not value.isalnum():
            raise ValueError("Project ID must be alphanumeric") 

        return value

    class Config:
        arbitrary_types_allowed = True     




