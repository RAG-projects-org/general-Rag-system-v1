from pydantic import BaseModel
from typing import Optional


class PushRequestSchema(BaseModel):
    do_reset: Optional[bool] = False


class SearchRequestSchema(BaseModel):
    query: str
    top_k: Optional[int] = 5
