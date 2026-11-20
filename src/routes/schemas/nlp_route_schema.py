from pydantic import BaseModel
from typing import Optional


class PushRequestSchema(BaseModel):
    do_reset: Optional[bool] = False
