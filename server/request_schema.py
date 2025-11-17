# server/request_schema.py
from pydantic import BaseModel
from typing import Optional

class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: Optional[int] = 20
    temperature: Optional[float] = 1.0
    top_k: Optional[int] = 50

