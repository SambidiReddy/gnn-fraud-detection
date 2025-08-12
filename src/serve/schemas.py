from pydantic import BaseModel
from typing import Optional, Dict, Any

class ScoreAccountRequest(BaseModel):
    account_id: int
    context: Optional[Dict[str, Any]] = None

class ScoreResponse(BaseModel):
    risk: float
    threshold: float
    decision: str
    top_factors: Optional[list] = None
