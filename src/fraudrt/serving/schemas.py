from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Decision=Literal["allow","review","block"]

class ScoreRequest(BaseModel):
    """One transaction to score. The fields match the event stream payload"""


    model_config=ConfigDict(extra="forbid")
    event_id:int
    event_time:datetime
    card_id:str=Field(min_length=1)
    account_id:str=Field(min_length=1)
    TransactionAmt:float=Field(gt=0)
    ProductCD:str
    card1:int
    card2:float | None=None
    card3:float | None=None
    card4:str | None=None
    card5:float|None=None
    card6:str|None=None
    addr1:float | None=None
    addr2:float | None=None
    P_emaildomain: str|None=None
    R_emaildomain:str|None=None


class ReasonCode(BaseModel):
    feature:str
    contribution: float

class ScoreResponse(BaseModel):
    event_id: int
    score: float | None = Field(ge=0, le=1)  # None when the model failed
    decision: Decision
    reason_codes: list[ReasonCode] = Field(max_length=3)
    model_version: str
    fallback_used: bool