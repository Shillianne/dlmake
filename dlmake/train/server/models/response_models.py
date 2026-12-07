from pydantic import BaseModel


class FloatResponseModel(BaseModel):
    value: float


class IntegerResponseModel(BaseModel):
    value: int


class StateResponseModel(BaseModel):
    crashed: bool
    stopped: bool
    loaded: bool
    finished: bool

class EpochResponseModel(BaseModel):
    epoch: int
    timestamp: float
    metrics: dict
    benchmarks: dict

class SystemResponseModel(BaseModel):
    value: int
    timestamp: float
