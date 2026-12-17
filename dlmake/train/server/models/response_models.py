from pydantic import BaseModel


class FloatResponseModel(BaseModel):
    value: float


class IntegerResponseModel(BaseModel):
    value: int


class StateResponseModel(BaseModel):
    run_id: str
    created: float
    gpu_name: str
    state: dict[str, bool]


class EpochResponseModel(BaseModel):
    epoch: int
    timestamp: float
    metrics: dict

class EpochWithBenchmarkResponseModel(BaseModel):
    epoch: int
    timestamp: float
    metrics: dict
    benchmarks: dict

class SystemResponseModel(BaseModel):
    value: int
    timestamp: float
