from pydantic import BaseModel

class MetricsRequestModel(BaseModel):
    run_id: str
    epoch: int
    metrics: dict
    end: bool
    

class BenchmarkRequestModel(BaseModel):
    run_id: str
    epoch: int
    benchmarks: dict
    end: bool


class IntegerRequestModel(BaseModel):
    value: int
