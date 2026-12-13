from ..models import (
    MetricsRequestModel,
    BenchmarkRequestModel,
    IntegerRequestModel,
)
from ..services import RunService, StaticService, SystemService
from fastapi import APIRouter, HTTPException


router = APIRouter()


@router.post(
    "/metrics/update",
    status_code=200
)
def update(request: MetricsRequestModel):
    if not RunService.exists(request.run_id):
        raise HTTPException(status_code=404, detail=f"Cannot find run with id {request.run_id}")
    RunService.store_epoch_data(
        request.run_id,
        request.epoch,
        request.metrics,
        request.end,
        "metrics",
    )

@router.post(
    "/benchmarks/update"
)
def benchmarks_update(request: BenchmarkRequestModel):
    if not RunService.exists(request.run_id):
        raise HTTPException(status_code=404, detail=f"Cannot find run with id {request.run_id}")
    RunService.store_epoch_data(
        request.run_id,
        request.epoch,
        request.benchmarks,
        request.end,
        "benchmarks",
    )

@router.post(
    "/static/n_gpus"
)
def n_gpus(request: IntegerRequestModel):
    StaticService.set_n_gpus(request.value)

@router.post(
    "/static/mem_total"
)
def mem_total(request: IntegerRequestModel):
    StaticService.set_mem_total(request.value)

@router.post(
    "/internal/mem_usage"
)
def mem_usage(request: IntegerRequestModel):
    SystemService.store_mem_usage(request.value)

@router.post(
    "/internal/gpu_usage"
)
def gpu_usage(request: IntegerRequestModel):
    SystemService.store_gpu_usage(request.value)

@router.post(
    "/internal/start/{run_id}"
)
def start_run(run_id: str):
    RunService.report_start(run_id)

@router.get(
    "/internal/stop/{run_id}"
)
def stop_run(run_id: str):
    return RunService.realize_stop(run_id)

@router.get(
    "/internal/last_request"
)
def get_last_request():
    return RunService.get_last_request()
