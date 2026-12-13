from ..models import StateResponseModel, EpochResponseModel, SystemResponseModel, EpochWithBenchmarkResponseModel
from fastapi import APIRouter, HTTPException, Query
from ..services import RunService, StaticService, SystemService


router = APIRouter()


@router.get(
    "/runs",
    status_code=200,
    response_model=list[StateResponseModel]
)
def get_runs():
    return RunService.list_runs()

@router.get(
    "/run/{run_id}",
    response_model=StateResponseModel,
)
def get_state(run_id: str):
    try:
        return RunService.get_state(run_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.get(
    "/run/{run_id}/progress",
    response_model=EpochResponseModel | EpochWithBenchmarkResponseModel,
)
def get_epoch_data(run_id: str):
    try:
        return RunService.get_epoch_data(run_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except KeyError as e:
        raise HTTPException(status_code=425, detail=str(e))

@router.get(
    "/run/{run_id}/history",
    response_model=list[EpochResponseModel | EpochWithBenchmarkResponseModel],
)
def get_history(run_id: str, since: int = Query(..., ge=0)):
    try:
        return RunService.get_history(run_id, since)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except IndexError as e:
        raise HTTPException(status_code=416, detail=str(e))

@router.post(
    "/stop/{run_id}"
)
def stop_training(run_id: str):
    try:
        return RunService.stop_run(run_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.get(
    f"/system/mem_total"
)
def get_mem_total():
    try:
        return StaticService.get_mem_total()
    except ValueError as e:
        raise HTTPException(status_code=425, detail=str(e))

@router.get(
    f"/system/mem_used",
    response_model=SystemResponseModel,
)
def get_mem_used():
    try:
        return SystemService.get_mem_usage()
    except IndexError as e:
        raise HTTPException(status_code=425, detail=str(e))

@router.get(
    f"/system/n_gpus"
)
def get_n_gpus():
    try:
        return StaticService.get_n_gpus()
    except ValueError as e:
        raise HTTPException(status_code=425, detail=str(e))

@router.get(
    f"/system/gpu_usage",
    response_model=SystemResponseModel,
)
def get_gpu_usage():
    try:
        return SystemService.get_gpu_usage()
    except IndexError as e:
        raise HTTPException(status_code=425, detail=str(e))
