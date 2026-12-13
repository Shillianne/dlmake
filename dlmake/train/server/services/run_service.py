from datetime import datetime
from typing import Literal
from dlmake import Config
from typing import Any
import json
import os


class RunService:
    pointers: dict[str, int] = {}
    lengths: dict[str, int] = {}
    buffer: dict[str, dict] = {}
    stopping: dict[str, list[bool]] = {}  # signal, aknowledged
    last_request = 0.0

    @staticmethod
    def list_runs():
        RunService.last_request = datetime.now().timestamp()
        home = os.path.expanduser("~")
        runs = os.listdir(os.path.join(home, ".dlmake", "runs"))
        states = []
        for run_id in runs:
            with open(os.path.join(home, ".dlmake", "runs", run_id, "state.json"), "r") as f:
                states.append(json.load(f))
        return states

    @staticmethod
    def exists(run_id: str):
        home = os.path.expanduser("~")
        runs = os.listdir(os.path.join(home, ".dlmake", "runs"))
        return run_id in runs

    @staticmethod
    def get_state(run_id: str):
        RunService.last_request = datetime.now().timestamp()
        home = os.path.expanduser("~")
        runs = os.listdir(os.path.join(home, ".dlmake", "runs"))
        if run_id not in runs:
            raise ValueError(f"Run id {run_id} does not exist")
        with open(os.path.join(home, ".dlmake", "runs", run_id, "state.json"), "r") as f:
            data = json.load(f)
        return data

    @staticmethod
    def get_epoch_data(run_id: str) -> dict:
        RunService.last_request = datetime.now().timestamp()
        home = os.path.expanduser("~")
        runs = os.listdir(os.path.join(home, ".dlmake", "runs"))
        if run_id not in runs:
            raise ValueError(f"Run id {run_id} does not exist")
        if run_id not in RunService.pointers.keys():
            pointer = 0
        else:
            pointer = RunService.pointers[run_id]
        data = {}
        with open(os.path.join(home, ".dlmake", "runs", run_id, "progress.jsonl"), "r") as f:
            for i, line in enumerate(f):
                if i < pointer:
                    continue
                data = json.loads(line)
                break
            pointer += 1
        if data == {}:
            raise KeyError(f"There hasn't been an update to the metrics for run_id {run_id}")
        RunService.pointers[run_id] = pointer
        data["epoch"] = pointer
        return data

    @staticmethod
    def store_epoch_data(run_id: str, epoch: int, data: dict, end: bool, data_source: Literal["metrics", "benchmarks"]):
        if data_source in RunService.buffer[run_id].keys():
            RunService.buffer[run_id][data_source].update(data)
        else:
            RunService.buffer[run_id][data_source] = data
        if end:
            if run_id not in RunService.lengths.keys():
                RunService.lengths[run_id] = 0
            else:
                RunService.lengths[run_id] += 1
            RunService.buffer[run_id]["epoch"] = epoch
            RunService.buffer[run_id]["timestamp"] = datetime.now().timestamp()
            home = os.path.expanduser("~")
            with open(os.path.join(home, ".dlmake", "runs", run_id, "progress.jsonl"), "a") as f:
                f.write(json.dumps(RunService.buffer[run_id]) + "\n")
            RunService.buffer[run_id] = {}

    @staticmethod
    def get_history(run_id: str, since: int):
        RunService.last_request = datetime.now().timestamp()
        if not RunService.exists(run_id):
            raise ValueError(f"run_id {run_id} does not exist.")
        if run_id not in RunService.lengths.keys():
            log_length = 0
        else:
            log_length = RunService.lengths[run_id]
        if since >= log_length:
            raise IndexError("The given initial value for history is larger than the current epoch")
        home = os.path.expanduser("~")
        history = []
        with open(os.path.join(home, ".dlmake", "runs", run_id, "progress.jsonl"), "r") as f:
            i = 0
            for i, line in enumerate(f):
                if i < since:
                    continue
                data = json.loads(line)
                history.append(data)
            RunService.pointers[run_id] = i
        return history

    @staticmethod
    def report_start(run_id: str):
        RunService.buffer[run_id] = {}
        RunService.stopping[run_id] = [False, False]

    @staticmethod
    def realize_stop(run_id: str):
        if run_id in RunService.stopping.keys():
            if RunService.stopping[run_id][0]:
                RunService.stopping[run_id][1] = True
                return {"to_stop": True}
        return {"to_stop": False}

    @staticmethod
    def stop_run(run_id: str):
        RunService.last_request = datetime.now().timestamp()
        if not RunService.exists(run_id):
            raise ValueError(f"run_id {run_id} does not exist.")
        RunService.stopping[run_id][0] = True  # flip signal for stopping
        while not RunService.stopping[run_id][1]:
            continue
        return {"msg": f"Run {run_id} stopped."}

    @staticmethod
    def get_last_request():
        return {"timestamp": RunService.last_request}
