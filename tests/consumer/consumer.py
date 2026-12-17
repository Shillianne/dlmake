from multiprocessing.synchronize import Event
from datetime import datetime
import multiprocessing as mp
from dlmake import Config
import numpy as np
import requests
import time


class Consumer:
    def __init__(self, config: Config):
        self.base_url = f"http://{config.training.server.host}:{config.training.server.port}"

    def consume(self):
        up = False
        while not up:
            try:
                response = requests.get(self.base_url + "/health")
            except requests.exceptions.ConnectionError:
                continue
            else:
                if response.status_code == 200:
                    up = True
        now = datetime.now().timestamp()

        r = requests.get(self.base_url + "/runs")
        runs = r.json()
        idx = np.argmin([abs(now - run["created"]) for run in runs])
        run_id = runs[idx]["run_id"]

        ctx = mp.get_context("spawn")
        stop_event = ctx.Event()
        p1 = ctx.Process(target=self._ping_train_progress, args=(run_id, stop_event))
        p2 = ctx.Process(target=self._ping_mem_usage, args=(stop_event,))
        p3 = ctx.Process(target=self._ping_gpu_usage, args=(stop_event,))
        p1.start()
        p2.start()
        p3.start()

        while True:
            r = requests.get(self.base_url + f"/run/{run_id}")
            if r.status_code != 200:
                stop_event.set()
                p1.join()
                p2.join()
                p3.join()
                raise ValueError(f"Somehow, the run_id {run_id} doesn't exist.")
            status = r.json()
            if status["state"]["crashed"] or status["state"]["stopped"] or status["state"]["finished"]:
                stop_event.set()
                p1.join()
                p2.join()
                p3.join()
                break
            time.sleep(1)

    def _ping_train_progress(self, run_id: str, stop_event: Event):
        while True:
            if stop_event.is_set():
                break
            response = requests.get(self.base_url + f"/run/{run_id}/progress")
            if response.status_code == 425:
                print("There hasn't been an update yet for the training progress.")
            elif response.status_code == 404:
                body = response.json()
                raise ValueError(body["detail"])
            else:
                data = response.json()
                assert isinstance(data, dict)
                print(data)
            time.sleep(1)

    def _ping_mem_usage(self, stop_event: Event):
        while True:
            if stop_event.is_set():
                break
            response = requests.get(self.base_url + "/system/mem_used")
            if response.status_code != 200:
                body = response.json()
                print(f"Couldn't get response from system memory usage with reason: {body['detail']}")
            else:
                data = response.json()
                assert isinstance(data["value"], int), f"Expected type to be int, instead got '{type(data["value"])}' for value of {data['value']}"
            time.sleep(5)

    def _ping_gpu_usage(self, stop_event: Event):
        while True:
            if stop_event.is_set():
                break
            response = requests.get(self.base_url + "/system/gpu_usage")
            if response.status_code != 200:
                body = response.json()
                print(f"Couldn't get response from system memory usage with reason: {body['detail']}")
            else:
                data = response.json()
                assert isinstance(data["value"], int), f"Expected type to be int, instead got '{type(data["value"])}' for value of {data['value']}"
            time.sleep(5)
