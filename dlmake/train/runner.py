from dlmake import Config
import numpy as np
import subprocess
import requests
import time


class Runner:
    def __init__(self, config: Config) -> None:
        self.config = config
        try:
            subprocess.check_output(["nvidia-smi"])
        except FileNotFoundError:
            self.use_gpu = False
        else:
            self.use_gpu = True

    def run_server(self):
        from .server import TrainingServer
        server = TrainingServer(self.config)
        server.run()

    def vram_usage(self):
        while True:
            if self.use_gpu:
                used = sum(list(map(lambda x: int(x.split(" ")[0]), subprocess.check_output([
                    "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"
                ]).decode().split("\n")[:-1])))
            else:
                p1 = subprocess.Popen(["free", "-m"], stdout=subprocess.PIPE)
                p1.wait()
                p2 = subprocess.Popen(["awk", "{print $3}"], stdin=p1.stdout, stdout=subprocess.PIPE)
                p2.wait()
                p3 = subprocess.Popen(["head", "-n", "2"], stdin=p2.stdout, stdout=subprocess.PIPE)
                p3.wait()
                used = int(subprocess.check_output(["tail", "-n", "1"], stdin=p3.stdout).decode().strip())

            requests.post(
                f"http://{self.config.training.server.host}:{self.config.training.server.port}/internal/mem_usage",
                json={"value": used}
            )
            time.sleep(self.config.training.server.vram_heartbeat)

    def post_n_gpus(self):
        if self.use_gpu:
            n = list(map(int, subprocess.check_output([
                "nvidia-smi", "--query-gpu=count", "--format=csv,noheader"
            ]).decode().split("\n")[:-1]))[0]
        else:
            n = 0

        requests.post(
            f"http://{self.config.training.server.host}:{self.config.training.server.port}/static/n_gpus",
            json={"value": n}
        )

    def post_total_memory(self):
        if self.use_gpu:
            n = sum(list(map(lambda x: int(x.split(" ")[0]), subprocess.check_output([
                "nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader"
            ]).decode().split("\n")[:-1])))
        else:
            p1 = subprocess.Popen(["free", "-m"], stdout=subprocess.PIPE)
            p1.wait()
            p2 = subprocess.Popen(["awk", "{print $2}"], stdin=p1.stdout, stdout=subprocess.PIPE)
            p2.wait()
            p3 = subprocess.Popen(["head", "-n", "2"], stdin=p2.stdout, stdout=subprocess.PIPE)
            p3.wait()
            n = int(subprocess.check_output(["tail", "-n", "1"], stdin=p3.stdout).decode().strip())

        requests.post(
            f"http://{self.config.training.server.host}:{self.config.training.server.port}/static/mem_total",
            json={"value": n}
        )

    def gpu_usage(self):
        while True:
            used = np.mean(list(map(lambda x: int(x.split(" ")[0]), subprocess.check_output([
                "nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader"
            ]).decode().split("\n")[:-1])))

            requests.post(
                f"http://{self.config.training.server.host}:{self.config.training.server.port}/internal/gpu_usage",
                json={"value": used}
            )
            time.sleep(self.config.training.server.vram_heartbeat)
