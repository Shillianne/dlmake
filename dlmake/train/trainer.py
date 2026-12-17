from dlmake import Transformer, BaseDataLoader, Config
from .utils import Logger, to_hashable
import torch.multiprocessing as mp
from datetime import datetime
from .runner import Runner
from .worker import Worker
from typing import Type
import subprocess
import requests
import hashlib
import shutil
import torch
import json
import time
import uuid
import os


stats = [
    "train_loss",
    "train_acc",
    "test_loss",
    "test_acc",
    "val_loss",
    "val_acc",
    "norm",
    "tkps",
    "mfu",
    "eta",
    "lr",
    "train_time",
    "test_time",
    "val_time",
    "benchmark_time",
    "train_precision",
    "train_recall",
    "train_specificity",
    "train_f1score",
    "train_perplexity",
    "train_calibration_error",
    "test_precision",
    "test_recall",
    "test_specificity",
    "test_f1score",
    "test_perplexity",
    "test_calibration_error",
    "val_precision",
    "val_recall",
    "val_specificity",
    "val_f1score",
    "val_perplexity",
    "val_calibration_error",
    "test_top5_acc",
    "test_top10_acc",
    "test_top50_acc",
    "val_top5_acc",
    "val_top10_acc",
    "val_top50_acc",
    "test_seqlen_loss",
    "val_seqlen_loss",
]

benchmarks = [
    "hellaswag",
    "arc_easy",
    "arc_challenge",
    "piqa",
    "sciq",
    "winogrande",
    "openbookqa",
    "commonsenseqa",
    "mmlu",
]


class Trainer:
    def __init__(
        self,
        model: Type[Transformer],
        dataloader: Type[BaseDataLoader],
        config_path: str,
        datapath: str,
        savepath: str,
        device: str,
        retrain: bool = False,
        resume: bool = False,
        **kwargs
    ):
        """
        Trainer class for pretraining models.

        Arguments:
            - model (Type[Transformer]): The class of the model to train. Model initialization is handled by the trainer.
            - dataloader (Type[BaseDataLoader]): The class of the dataloader to use. The trainer handles dividing the dataset in splits and shuffling them.
            - config_path (str): The path to configuration file.
            - datapath (str): The path to where the dataset to train on is stored.
            - savepath (str): The path to where the results and metadata of the training process is stored.
            - device (str): The device to use for training.
            - retrain (bool): Whether to retrain an already trained model. This replaces all saved information about the previous model.
            - resume (bool): Whether to resume the training of a model.
        """

        name, ext = os.path.splitext(config_path)
        if ext == ".json":
            config = Config.from_json(config_path)
        elif ext == ".yaml":
            config = Config.from_yaml(config_path)
        else:
            raise ValueError(f"Cannot load configurations in {ext} format.")

        if config.training.server.use_server:
            try:
                from .server import TrainingServer
            except ImportError as e:
                raise ImportError(
                    "Server support requires FastAPI to be installed.\n"
                    "Install the required libraries with: pip install 'dlmake[server]'."
                ) from e
            else:
                self.server = True
        else:
            self.server = False

        self.config = config
        self.name = os.path.basename(name)
        self.model_class = model
        self.datapath = datapath
        self.dataloader = dataloader
        self.savepath = savepath
        self.device = device
        self.models = 1
        self.kwargs = kwargs
        self.retrain = retrain
        self.resume = resume

        try:
            subprocess.check_output(["nvidia-smi"])
        except FileNotFoundError:
            use_gpu = False
        else:
            use_gpu = True

        if use_gpu:
            self.gpu_mib = int(subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader"]
            ).decode().strip().split(" ")[0])  # TODO: revise this value in case of machines with multiple GPUs
            self.gpu_name = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
            ).decode().strip()
        else:
            p1 = subprocess.Popen(["free", "-m"], stdout=subprocess.PIPE)
            p1.wait()
            p2 = subprocess.Popen(["awk", "{print $2}"], stdin=p1.stdout, stdout=subprocess.PIPE)
            p2.wait()
            p3 = subprocess.Popen(["head", "-n", "2"], stdin=p2.stdout, stdout=subprocess.PIPE)
            p3.wait()
            self.gpu_mib = int(subprocess.check_output(["tail", "-n", "1"], stdin=p3.stdout).decode().strip())
            self.gpu_name = ""

        self.config_hash = hash(to_hashable(config.state_dict()))


    def train(self):
        save_name = f"{self.name}"
        if not os.path.exists(self.savepath):
            os.mkdir(self.savepath)
        home = os.path.expanduser("~")
        if not os.path.exists(os.path.join(home, ".dlmake")):
            os.mkdir(os.path.join(home, ".dlmake"))
            os.mkdir(os.path.join(home, ".dlmake", "runs"))

        h_bytes = self.config_hash.to_bytes(max(1, (self.config_hash.bit_length() + 8) // 8), byteorder="big", signed=True)
        digest = hashlib.sha256(h_bytes).digest()[:16]
        h = uuid.UUID(bytes=digest)

        initial_config = {
            "run_id": str(h),
            "created": datetime.now().timestamp(),
            "gpu_name": self.gpu_name,
            "state": {
                "crashed": False,
                "stopped": False,
                "loaded": False,
                "finished": False
            }
        }

        if os.path.exists(os.path.join(home, ".dlmake", "runs", str(h))):
            with open(os.path.join(home, ".dlmake", "runs", str(h), "state.json"), "r") as f:
                data = json.load(f)
            if data["state"]["crashed"]:
                print("A run with this same configuration has crashed before. Change configuration before trying again.")
                print("Finished without training.")
                return
            elif data["state"]["finished"]:
                if not self.retrain:
                    print("A run with this same configuration has been trained and finished. Rerun with 'retrain' enabled in Trainer.")
                    print("Fininshed without training.")
                    return
                else:
                    shutil.rmtree(os.path.join(home, ".dlmake", "runs", str(h)))
                    os.mkdir(os.path.join(home, ".dlmake", "runs", str(h)))
                    with open(os.path.join(home, ".dlmake", "runs", str(h), "state.json"), "w") as f:
                        json.dump(initial_config, f)
                    torch.save(self.config.state_dict(), os.path.join(home, ".dlmake", "runs", str(h), "config.pt"))
                    with open(os.path.join(home, ".dlmake", "runs", str(h), "progress.jsonl"), "w") as f:
                        pass
            elif data["state"]["stopped"]:
                if not self.resume:
                    print("A run with this same configuration has been stopped. To resume it, enable 'resume' in Trainer.")
                    print("Fininshed without training.")
                    return
        else:
            os.mkdir(os.path.join(home, ".dlmake", "runs", str(h)))
            with open(os.path.join(home, ".dlmake", "runs", str(h), "state.json"), "w") as f:
                json.dump(initial_config, f)
            torch.save(self.config.state_dict(), os.path.join(home, ".dlmake", "runs", str(h), "config.pt"))
            with open(os.path.join(home, ".dlmake", "runs", str(h), "progress.jsonl"), "w") as f:
                pass

        if not os.path.exists(os.path.join(self.savepath, save_name)):
            exists = False
            os.mkdir(os.path.join(self.savepath, save_name))
        else:
            exists = True
        logger = Logger(os.path.join(self.savepath, save_name, "log.log"), new=exists)
        self.savepath = os.path.join(self.savepath, save_name)
    
        with torch.device("meta"):
            model = self.model_class(self.config)
            size_mib = sum(p.numel() * p.element_size() for p in model.parameters()) / (8 * 1024 * 1024)

            if size_mib > self.gpu_mib:
                logger.warn(f"The current model requires {size_mib:,} MiB of space for the parameters, but the current GPU only has {self.gpu_mib:,} MiB.")
                logger.warn("Skipping model...")
                return
            del model

        ctx = mp.get_context("spawn")
        stop_event = ctx.Event()
        worker = Worker(
            model_class=self.model_class,
            config=self.config,
            datapath=self.datapath,
            savepath=self.savepath,
            dataloader=self.dataloader,
            model_index=0,
            model_count=self.models,
            device=self.device,
            logger=logger,
            id=h,
            retrain=self.retrain,
            resume=self.resume,
        )
        main2work, work2main = ctx.Pipe(duplex=False)
        p1 = ctx.Process(target=worker.work, args=(work2main, stop_event))
        if self.server:
            runner = Runner(self.config)
            p2 = ctx.Process(target=runner.run_server)
            p2.start()
            logger.log("Waiting for server to start.")
            connected = False
            while not connected:
                try:
                    r = requests.get(
                        f"http://{self.config.training.server.host}:{self.config.training.server.port}/health",
                    )
                except:
                    continue
                else:
                    if r.status_code == 200:
                        logger.log("Detected server. Starting training...")
                        connected = True
            runner.post_n_gpus()
            runner.post_total_memory()
            p3 = ctx.Process(target=runner.vram_usage)
            p3.start()
            if torch.cuda.is_available():
                p4 = ctx.Process(target=runner.gpu_usage)
                p4.start()
            else:
                p4 = None
            self.__report_presence(str(h))
        logger.log(f"Starting run with id {h}")
        p1.start()
        while True:
            content: dict = main2work.recv()
            if self.server:
                r = requests.get(
                    f"http://{self.config.training.server.host}:{self.config.training.server.port}/internal/stop/{h}"
                )
                to_stop = r.json()["to_stop"]
                if content == "end" or to_stop:
                    p3.terminate()  # type: ignore
                    p3.join()  # type: ignore
                    p3.close()  # type: ignore
                    if p4:  # type: ignore
                        p4.terminate()
                        p4.join()
                        p4.close()
                    if to_stop:
                        stop_event.set()
                    p1.join()
                    p1.close()
                    break
                else:
                    if "metrics" in content.keys():
                        response = requests.post(
                            f"http://{self.config.training.server.host}:{self.config.training.server.port}/metrics/update",
                            json=content,
                        )
                    else:
                        response = requests.post(
                            f"http://{self.config.training.server.host}:{self.config.training.server.port}/benchmarks/update",
                            json=content,
                        )

                    if response.status_code != 200:
                        logger.error("Trainer: Couldn't send train metadata to server.")
                        p1.terminate()
                        p1.join()
                        p1.close()
                        p3.terminate()  # type: ignore
                        p3.join()  # type: ignore
                        p3.close()  # type: ignore
                        if p4:  # type: ignore
                            p4.terminate()
                            p4.join()
                            p4.close()
                        break
            else:
                if content == "end":
                    p1.join()
                    break

        print("Ended training loop")
        if self.server:
            last_connection = 0.0
            while True:
                response = requests.get(
                    f"http://{self.config.training.server.host}:{self.config.training.server.port}/internal/last_request"
                )
                if response.status_code != 200:
                    raise ValueError("Something really bad must have happened for this error to appear.")
                body = response.json()
                last_connection = body["timestamp"]
                now = datetime.now().timestamp()
                print(f"Last request made at {last_connection:.4f} (now: {now:.4f})")
                if now - last_connection > self.config.training.server.lifetime_timeout:
                    break
                time.sleep(1.0)
            p2.terminate()  # type: ignore
            p2.join()  # type: ignore
            p2.close()  # type: ignore

    def __report_presence(self, id: str):
        response = requests.post(
            f"http://{self.config.training.server.host}:{self.config.training.server.port}/internal/start/{id}"
        )
        if response.status_code != 200:
            raise ValueError("Could not communicate with server")
