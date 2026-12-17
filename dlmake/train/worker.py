from torch._dynamo.utils import enum_repr

from dlmake import Transformer, Config, BaseDataLoader, SplitGenerator, Benchmark
from torch.distributed import init_process_group, destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
from multiprocessing.connection import Connection
from torch.optim.lr_scheduler import LRScheduler
from multiprocessing.synchronize import Event
from .utils import Logger, progress_factory
from typing import Type, cast, Optional
from .benchmarks import BenchmarkSuite
from .metrics import MetricsSuite
from torch.optim import Optimizer
import torch.distributed as dist
import torch.nn as nn
import torch
import json
import time
import uuid
import os
import re


class Worker:
    def __init__(
        self,
        model_class: Type[Transformer],
        config: Config,
        datapath: str,
        savepath: str,
        dataloader: Type[BaseDataLoader],
        model_index: int,
        model_count: int,
        device: str,
        logger: Logger,
        id: uuid.UUID,
        retrain: bool = False,
        resume: bool = False,
        **kwargs
    ):
        self.saves = 0
        self.model_class = model_class
        self.ddp = int(os.environ.get("RANK", -1)) != -1
        self.device = device
        self.logger = logger
        self.config = config
        self.datapath = datapath
        self.savepath = savepath
        self.dataloader = dataloader
        self.model_index = model_index
        self.model_count = model_count
        self.id = id
        self.retrain = retrain
        self.resume = resume
        self.custom_ff = None
        self.custom_shallow_ff = None
        self.optimizer_class = None
        self.scheduler_class = None
        self.loss_class = None
        self.accuracy_class = None

        self.loss_history: list[torch.Tensor] = []
        self.acc_history: list[torch.Tensor] = []
        self.norm_history: list[torch.Tensor] = []
        self.test_loss: list[torch.Tensor] = []
        self.test_acc: list[torch.Tensor] = []
        self.benchmarks: dict[str, dict[str, list[float]]] = {}
        self.metrics= {}

        for k, v in kwargs.items():
            if k == "optimizer":
                if config.training.optimizer != "custom":
                    logger.warn("A custom optimizer has been provided but, one was already provided in the configuration. Ignoring custom optimizer.")
                    self.optimizer_class = config.training.optimizer
                else:
                    assert issubclass(v, torch.optim.Optimizer), "The custom provided optimizer has to be a subclass of 'Optimizer'."
                    self.optimizer_class = v
            elif k == "scheduler":
                if config.training.scheduler != "custom":
                    logger.warn("A custom learning rate scheduler has been provided, but one was already provided in the configuration. Ignoring custom scheduler.")
                    self.scheduler_class = config.training.scheduler
                else:
                    assert issubclass(v, torch.optim.lr_scheduler.LRScheduler), "The custom provided scheduler has to be a subclass of 'LRScheduler'."
                    self.scheduler_class = v
            elif k == "loss":
                if config.training.loss != "custom":
                    logger.warn("A custom loss function has been provided, but one was already provided in the configuration. Ignoring custom loss.")
                    self.loss_class = config.training.loss
                else:
                    assert issubclass(v, nn.Module), "The custom provided loss has to be a subclass of 'nn.Module'."
                    self.loss_class = v
            elif k == "accuracy":
                if config.training.accuracy != "custom":
                    logger.warn("A custom accuracy function has been provided, but one was already provided in the configuration. Ignoring custom accuracy.")
                    self.accuracy_class = config.training.accuracy
                else:
                    assert issubclass(v, nn.Module), "The custom provided accuracy has to be a subclass of 'nn.Module'."
                    self.accuracy_class = v
            elif k == "ff":
                if config.feed_forward.ff != "custom":
                    logger.warn("A custom Feed Forward network has been provided, but one was already provided in the configuration. Ignoring custom Feed Forward network.")
                else:
                    assert issubclass(v, nn.Module), "The cusom provided Feed Forward network has to be a subclass of 'nn.Module'."
                    self.custom_ff = v
            elif k == "shallow_ff":
                if config.feed_forward.shallow_ff != "custom":
                    logger.warn("A custom Shallow Feed Forward network has been provided, but one was already provided in the configuration. Ignoring custom Shallow Feed Forward network.")
                else:
                    assert issubclass(v, nn.Module), "The cusom provided Shallow Feed Forward network has to be a subclass of 'nn.Module'."
                    self.custom_shallow_ff = v

    def __init_model(self):
        try:
            model = self.model_class(self.config, ff=self.custom_ff, shallow_ff=self.custom_shallow_ff)
            model.to(self.device)
            if self.config.training.compile:
                self.logger.log("Starting model compilation...")
                model = cast(Transformer, torch.compile(model))
                self.logger.log("Finished model compilation.")
            if self.ddp:
                ddp_holder = DDP(model, device_ids=[self.ddp_local_rank])
                model = cast(Transformer, ddp_holder.module)
        except torch.cuda.OutOfMemoryError:
            self.logger.error("Couldn't allocate enough memory for the model")
            torch.cuda.empty_cache()
            return None
        else:
            return model

    def __train(self, pipe: Connection, stop_event: Event, model: Transformer):
        acc_time = 0
        running_mfu = 1.0
        t = 1000 if self.config.training.logging.time_precision == "ms" else 1
        train_size = self.config.training.train_size
        test_size = self.config.training.test_size
        train_print_f = progress_factory(self.config.training.logging, split="train")
        test_print_f = progress_factory(self.config.training.logging, split="test")
        test_rate = self.config.training.test_rate if self.config.training.test_rate is not None else 100
        val_rate = self.config.training.val_rate if self.config.training.val_rate is not None else 0
        if self.resume:
            (model,
             optimizer,
             scheduler,
             train_dataloader,
             test_dataloader,
             val_dataloader,
             val_print_f,
             epoch) = self.__load(pipe)
        else:
            if self.config.training.use_val:
                val_print_f = progress_factory(self.config.training.logging, split="val")
                if self.dataloader.online:
                    train_dataloader, test_dataloader, val_dataloader = SplitGenerator(
                        use_val=True,
                        dataloader=self.dataloader,
                        online=True,
                        train_size=train_size,
                        test_size=test_size
                    ).generate_splits(
                        config=self.config,
                        rank=self.ddp_rank,
                        world_size=self.ddp_world_size,
                        total_tokens=self.dataloader.total_tokens
                    )
                else:
                    train_dataloader, test_dataloader, val_dataloader = SplitGenerator(
                        use_val=True,
                        dataloader=self.dataloader,
                        online=False,
                        train_size=train_size,
                        test_size=test_size
                    ).generate_splits(
                        config=self.config,
                        rank=self.ddp_rank,
                        world_size=self.ddp_world_size,
                        data_path=self.datapath,
                    )
            else:
                val_dataloader = None
                val_print_f = None
                if self.dataloader.online:
                    train_dataloader, test_dataloader = SplitGenerator(
                        use_val=False,
                        dataloader=self.dataloader,
                        online=True,
                        train_size=train_size,
                        test_size=test_size
                    ).generate_splits(
                        config=self.config,
                        rank=self.ddp_rank,
                        world_size=self.ddp_world_size,
                        total_tokens=self.dataloader.total_tokens
                    )
                else:
                    train_dataloader, test_dataloader = SplitGenerator(
                        use_val=False,
                        dataloader=self.dataloader,
                        online=False,
                        train_size=train_size,
                        test_size=test_size
                    ).generate_splits(
                        config=self.config,
                        rank=self.ddp_rank,
                        world_size=self.ddp_world_size,
                        data_path=self.datapath,
                    ) 
            optimizer = model.configure_parameters(weight_decay=0.1, lr=6e-4, device=self.device, custom_optim=self.optimizer_class)
            if self.config.training.scheduler == "custom":
                assert self.scheduler_class is not None, "A custom scheduler wasn't provided even though the configuration claimed it so."
                scheduler = self.scheduler_class(optimizer)
            else:
                scheduler = self.config.training.scheduler(optimizer, **self.config.training.scheduler_options.__dict__)

        if self.config.training.loss == "custom":
            assert self.loss_class is not None, "A custom loss wasn't provided even though the configuration claimed it so."
            loss_fn = self.loss_class()
        else:
            loss_fn = self.config.training.loss(**self.config.training.loss_options.__dict__)
        if self.config.training.accuracy == "custom":
            assert self.accuracy_class is not None, "A custom accuracy wasn't provided even though the configuration claimed it so."
            if self.accuracy_class.__name__ == "Accuracy":
                accuracy = self.accuracy_class(task="multiclass", num_classes=self.config.vocab_size)
            else:
                accuracy = self.accuracy_class(self.config)
        else:
            if self.config.training.accuracy.__name__ == "Accuracy":
                accuracy = self.config.training.accuracy(task="multiclass", num_classes=self.config.vocab_size)
            else:
                accuracy = self.config.training.accuracy(self.config)
        accuracy.to(self.device)
        metrics_suite = MetricsSuite(self.config)
        metrics_suite.to(self.device)
        benchmark_rate = self.config.training.benchmark_rate
        benchmark_suite = BenchmarkSuite(
            self.config,
            self.savepath,
            self.device,
            loss_fn.__class__,
        )
        benchmark_suite.prepare()
        val_loss = None
        val_acc = None
        seconds = 0

        try:
            for epoch in range(self.config.training.train_epochs):
                last_epoch = (epoch == self.config.training.train_epochs - 1)

                if self.master_process and stop_event.is_set():
                    self.__save(
                        model,
                        epoch,
                        train_dataloader,
                        test_dataloader,
                        val_dataloader,
                        optimizer,
                        scheduler,
                        val_loss,
                        val_acc
                    )
                    return

                test_start = time.time()
                if (epoch % test_rate == 0 or last_epoch):
                    # model.eval()
                    total_metrics: dict[str, torch.Tensor] = {}
                    if self.config.training.logging.metrics.seqlen_loss:
                        ctx_sizes = torch.linspace(0, self.config.ctx_size, 8 + 1)[1:].to(torch.long)
                        total_seqlen_loss = {i.item(): torch.tensor(0., device=self.device) for i in ctx_sizes}
                    else:
                        ctx_sizes = None
                        total_seqlen_loss = None
                    with torch.inference_mode():
                        test_loss = torch.tensor(0., device=self.device)
                        if self.config.use_looping:
                            test_acc = torch.zeros(self.config.looping.n_max_loops, device=self.device)
                        else:
                            test_acc = torch.tensor(0., device=self.device)
                        i = 0
                        for i, data in enumerate(test_dataloader):
                            gpu_data = [v.to(self.device) if i != len(data) - 1 else v.to(self.device).contiguous() for i, v in enumerate(data)]
                            if total_seqlen_loss is not None and ctx_sizes is not None:
                                seqlen_loss = {i.item(): torch.tensor(0., device=self.device) for i in ctx_sizes}
                            else:
                                seqlen_loss = None
                            with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
                                logits: torch.Tensor = model(*gpu_data[:-1])
                                if self.config.use_looping:
                                    loss: torch.Tensor = loss_fn(
                                        logits, 
                                        gpu_data[-1],
                                        model.unnormalized,
                                    )
                                else:
                                    loss: torch.Tensor = loss_fn(logits.view(-1, logits.shape[-1]), gpu_data[-1].view(-1))
                                if seqlen_loss is not None and ctx_sizes is not None:
                                    for ctx in ctx_sizes:
                                        seqlen_data = [v[:, -ctx.item():].contiguous() for v in gpu_data]
                                        seqlen_logits = model(*seqlen_data[:-1])
                                        if self.config.use_looping:
                                            seqlen_loss[ctx.item()] = loss_fn(
                                                seqlen_logits, 
                                                seqlen_data[-1],
                                                model.unnormalized,
                                            ) / self.limit
                                        else:
                                            seqlen_loss[ctx.item()] = loss_fn(seqlen_logits.view(-1, logits.shape[-1]), seqlen_data[-1].view(-1)) / self.limit

                            loss /= self.limit
                            if total_seqlen_loss is not None and seqlen_loss is not None:
                                total_seqlen_loss = {k: v + seqlen_loss[k] for k, v in total_seqlen_loss.items()}
                            if self.config.use_looping:
                                acc: torch.Tensor = accuracy(logits, gpu_data[-1])
                            else:
                                acc: torch.Tensor = accuracy(logits.view(-1, logits.shape[-1]), gpu_data[-1].view(-1))
                            test_loss += loss.detach()
                            test_acc += acc.detach()
                            if self.config.use_looping:
                                metrics = {}
                                for i, logit in enumerate(logits):
                                    metric = metrics_suite(logit.view(-1, logit.shape[-1]), gpu_data[-1].view(-1), "test")
                                    metrics.update({"_".join(["test", f"loop{i}", k.split("_")[-1]]): v for k, v in metric.items()})
                            else:
                                metrics = metrics_suite(logits.view(-1, logits.shape[-1]),  gpu_data[-1].view(-1), "test")
                            total_metrics = {k: v + metrics[k] for k, v in total_metrics.items()}
                        test_acc /= (i + 1)
                        total_metrics = {k: v / (i + 1) for k, v in total_metrics.items()}
                        if self.ddp:
                            dist.all_reduce(test_loss)
                        if self.master_process:
                            self.logger.log(test_print_f(loss=test_loss.item(), acc=test_acc, looping=self.config.use_looping))

                    self.test_loss.append(test_loss.cpu())
                    self.test_acc.append(test_acc.cpu())

                    if self.master_process:
                        for k, v in total_metrics.items():
                            if k not in self.metrics.keys():
                                self.metrics[k] = [v.item()]
                            else:
                                self.metrics[k].append(v.item())

                        obj = {"run_id": str(self.id), "epoch": epoch, "metrics": {}, "end": False}
                        obj["metrics"] = {
                            "test_loss": test_loss.item(),
                            "test_acc": [test_acc.item()] if not self.config.use_looping else test_acc.tolist(),
                        }
                        if total_seqlen_loss is not None:
                            obj["metrics"].update({"test_seqlen_loss": {k: v.item() for k, v in total_seqlen_loss.items()}})
                            if "test_seqlen_loss" not in self.metrics.keys():
                                self.metrics["test_seqlen_loss"] = {k: [v.item()] for k, v in total_seqlen_loss.items()}
                            else:
                                for k, v in total_seqlen_loss.items():
                                    self.metrics["test_seqlen_loss"][k].append(v.item())
                        obj["metrics"].update(total_metrics)
                        pipe.send(obj)

                test_time = time.time() - test_start
                val_start = time.time()

                if self.config.training.use_val and (epoch % val_rate == 0 or last_epoch):
                    assert val_dataloader is not None
                    assert val_print_f is not None
                    total_metrics: dict[str, torch.Tensor] = {}
                    if self.config.training.logging.metrics.seqlen_loss:
                        ctx_sizes = torch.linspace(0, self.config.ctx_size, 8 + 1)[1:].to(torch.long)
                        total_seqlen_loss = {i.item(): torch.tensor(0., device=self.device) for i in ctx_sizes}
                    else:
                        ctx_sizes = None
                        total_seqlen_loss = None
                    # model.eval()
                    with torch.inference_mode():
                        val_loss = torch.tensor(0., device=self.device)
                        if self.config.use_looping:
                            val_acc = torch.zeros(self.config.looping.n_max_loops, device=self.device)
                        else:
                            val_acc = torch.tensor(0., device=self.device)
                        i = 0
                        for i, data in enumerate(val_dataloader):
                            gpu_data = [v.to(self.device) if i != len(data) - 1 else v.to(self.device).contiguous() for i, v in enumerate(data)]
                            if total_seqlen_loss is not None and ctx_sizes is not None:
                                seqlen_loss = {i.item(): torch.tensor(0., device=self.device) for i in ctx_sizes}
                            else:
                                seqlen_loss = None
                            with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
                                logits: torch.Tensor = model(*gpu_data[:-1])
                                if self.config.use_looping:
                                    loss: torch.Tensor = loss_fn(
                                        logits, 
                                        gpu_data[-1],
                                        model.unnormalized,
                                    )
                                else:
                                    loss: torch.Tensor = loss_fn(logits.view(-1, logits.shape[-1]), gpu_data[-1].view(-1))
                                if seqlen_loss is not None and ctx_sizes is not None:
                                    for ctx in ctx_sizes:
                                        seqlen_data = [v[:, -ctx.item():].contiguous() for v in gpu_data]
                                        seqlen_logits = model(*seqlen_data[:-1])
                                        if self.config.use_looping:
                                            seqlen_loss[ctx.item()] = loss_fn(
                                                seqlen_logits, 
                                                seqlen_data[-1],
                                                model.unnormalized,
                                            ) / self.limit
                                        else:
                                            seqlen_loss[ctx.item()] = loss_fn(seqlen_logits.view(-1, logits.shape[-1]), seqlen_data[-1].view(-1)) / self.limit

                            loss /= self.limit
                            if total_seqlen_loss is not None and seqlen_loss is not None:
                                total_seqlen_loss = {k: v + seqlen_loss[k] for k, v in total_seqlen_loss.items()}
                            if self.config.use_looping:
                                acc: torch.Tensor = accuracy(logits, gpu_data[-1])
                            else:
                                acc: torch.Tensor = accuracy(logits.view(-1, logits.shape[-1]), gpu_data[-1].view(-1))
                            val_loss += loss.detach()
                            val_acc += acc.detach()
                            if self.config.use_looping:
                                metrics = {}
                                for i, logit in enumerate(logits):
                                    metric = metrics_suite(logit.view(-1, logit.shape[-1]), gpu_data[-1].view(-1), "val")
                                    metrics.update({"_".join(["val", f"loop{i}", k.split("_")[-1]]): v for k, v in metric.items()})
                            else:
                                metrics = metrics_suite(logits.view(-1, logits.shape[-1]),  gpu_data[-1].view(-1), "val")
                            total_metrics = {k: v + metrics[k] for k, v in total_metrics.items()}
                        val_acc /= (i + 1)
                        total_metrics = {k: v / (i + 1) for k, v in total_metrics.items()}
                        if self.ddp:
                            dist.all_reduce(val_loss, op=dist.ReduceOp.AVG)
                        if self.master_process:
                            self.logger.log(val_print_f(loss=val_loss.item(), acc=val_acc, looping=self.config.use_looping))

                    if self.master_process:
                        for k, v in total_metrics.items():
                            if k not in self.metrics.keys():
                                self.metrics[k] = [v.item()]
                            else:
                                self.metrics[k].append(v.item())
                                
                        obj = {"run_id": str(self.id), "epoch": epoch, "metrics": {}, "end": False}
                        obj["metrics"] = {
                            "val_loss": val_loss.item(),
                            "val_acc": [val_acc.item()] if not self.config.use_looping else val_acc.tolist(),
                        }
                        if total_seqlen_loss is not None:
                            obj["metrics"].update({"val_seqlen_loss": {k: v.item() for k, v in total_seqlen_loss.items()}})
                            if "val_seqlen_loss" not in self.metrics.keys():
                                self.metrics["val_seqlen_loss"] = {k: [v.item()] for k, v in total_seqlen_loss.items()}
                            else:
                                for k, v in total_seqlen_loss.items():
                                    self.metrics["val_seqlen_loss"][k].append(v.item())
                        obj["metrics"].update(total_metrics)
                        pipe.send(obj)
                else:
                    val_loss = None
                    val_acc = None

                val_time = time.time() - val_start
                train_start = time.time()

                losses = torch.tensor(0., device=self.device)
                if self.config.use_looping:
                    accs = torch.zeros(self.config.looping.n_max_loops, device=self.device)
                    unnormalized = torch.zeros(self.config.looping.n_max_loops, self.config.batch_size, self.config.ctx_size, 1, device=self.device)
                else:
                    unnormalized = torch.tensor(0.)
                    accs = torch.tensor(0., device=self.device)
                total = 0
                total_metrics: dict[str, torch.Tensor] = {}
                model.train()
                optimizer.zero_grad()

                for i, data in enumerate(train_dataloader):
                    gpu_data = [v.to(self.device) if i != len(data) - 1 else v.to(self.device).contiguous() for i, v in enumerate(data)]
                    if self.ddp:
                        setattr(model.inner, "require_backward_grad_sync", (i == self.limit - 1))
                    with torch.autocast(device_type=self.device, dtype=torch.bfloat16):
                        y_preds: torch.Tensor = model(*gpu_data[:-1])
                        if self.config.use_looping:
                            loss: torch.Tensor = loss_fn(
                                y_preds,
                                gpu_data[-1],
                                model.unnormalized,
                            )
                        else:
                            loss: torch.Tensor = loss_fn(y_preds.view(-1, y_preds.shape[-1]), gpu_data[-1].view(-1))
                    if self.config.use_looping:
                        unnormalized += model.unnormalized.detach()  # type: ignore
                    loss /= self.limit
                    losses += loss.detach()
                    if self.config.use_looping:
                        acc: torch.Tensor = accuracy(y_preds, gpu_data[-1])
                    else:
                        acc: torch.Tensor = accuracy(y_preds.view(-1, y_preds.shape[-1]), gpu_data[-1].view(-1))
                    accs += acc.detach()
                    if self.config.use_looping:
                        metrics = {}
                        for i, pred in enumerate(y_preds):
                            metric = metrics_suite(pred.view(-1, pred.shape[-1]), gpu_data[-1].view(-1), "train")
                            metrics.update({"_".join(["train", f"loop{i}", k.split("_")[-1]]): v for k, v in metric.items()})
                    else:
                        metrics = metrics_suite(y_preds.view(-1, y_preds.shape[-1]),  gpu_data[-1].view(-1), "train")
                    total_metrics = {k: v + metrics[k] for k, v in total_metrics.items()}
                    loss.backward()
                    total = i
                if self.ddp:
                    dist.all_reduce(losses, op=dist.ReduceOp.AVG)
                norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                if self.device == "cuda":
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()

                train_time = time.time() - train_start
                tok_per_sec = (train_dataloader.B * train_dataloader.T * self.limit * self.ddp_world_size) / train_time
                mfu = model.estimate_mfu(self.config.batch_size * self.limit, train_time)
                running_mfu = mfu if running_mfu == -1.0 else 0.9 * running_mfu + 0.1 * mfu
                lr = scheduler.get_last_lr()[0]
                self.loss_history.append(losses.cpu())
                self.acc_history.append(accs.cpu())
                self.norm_history.append(norm.cpu())
                
                accs /= (total + 1)
                total_metrics = {k: v / (total + 1) for k, v in total_metrics.items()}
                if self.config.use_looping:
                    unnormalized /= (total + 1)
                if self.config.training.logging.verbose and self.master_process:
                    self.logger.log(train_print_f(
                        loss=losses, 
                        acc=accs,
                        epoch=epoch + 1,
                        total_epochs=self.config.training.train_epochs,
                        cur_model=self.model_index,
                        total_models=self.model_count,
                        lr=lr,
                        norm=norm,
                        mfu=running_mfu,
                        time=train_time,
                        scale=t,
                        tokens=tok_per_sec,
                        eta=seconds,
                        looping=self.config.use_looping,
                    ))

                benchmark_start = time.time()
                if benchmark_rate is not None and (epoch % benchmark_rate == 0 or last_epoch):
                    if self.config.training.logging.verbose:
                        self.logger.log("Starting benchmark evaluation...")
                    with torch.inference_mode():
                        results = benchmark_suite.evaluate(model)
                    for k, v in results.items():
                        if k not in self.benchmarks.keys():
                            self.benchmarks[k] = {"acc": [v[0]], "acc_norm": [v[1]]}
                        else:
                            self.benchmarks[k]["acc"].append(v[0])
                            self.benchmarks[k]["acc_norm"].append(v[1])
                    if self.config.training.logging.verbose:
                        s = ""
                        for i, (k, v) in enumerate(results.items()):
                            s += f"{k.capitalize()}: {v[1] * 100:.2f}%"
                            if i < len(results) - 1:
                                s += " | "
                        self.logger.log(s)
                    
                    obj = {"run_id": str(self.id), "epoch": epoch, "benchmarks": results, "end": False}
                    pipe.send(obj)
                benchmark_time = time.time() - benchmark_start


                acc_time += (test_time + val_time + train_time + benchmark_time)
                seconds = (acc_time / (epoch + 1)) * self.config.training.train_epochs - acc_time  # expectation - evidence


                if self.master_process:
                    for k, v in total_metrics.items():
                        if k not in self.metrics.keys():
                            self.metrics[k] = [v.item()]
                        else:
                            self.metrics[k].append(v.item())

                    obj = {"run_id": str(self.id), "epoch": epoch, "metrics": {}, "end": True}
                    obj["metrics"] = {
                        "train_loss": losses.item(),
                        "train_acc": [accs.item()] if not self.config.use_looping else accs.tolist(),
                    }
                    if self.config.use_looping and self.config.training.logging.metrics.loop_exit_probs:
                        obj["metrics"].update({"loop_exit_probs": unnormalized.tolist()})
                        if "loop_exit_probs" not in self.metrics.keys():
                            self.metrics["loop_exit_probs"] = [unnormalized.cpu()]
                        else:
                            self.metrics["loop_exit_probs"].append(unnormalized.cpu())
                    if self.config.training.logging.metrics.lr:
                        obj["metrics"].update({"lr": lr})
                    if self.config.training.logging.metrics.norm:
                        obj["metrics"].update({"norm": norm.item()})
                    if self.config.training.logging.metrics.tok:
                        obj["metrics"].update({"tokps": tok_per_sec})
                    if self.config.training.logging.metrics.mfu:
                        obj["metrics"].update({"mfu": running_mfu})
                    if self.config.training.logging.metrics.eta:
                        obj["metrics"].update({"eta": seconds})
                    if self.config.training.logging.metrics.time:
                        obj["metrics"].update({"train_time": train_time})
                        obj["metrics"].update({"test_time": test_time})
                        obj["metrics"].update({"val_time": val_time})
                        obj["metrics"].update({"benchmark_time": benchmark_time})
                        for k, v in zip(["train_time", "test_time", "val_time", "benchmark_time"], [train_time, test_time, val_time, benchmark_time]):
                            if k not in self.metrics.keys():
                                self.metrics[k] = [v]
                            else:
                                self.metrics[k].append(v)
                    obj["metrics"].update(total_metrics)
                    pipe.send(obj)
                
                if epoch % self.config.training.checkpoint_rate == 0 and self.master_process:
                    self.__save(
                        model,
                        epoch + 1,
                        train_dataloader,
                        test_dataloader,
                        val_dataloader,
                        optimizer,
                        scheduler,
                        val_loss,
                        val_acc
                    )

            if self.master_process:
                self.__save(
                    model,
                    self.config.training.train_epochs,
                    train_dataloader,
                    test_dataloader,
                    val_dataloader,
                    optimizer,
                    scheduler,
                    val_loss,
                    val_acc
                )

        except torch.cuda.OutOfMemoryError as e:
            result = re.search(r"([\.\d]+)\sGiB", str(e))
            if result is not None and len(result.groups()) != 0:
                self.logger.error(
                    f"Ran out of CUDA memory on model [{self.model_index + 1:>{len(str(self.model_count))}}/{self.model_count}]. Tried to allocate {float(result.groups()[0])} GiB."
                )
            else:
                self.logger.error(
                    f"Ran out of CUDA memory on model [{self.model_index + 1:>{len(str(self.model_count))}}/{self.model_count}]."
                )
            with open(os.path.join(os.path.expanduser("~"), ".dlmake", "runs", str(self.id), "state.json"), "r") as f:
                state = json.load(f)
            with open(os.path.join(os.path.expanduser("~"), ".dlmake", "runs", str(self.id), "state.json"), "w") as f:
                state["state"] = {
                    "crashed": True,
                    "loaded": False,
                    "stopped": False,
                    "finished": False,
                }
                json.dump(state, f)
        else:
            self.logger.log(
                f"Finished training model [{self.model_index + 1:>{len(str(self.model_count))}}/{self.model_count}]."
            )
            with open(os.path.join(os.path.expanduser("~"), ".dlmake", "runs", str(self.id), "state.json"), "r") as f:
                state = json.load(f)
            with open(os.path.join(os.path.expanduser("~"), ".dlmake", "runs", str(self.id), "state.json"), "w") as f:
                state["state"] = {
                    "crashed": False,
                    "loaded": False,
                    "stopped": False,
                    "finished": True,
                }
                json.dump(state, f)
        finally:
            if self.ddp:
                destroy_process_group()
            if hasattr(train_dataloader, "producer"):
                train_dataloader.producer.close()
            if hasattr(test_dataloader, "producer"):
                test_dataloader.producer.close()
            if val_dataloader is not None and hasattr(train_dataloader, "producer"):
                val_dataloader.producer.close()
            pipe.send("end")


    def work(self, pipe: Connection, stop_event: Event):
        if self.ddp:
            assert torch.cuda.is_available(), "Cannot run DDP on CPU"
            init_process_group(backend="nccl")
            self.ddp_rank = int(os.environ["RANK"])
            self.ddp_local_rank = int(os.environ["LOCAL_RANK"])
            self.ddp_world_size = int(os.environ["WORLD_SIZE"])
            self.device = f"cuda:{self.ddp_local_rank}"
            torch.cuda.set_device(self.device)
            self.master_process = self.ddp_rank == 0
        else:
            self.ddp_rank = 0
            self.ddp_local_rank = 0
            self.ddp_world_size = 1
            self.master_process = True
            if self.device == "cuda" and torch.cuda.is_available():
                self.device = "cuda"
            elif self.device == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        self.logger.log(f"Running on device: {self.device}")
        
        model = self.__init_model()
        if model is None:
            with open(os.path.join(os.path.expanduser("~"), ".dlmake", "runs", str(self.id), "state.json"), "r") as f:
                state = json.load(f)
            with open(os.path.join(os.path.expanduser("~"), ".dlmake", "runs", str(self.id), "state.json"), "w") as f:
                state["state"] = {
                    "crashed": True,
                    "loaded": False,
                    "stopped": False,
                    "finished": False,
                }
                json.dump(state, f)
            pipe.send("end")
            return
        else:
            with open(os.path.join(os.path.expanduser("~"), ".dlmake", "runs", str(self.id), "state.json"), "r") as f:
                state = json.load(f)
            with open(os.path.join(os.path.expanduser("~"), ".dlmake", "runs", str(self.id), "state.json"), "w") as f:
                state["state"] = {
                    "crashed": False,
                    "loaded": True,
                    "stopped": False,
                    "finished": False,
                }
                json.dump(state, f)

        assert isinstance(model.blocks, nn.ModuleList)
        self.logger.log(
            f"Using attention method: {model.blocks[0].attn.__class__.__name__}"
        )
        self.limit = self.config.training.tokens_per_epoch // (
            self.config.batch_size * self.config.ctx_size * self.ddp_world_size
        )

        self.__train(pipe, stop_event, model)

    def __save(
        self,
        model: Transformer,
        epoch: int,
        train_dataloader: BaseDataLoader,
        test_dataloader: BaseDataLoader,
        val_dataloader: Optional[BaseDataLoader],
        optimizer: Optimizer,
        scheduler: LRScheduler,
        val_loss: Optional[torch.Tensor],
        val_acc: Optional[torch.Tensor],
    ):
        meta = {}
        meta['EPOCH'] = epoch
        if self.config.training.use_val:
            meta["LOADER"] = {
                "train": train_dataloader.__dict__,
                "test": test_dataloader.__dict__,
                "val": val_dataloader.__dict__,
            }
            meta["VAL_LOSS"] = val_loss
            meta["VAL_ACC"] = val_acc
        else:
            meta["LOADER"] = {
                "train": train_dataloader.__dict__,
                "test": test_dataloader.__dict__,
            }
        meta["OPTIM"] = optimizer.state_dict()
        meta["SCHEDULER"] = scheduler.state_dict()
        meta["CONFIG"] = self.config.state_dict()
        meta["L_HISTORY"] = self.loss_history
        meta["A_HISTORY"] = self.acc_history
        meta["N_HISTORY"] = self.norm_history
        meta["TEST_LOSS"] = self.test_loss
        meta["TEST_ACC"] = self.test_acc
        meta["BENCHMARKS"] = self.benchmarks
        meta["METRICS"] = self.metrics
        if not self.config.training.save_history:
            torch.save(model.state_dict(), os.path.join(self.savepath, 'snapshot.pth'))
        else:
            torch.save(model.state_dict(), os.path.join(self.savepath, "history", f"snapshot_{self.saves:>03}.pth"))
            self.saves += 1
        torch.save(meta, os.path.join(self.savepath, 'metadata.pth'))
        self.logger.log("Saved snapshot of the model.")

    def __load(
        self,
        pipe: Connection,
    ):
        state_dict = torch.load(os.path.join(self.savepath, "snapshot.pth"))
        with torch.device("meta"):
            model = self.__init_model()
            if model is None:
                pipe.send("end")
                raise MemoryError("Couldn't reconstruct the model")
        if "_orig_mod" in list(state_dict.keys())[0]:
            model.load_state_dict({".".join(k.split(".")[1:]): v for k, v in state_dict.items()})
        else:
            model.load_state_dict(state_dict)
        metadata = torch.load(os.path.join(self.savepath, "metadata.pth"), weights_only=False)
        self.loss_history = metadata["L_HISTORY"]
        self.acc_history = metadata["A_HISTORY"]
        self.norm_history = metadata["N_HISTORY"]
        self.test_loss = metadata["TEST_LOSS"]
        self.test_acc = metadata["TEST_ACC"]
        self.benchmarks = metadata["BENCHMARKS"]
        self.metrics = metadata["METRICS"]
        if self.config.training.use_val:
            val_print_f = progress_factory(self.config.training.logging, split="val")
            if self.dataloader.online:
                train_dataloader, test_dataloader, val_dataloader = SplitGenerator(
                    use_val=True,
                    dataloader=self.dataloader,
                    online=True,
                    train_size=self.config.training.train_size,
                    test_size=self.config.training.test_size,
                ).generate_splits(
                    config=self.config,
                    rank=self.ddp_rank,
                    world_size=self.ddp_world_size,
                    total_tokens=self.dataloader.total_tokens
                )
            else:
                train_dataloader, test_dataloader, val_dataloader = SplitGenerator(
                    use_val=True,
                    dataloader=self.dataloader,
                    online=False,
                    train_size=self.config.training.train_size,
                    test_size=self.config.training.test_size,
                ).generate_splits(
                    config=self.config,
                    rank=self.ddp_rank,
                    world_size=self.ddp_world_size,
                    data_path=self.datapath,
                )
        else:
            val_dataloader = None
            val_print_f = None
            if self.dataloader.online:
                train_dataloader, test_dataloader = SplitGenerator(
                    use_val=False,
                    dataloader=self.dataloader,
                    online=True,
                    train_size=self.config.training.train_size,
                    test_size=self.config.training.test_size,
                ).generate_splits(
                    config=self.config,
                    rank=self.ddp_rank,
                    world_size=self.ddp_world_size,
                    total_tokens=self.dataloader.total_tokens
                )
            else:
                train_dataloader, test_dataloader = SplitGenerator(
                    use_val=False,
                    dataloader=self.dataloader,
                    online=False,
                    train_size=self.config.training.train_size,
                    test_size=self.config.training.test_size,
                ).generate_splits(
                    config=self.config,
                    rank=self.ddp_rank,
                    world_size=self.ddp_world_size,
                    data_path=self.datapath,
                )
        [setattr(train_dataloader, k, v) for k, v in metadata["LOADER"]["train"]]
        [setattr(test_dataloader, k, v) for k, v in metadata["LOADER"]["test"]]
        if val_dataloader is not None:
            [setattr(val_dataloader, k, v) for k, v in metadata["LOADER"]["val"]]
        optimizer = model.configure_parameters(weight_decay=0.1, lr=6e-4, device=self.device, custom_optim=self.optimizer_class)
        if self.config.training.scheduler == "custom":
            assert self.scheduler_class is not None, "A custom scheduler wasn't provided even though the configuration claimed it so."
            scheduler = self.scheduler_class(optimizer)
        else:
            scheduler = self.config.training.scheduler(optimizer, **self.config.training.scheduler_options.__dict__)
        scheduler.load_state_dict(metadata["SCHEDULER"])
        optimizer.load_state_dict(metadata["OPTIM"])
        epoch = metadata["EPOCHS"]
        return model, optimizer, scheduler, train_dataloader, test_dataloader, val_dataloader, val_print_f, epoch
