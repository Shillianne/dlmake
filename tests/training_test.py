from dlmake import OnlineDataLoader, Trainer, BaseTransformer, Config
from consumer import Consumer
import multiprocessing as mp
from typing import Literal
import requests
import unittest
import hashlib
import torch
import time
import uuid


class MockDataloader(OnlineDataLoader):
    total_tokens = 100_000_000

    def __init__(
        self,
        config: Config,
        split: Literal["train", "test", "val"],
        min_idx: int,
        max_idx: int,
        rank: int,
        world_size: int,
    ):
        super().__init__(
            config,
            split,
            min_idx,
            max_idx,
            rank,
            world_size,
        )
        self.batch_accum = config.training.tokens_per_epoch // (config.batch_size * config.ctx_size * world_size)
        self.ctx = config.ctx_size
        self.i = 0

    def reset(self):
        self.i = 0

    def resume(self, **state):
        raise NotImplementedError("Not used")

    def __iter__(self):
        return self

    def __next__(self):
        if self.i < self.batch_accum:
            buf = torch.randint(0, 1024, (self.B, self.T + 1))
            X = buf[:, :-1]
            y = buf[:, 1:]
            self.i += 1
            return X, y
        else:
            self.i = 0
            raise StopIteration()


class TrainingTest(unittest.TestCase):
    
    # def test_train_no_loop_no_server(self):
    #     trainer = Trainer(
    #         model=BaseTransformer,
    #         dataloader=MockDataloader,
    #         config_path="tests/configs/training_no_looping_no_server.yaml",
    #         datapath="",
    #         savepath="train",
    #         device=("cuda" if torch.cuda.is_available() else "cpu"),
    #     )
    #     trainer.train()
    #
    # def test_train_loop_no_server(self):
    #     trainer = Trainer(
    #         model=BaseTransformer,
    #         dataloader=MockDataloader,
    #         config_path="tests/configs/training_looping_no_server.yaml",
    #         datapath="",
    #         savepath="train",
    #         device=("cuda" if torch.cuda.is_available() else "cpu"),
    #     )
    #     trainer.train()
    #
    # def test_train_no_loop_server(self):
    #     trainer = Trainer(
    #         model=BaseTransformer,
    #         dataloader=MockDataloader,
    #         config_path="tests/configs/training_no_looping_server.yaml",
    #         datapath="",
    #         savepath="train",
    #         device=("cuda" if torch.cuda.is_available() else "cpu"),
    #     )
    #     trainer.train()
    #
    # def test_train_loop_server(self):
    #     trainer = Trainer(
    #         model=BaseTransformer,
    #         dataloader=MockDataloader,
    #         config_path="tests/configs/training_looping_server.yaml",
    #         datapath="",
    #         savepath="train",
    #         device=("cuda" if torch.cuda.is_available() else "cpu"),
    #     )
    #     trainer.train()
    #
    # def test_train_interrupt(self):
    #     trainer = Trainer(
    #         model=BaseTransformer,
    #         dataloader=MockDataloader,
    #         config_path="tests/configs/training_no_looping_server.yaml",
    #         datapath="",
    #         savepath="train",
    #         device=("cuda" if torch.cuda.is_available() else "cpu"),
    #     )
    #     config = Config.from_yaml("tests/configs/training_no_looping_server.yaml")
    #     h_bytes = trainer.config_hash.to_bytes(max(1, (trainer.config_hash.bit_length() + 8) // 8), byteorder="big", signed=True)
    #     digest = hashlib.sha256(h_bytes).digest()[:16]
    #     h = uuid.UUID(bytes=digest)
    #
    #     ctx = mp.get_context("spawn")
    #     process = ctx.Process(target=trainer.train)
    #     process.start()
    #     print("Waiting for 60 seconds...")
    #     time.sleep(60)
    #     print("Cancelling training.")
    #     response = requests.post(
    #         f"http://{config.training.server.host}:{config.training.server.port}/stop/{h}"
    #     )
    #     self.assertEqual(response.status_code, 200)
    #     process.join()

    def test_train_no_loop_server_consumer(self):
        trainer = Trainer(
            model=BaseTransformer,
            dataloader=MockDataloader,
            config_path="tests/configs/training_no_looping_server.yaml",
            datapath="",
            savepath="train",
            device=("cuda" if torch.cuda.is_available() else "cpu"),
            retrain=True,
        )

        config = Config.from_yaml("tests/configs/training_no_looping_server.yaml")
        consumer = Consumer(config)
        ctx = mp.get_context("spawn")
        process = ctx.Process(target=trainer.train)
        process.start()
        consumer.consume()
        process.join()
