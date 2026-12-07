from dlmake import Config, BaseTransformer 
from dlmake import (
    HellaSwag,
    ARCEasy,
    ARCChallenge,
    PIQA,
    SciQ,
    Winogrande,
    OpenBookQA,
    CommonSenseQA,
    MMLU,
)
import torch.nn as nn
import tiktoken
import unittest
import torch
import os


class BenchmarkTest(unittest.TestCase):
    
    def test_hellaswag(self):
        config = Config.from_yaml("tests/configs/benchmark_model.yaml")
        model = BaseTransformer(config)
        tokenizer = tiktoken.get_encoding("gpt2")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        loss_fn = nn.CrossEntropyLoss(reduction="none")
        benchmark = HellaSwag(config, os.path.join(os.getcwd(), "train", "benchmark_model"), device, tokenizer)
        benchmark.prepare()
        benchmark(model, loss_fn)

    def test_arc_easy(self):
        config = Config.from_yaml("tests/configs/benchmark_model.yaml")
        model = BaseTransformer(config)
        tokenizer = tiktoken.get_encoding("gpt2")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        loss_fn = nn.CrossEntropyLoss(reduction="none")
        benchmark = ARCEasy(config, os.path.join(os.getcwd(), "train", "benchmark_model"), device, tokenizer)
        benchmark.prepare()
        benchmark(model, loss_fn)

    def test_arc_challenge(self):
        config = Config.from_yaml("tests/configs/benchmark_model.yaml")
        model = BaseTransformer(config)
        tokenizer = tiktoken.get_encoding("gpt2")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        loss_fn = nn.CrossEntropyLoss(reduction="none")
        benchmark = ARCChallenge(config, os.path.join(os.getcwd(), "train", "benchmark_model"), device, tokenizer)
        benchmark.prepare()
        benchmark(model, loss_fn)

    def test_piqa(self):
        config = Config.from_yaml("tests/configs/benchmark_model.yaml")
        model = BaseTransformer(config)
        tokenizer = tiktoken.get_encoding("gpt2")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        loss_fn = nn.CrossEntropyLoss(reduction="none")
        benchmark = PIQA(config, os.path.join(os.getcwd(), "train", "benchmark_model"), device, tokenizer)
        benchmark.prepare()
        benchmark(model, loss_fn)

    def test_sciq(self):
        config = Config.from_yaml("tests/configs/benchmark_model.yaml")
        model = BaseTransformer(config)
        tokenizer = tiktoken.get_encoding("gpt2")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        loss_fn = nn.CrossEntropyLoss(reduction="none")
        benchmark = SciQ(config, os.path.join(os.getcwd(), "train", "benchmark_model"), device, tokenizer)
        benchmark.prepare()
        benchmark(model, loss_fn)

    def test_winogrande(self):
        config = Config.from_yaml("tests/configs/benchmark_model.yaml")
        model = BaseTransformer(config)
        tokenizer = tiktoken.get_encoding("gpt2")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        loss_fn = nn.CrossEntropyLoss(reduction="none")
        benchmark = Winogrande(config, os.path.join(os.getcwd(), "train", "benchmark_model"), device, tokenizer)
        benchmark.prepare()
        benchmark(model, loss_fn)

    def test_openbookqa(self):
        config = Config.from_yaml("tests/configs/benchmark_model.yaml")
        model = BaseTransformer(config)
        tokenizer = tiktoken.get_encoding("gpt2")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        loss_fn = nn.CrossEntropyLoss(reduction="none")
        benchmark = OpenBookQA(config, os.path.join(os.getcwd(), "train", "benchmark_model"), device, tokenizer)
        benchmark.prepare()
        benchmark(model, loss_fn)

    def test_commonsenseqa(self):
        config = Config.from_yaml("tests/configs/benchmark_model.yaml")
        model = BaseTransformer(config)
        tokenizer = tiktoken.get_encoding("gpt2")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        loss_fn = nn.CrossEntropyLoss(reduction="none")
        benchmark = CommonSenseQA(config, os.path.join(os.getcwd(), "train", "benchmark_model"), device, tokenizer)
        benchmark.prepare()
        benchmark(model, loss_fn)

    def test_mmlu(self):
        config = Config.from_yaml("tests/configs/benchmark_model.yaml")
        model = BaseTransformer(config)
        tokenizer = tiktoken.get_encoding("gpt2")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        loss_fn = nn.CrossEntropyLoss(reduction="none")
        benchmark = MMLU(config, os.path.join(os.getcwd(), "train", "benchmark_model"), device, tokenizer)
        benchmark.prepare()
        benchmark(model, loss_fn)
