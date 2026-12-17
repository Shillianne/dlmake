from .feedforward import FeedForwardSettings
from .cc import ContextCompressionSettings
from .attention import AttentionSettings
from .training import TrainingSettings
from .looping import LoopingSettings
from importlib import import_module
from dataclasses import dataclass
from yaml import load, Loader
import torch.nn as nn
import warnings
import torch
import copy
import json


params = {
    "name": (str, "model"),
    "ctx_size": (int, 64),
    "max_ctx_size": (int, 64),
    "vocab_size": (int, 256),
    "embed_dim": (int, 1),
    "nhead": (int, 1),
    "nlayers": (int, 1),
    "batch_size": (int, 1),
    "max_batch_size": (int, 1),
    "bias": (bool, True),
    "dtype": (torch.dtype, torch.bfloat16),
    "norm": (nn.Module, nn.LayerNorm),
    "prenorm": (bool, True),
    "postnorm": (bool, False),
    "use_looping": (bool, False),
    "training": TrainingSettings,
    "feed_forward": FeedForwardSettings,
    "attention": AttentionSettings,
    "looping": LoopingSettings,
    "cc": ContextCompressionSettings,
}


@dataclass
class Config:
    name: str
    ctx_size: int
    max_ctx_size: int
    vocab_size: int
    embed_dim: int
    nhead: int
    nlayers: int
    batch_size: int
    max_batch_size: int
    bias: bool
    dtype: torch.dtype
    norm: nn.Module
    prenorm: bool
    postnorm: bool
    use_looping: bool
    training: TrainingSettings
    feed_forward: FeedForwardSettings
    attention: AttentionSettings
    looping: LoopingSettings
    cc: ContextCompressionSettings

    @classmethod
    def from_json(cls, filename: str):
        with open(filename, "r") as f:
            kwargs = json.load(f)
        keys = list(kwargs.keys())
        if (diff := set(keys).difference(set(params.keys()))):
            raise KeyError(f"Attribute '{list(diff)[0]}' not found in Config.")
        values = {}
        torch_module = import_module("torch")
        nn_module = import_module("torch.nn")
        for param in keys:
            value = kwargs[param]
            if isinstance(params[param], tuple):
                if param == "dtype":
                    try:
                        values[param] = getattr(torch_module, value)
                    except Exception as e:
                        raise e
                elif param == "norm":
                    try:
                        values[param] = getattr(nn_module, value)
                    except Exception as e:
                        raise e
                else:
                    kind = params[param][0]
                    # assert isinstance(kwargs[param], kind), f"Attribute '{param}' isn't of the expected type {kind}"
                    assert issubclass(value.__class__, kind), f"Attribute '{param}' isn't of the expected type {kind}"
                    values[param] = kwargs[param]
            else:
                values[param] = params[param].from_dict(**kwargs[param])
        remaining = set(params.keys()).difference(set(values.keys()))
        for param in list(remaining):
            if isinstance(params[param], tuple):
                default = params[param][1]
                values[param] = default
            else:
                values[param] = params[param].from_dict()

        return cls(**values)

    @classmethod
    def from_yaml(cls, filename: str):
        with open(filename, "r") as f:
            kwargs = load(f, Loader=Loader)
        keys = list(kwargs.keys())
        if (diff := set(keys).difference(set(params.keys()))):
            raise KeyError(f"Attribute '{list(diff)[0]}' not found in LoggingSettings.")
        values = {}
        torch_module = import_module("torch")
        nn_module = import_module("torch.nn")
        for param in keys:
            value = kwargs[param]
            if isinstance(params[param], tuple):
                if param == "dtype":
                    try:
                        values[param] = getattr(torch_module, value)
                    except Exception as e:
                        raise e
                elif param == "norm":
                    try:
                        values[param] = getattr(nn_module, value)
                    except Exception as e:
                        raise e
                else:
                    kind = params[param][0]
                    # assert isinstance(kwargs[param], kind), f"Attribute '{param}' isn't of the expected type {kind}"
                    assert issubclass(value.__class__, kind), f"Attribute '{param}' isn't of the expected type {kind}"
                    values[param] = kwargs[param]
            else:
                values[param] = params[param].from_dict(**kwargs[param])
        remaining = set(params.keys()).difference(set(values.keys()))
        for param in list(remaining):
            if isinstance(params[param], tuple):
                default = params[param][1]
                values[param] = default
            else:
                values[param] = params[param].from_dict()

        obj = cls(**values)
        cls.check(obj)
        return obj

    def state_dict(self):
        d = self.__dict__
        state = {}
        for k, v in d.items():
            if isinstance(params[k], tuple):
                state[k] = v
            else:
                state[k] = v.state_dict()
        return state

    @classmethod
    def load_state_dict(cls, state: dict):
        d = copy.deepcopy(state)
        for k, v in state.items():
            if isinstance(v, dict):
                d[k] = params[k].load_state_dict(v)
        return cls(**d)

    @staticmethod
    def check(obj: "Config"):
        assert obj.max_ctx_size >= obj.ctx_size, "Maximum ctx size has to be at least equal to the ctx size"
        assert obj.max_batch_size >= obj.batch_size, "Maximum batch size has to be at least equal to the batch size"
        assert obj.prenorm or obj.postnorm, "At least one of prenorm or postnorm have to be true"
        if not obj.use_looping and obj.training.logging.metrics.loop_exit_probs:
            warnings.warn("Metric 'loop_exit_probs' is set to being recorded but the model trained isn't a looping one. Metric will be ignored.")
