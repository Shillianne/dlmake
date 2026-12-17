# DLmake

A library to pretrain LLMs (and maybe other kinds of deep learning networks)

## Features

- Modular classes to ease instantiation of different models
- Wide assortment of attention and feed forward methods
- Support custom dataloaders
- Integrated `Trainer` class to simplify training
- Benchmark support to evaluate models during and after training
- Hyper parameter search classes to find the best learning parameters

## Installation

You can install DLmake through the provided PyPI wheels:

```bash
python -m pip install dlmake
```

To make use of the server functionality during training, you will need to install the library's optional server dependencies:

```bash
python -m pip install dlmake[server]
```

### From Source

You can also install DLmake by directly cloning this repo, but it's important to note that only the main branch is expected to work without issues, as other branches may be in development or testing:

```bash
git clone https://github.com/Shillianne/dlmake.git
```

You may then want to use the library in other projects. For that, you can use pip's supported local project installs like so:

```bash
python -m pip install /path/to/dlmake
```

In order to use the server functionality during training, you will need to install the library with its server optional dependencies:

```bash
python -m pip install /path/to/dlmake[server]
```


## Usage

DLmake is a library for pretraining LLMs (and maybe other deep learning networks), so it doesn't come with any predefined models. You will have to instantiate and train any models you create.
The process of creating a model is exactly the same as it would be with PyTorch, as most classes in this library are subclasses of `nn.Module`. In most scenarios, you shouldn't need to do anything else other than use the declared classes of the library and call a trainer, but some architectures may require further work from your part or a specifc trainer implementation.

In most cases, you will want to make use of the `Config` class. This class contains all the settings necessary to instantiate a model and its training parameters. However, you usually shouldn't need to directly create this class. Configuration in DLmake is meant to be done through json or yaml files, which are then given to the `Config.from_json` or `Config.from_yaml` methods respectively to create the appropiate `Config` instance. There all a multitude of settings currently supported and there are possibly more in the works, so please check the [configuration](https://github.com/Shillianne/dlmake/blob/main/dlmake/config/CONFIG.md) documentation to see which settings are available. The documentation is organized in sections in a similar way to they way its sections are written in a configuration file, with subsections corresponding to configuration subsections. To better understand this, an example configuration file would be the following:

```yaml
name: Example Model
ctx_size: 1024
max_ctx_size: 1024
vocab_size: 65536
embed_dim: 768
nhead: 12
nlayers: 12
training:
    optimizer: AdamW
    scheduler: CosineAnnealingLR
    train_epochs: 100000
    compile: true
    checkpoint_rate: 100
    benchmark_rate: 500
    logging:
        verbose: true
    metrics:
        - lr
        - norm
        - time
        - perplexity
    benchmarks:
        - hellaswag
feed_forward:
    linear_scale: 3
    ff: LlamaFeedForward
    bias: false
attention:
    attention_method: MultiQueryAttention
    use_rope: true
    flash: true
```

This file would then be passed to a configuration generator method to create a configuration object from which to instantiate and configure the training process.

> [!NOTE]
> When specifying the use of pytorch classes (`torch.nn.LayerNorm`, `torch.optim.AdamW`, etc.), only their name is required to be written in the configuration file.

The training server is can be set with it's corresponding configuration parameter. To make use of the server, refer to the [server API](https://github.com/Shillianne/dlmake/blob/main/dlmake/train/server/SERVER.md) documentation to understand how the endpoints are exposed.

For some examples of how the library can be used, look at the [examples](https://github.com/Shillianne/dlmake/blob/main/examples/README.md) page.
