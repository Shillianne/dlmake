# Training Server API

## API Endpoints

### GET `/health`: Returns health check result

**Response format**

- HTTP status code 200
  - Body: `{"status": "ok" }`
  - Explanation: The server is functioning correctly.

### GET `/runs`: Lists the existing runs and their status

**Response format**

- HTTP status code 200

Returns a list for all existing training runs, no matter their present status. The information each item in the list contains is explained in more detail in the documentation for the `/run/{run_id}` endpoint.

### GET `/run/{run_id}`: Returns the state of the training run

**Response format**

- HTTP status code 200

Returns a json with the following information: 

```json
{
    "run_id": str,
    "created": float,
    "gpu_name": str,
    "total_epochs": int,
    "state"": {
        "crashed": bool,
        "stopped": bool,
        "loaded": bool,
        "finished": bool
    }
}
```

Where `created` will be time the training run was initiated, `run_id` is the id of the training run and `state` will be the status the run is at. If the model ran out of memory during initialization or training, `crashed` will be true. If the model was interrupted during training `stopped` will be true. If the model loaded and is actively training, `loaded` will be true. If the model ended training, `finished` will be true. Under all other circumstances the variables will be false.

- HTTP status code 404

If the provided run isn't found.

### GET `/run/{run_id}/progress`: Returns the first available epoch data

This endpoint returns information for the metrics and benchmarks obtained in each epoch. The first request to this endpoint after a training run start will return the information for the first epoch, and subsequent calls will return the information for the following epochs, independently of the rate of training of the model.

**Response format**

- HTTP status code 200

The response body is given in the following format:

```json
{
    "epoch": int,
    "timestamp": float,
    "metrics": {...},
    "benchmarks": {...},
}
```

The `epoch` field is an integer representing the current iteration of training, starting at a value of 1 for the first iteration. The `timestamp` field is a floating-point value representing the UNIX time the epoch was finished at. The `metrics` and `benchmarks` fields contain objects with fields associated to their corresponding categories. For these two last fields, their subfields can be:

Metrics:
Almost all metrics are determined by the split they act upon. All metrics that have a split are uniquely named by their split followed by their metric name (i.e. `test_calibration_error`), except if their only split is train, in which case they only have the metric as the field name (i.e. there is no `train_lr`, only `lr`). If a subfield in the `metrics` field has a correlated setting on the configuration file, that subfield may not be present at all, no matter if it has train as a split it acts upon on.


| Field | Split(s) | Description |
|-------|----------|-------------|
| loss | train, test, val | The loss for the model in each of the splits. `train_loss` is always present as a field, while the others depend on configuration settings. |
| acc | train, test, val | The token accuracy of the model in each of the splits. `train_acc` is always present, while the others depend on configuration settings. |
| norm | train | The gradient norm of the model. It is always present as a field. |
| tkps | train | The tokens per second the training was performed at. It is always present as a field. |
| mfu | train | The Model FLOPS Utilization during training. It is always present as a field. |
| eta | train | The estimated remaining time for the training of the model in seconds. It is always present as a field. |
| lr | train | The learning rate of the optimizer at the current epoch. Is is always present as a field. |
| time | train, test, val | The amount of time spent in seconds on each of its corresponding splits. `train_time` is always present as a field while the others depend on configuration settings. |
| benchmark_time | - | The amount of time in seconds spent running the models through a benchmark suite. This field may not be present if the configuration was set to not run benchmarks. |
| precision | train, test, val | The model's precision on each of the splits. Depending on whether it was set on the configuration, these fields may not be present. |
| recall | train, test, val | The model's recall on each of the splits. Depending on whether it was set on the configuration, these fields may not be present. |
| specificity | train, test, val | The model's specificity on each of the splits. Depending on whether it was set on the configuration, these fields may not be present. |
| f1score | train, test, val | The model's F-1 Score on each of the splits. Depending on whether it was set on the configuration, these fields may not be present. |
| perplexity | train, test, val | The model's perplexity on each of the splits. Depending on whether it was set on the configuration, these fields may not be present. |
| calibration_error | train, test, val | The model's calibration_error on each of the splits. Depending on whether it was set on the configuration, these fields may not be present. |
| top5_acc | test, val | The model's token accuracy considering the 5 most likely tokens. These fields may not be present if no test or validation split was selected. |
| top10_acc | test, val | The model's token accuracy considering the 10 most likely tokens. These fields may not be present if no test or validation split was selected. |
| top50_acc | test, val | The model's token accuracy considering the 50 most likely tokens. These fields may not be present if no test or validation split was selected. |
| seqlen_loss | test, val | The sequence length loss of the model measuring how loss changes accross different context lengths. It's represented as an object with subfields assigned to each of the smaller context lengths and their associated losses. It may not be present if the metric wasn't chosen in the configuration. |
| loop_exit_probs | train | The model's unnormalized exit probabilities for each loop and token. It's represented as a list of lists originating from a tensor of shape `(num_loops, batch_size, context_size, 1)`, where each token of each batch is asignned an exit probability for its loop |


Benchmarks:
Benchmarks are run independently of splits, and are only done if the appropiate setting is enabled in the configuration. Each benchmark has two fields: `acc` and `acc_norm`, for the accuracy and normalized accuracy respectively, and each is a floating point value.


| Field | Description |
|-------|-------------|
| hellaswag | The accuracy of the model on the HellaSwag benchmark | 
| arc_easy | The accuracy of the model on the ARC-Easy benchmark | 
| arc_challenge | The accuracy of the model on the ARC-Challenge benchmark | 
| piqa | The accuracy of the model on the PIQA benchmark | 
| sciq | The accuracy of the model on the SciQ benchmark | 
| winogrande | The accuracy of the model on the Winogrande benchmark | 
| openbookqa | The accuracy of the model on the OpenBookQA benchmark | 
| commonsenseqa | The accuracy of the model on the CommonSenseQA benchmark | 
| mmlu | The accuracy of the model on the MMLU benchmark | 


- HTTP status code 404

Response given if the `run_id` doesn't correspond to any existing training runs.

- HTTP status code 425

Response given when a request is made before the training run updates the latest information. It's expected for the client to make another request later on to get the epoch information.

### GET `/run/{run_id}/history?since={epoch}`: Gets the information from all epochs since the specified one

Returns the information from all epochs since the one given until the latest one. This updates the epoch a client would receive requesting at `/run/{run_id}/progress`. For example, suppose the latest epoch information requested at `/run/{run_id}/progress` was the one for epoch 2 and the training run is at epoch 10. If a client requests the history from epoch 2 onwards, it would receive information from epochs 3 to 10, and the next time the client requests at `/run/{run_id}/progress`, it would receive information for epoch 11 if it's available.

- HTTP status code 200

Returns a list with each epoch's information. Refer to the response from `/run/{run_id}/progress` for the information an epoch contains.

- HTTP status code 404

Response given if the `run_id` doesn't correspond to any existing training runs.

- HTTP status code 416

Response given if the indicated epoch starting point is greater than the current trainng progress.

### GET `/stop/{run_id}`: Stops the training of the given run_id

Stops the training of the given run if it exists. The client may have to wait for the run to stop while on the request, as it's a blocking action.

**Response format**

- HTTP status code 200

Returns a short message aknowledging that the training run was stopped.

- HTTP status code 404

Response given if the specified training run wasn't found. Unless this endpoint is being called immediately after a training run's creation, the client should retry with a different run id.

### GET `/system/mem_total`: Gives the total memory of the system

- HTTP status code 200

Returns an integer representing the total VRAM capacity of the machine the training run is performed in in MiB, adding up VRAM across multiple GPUs if present. In case the system has no GPU, it returns the system's RAM in MiB.

- HTTP status code 425

Response given when a request is made before the system's memory has been reported. It's expected for the client to call the endpoint again at a later time.

### GET `/system/mem_used`: Gives the amount of memory used in the system

- HTTP status code 200

Returns an integer representing the amount of VRAM used during a training run across all GPUs in MiB. In case the system has no GPU, it returns the amount of system RAM used in MiB.

- HTTP status code 425

Response given when a request is made before a system memory usage metric has been reported. It's expected for the client to call the endpoint again at a later time.

### GET `/system/n_gpus`: Gives the amount of GPUs in the system

- HTTP status code 200

Returns the number of GPUs in the system the training run is being performed on. If the system doesn't have any GPUs, this endpoint will always return 0.

- HTTP status code 425

Response given when a request is made before the number of GPUs has been reported. It's expected for the client to call the endpoint again at a later time.

### GET `/system/gpu_usage`: Gives the GPU utilization for the system

- HTTP status code 200

Returns an integer representing the average utilization of all GPUs in the system the training run is being performed on. If no GPU is present in the system, this enpoint will always fail.

- HTTP status code 425

Response given when a request is made before a utilization value has been reported, or when no GPU is present in the system. In the first case, it's expected for the client to call the endpoint again at a later time.
