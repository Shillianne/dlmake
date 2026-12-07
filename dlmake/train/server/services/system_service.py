from datetime import datetime


class SystemService:
    metrics_lengths: int = 100
    mem_usage = {
        "window": [],
        "pointer": 0,
    }
    gpu_usage = {
        "window": [],
        "pointer": 0,
    }

    @staticmethod
    def store_mem_usage(value: int):
        data = {
            "value": value,
            "timestamp": datetime.now().timestamp(),
        }
        if len(SystemService.mem_usage["window"]) == SystemService.metrics_lengths:
            SystemService.mem_usage["window"] = SystemService.mem_usage["window"][1:] + [data]
            SystemService.mem_usage["pointer"] = max(SystemService.mem_usage["pointer"] - 1, 0)
        else:
            SystemService.mem_usage["window"].append(data)

    @staticmethod
    def get_mem_usage():
        if len(SystemService.mem_usage["window"]) == 0:
            raise IndexError("No values uploaded yet for this metric")
        idx = SystemService.mem_usage["pointer"]
        data = SystemService.mem_usage["window"][idx]
        SystemService.mem_usage["pointer"] = min(idx + 1, SystemService.metrics_lengths - 1)
        return data

    @staticmethod
    def store_gpu_usage(value: int):
        data = {
            "value": value,
            "timestamp": datetime.now().timestamp(),
        }
        if len(SystemService.gpu_usage["window"]) == SystemService.metrics_lengths:
            SystemService.gpu_usage["window"] = SystemService.gpu_usage["window"][1:] + [data]
            SystemService.gpu_usage["pointer"] = max(SystemService.gpu_usage["pointer"] - 1, 0)
        else:
            SystemService.gpu_usage["window"].append(data)

    @staticmethod
    def get_gpu_usage():
        if len(SystemService.gpu_usage["window"]) == 0:
            raise IndexError("No values uploaded yet for this metric")
        idx = SystemService.gpu_usage["pointer"]
        data = SystemService.gpu_usage["window"][idx]
        SystemService.gpu_usage["pointer"] = min(idx + 1, SystemService.metrics_lengths - 1)
        return data
