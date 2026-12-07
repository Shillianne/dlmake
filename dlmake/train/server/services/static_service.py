from dataclasses import dataclass


@dataclass
class StaticValue[T]:
    value: T
    used: bool = False

    def __call__(self, value: T):
        if not self.used:
            self.value = value
            self.used = True

class StaticService:
    n_gpus: StaticValue[int] = StaticValue[int](0)
    mem_total: StaticValue[int] = StaticValue[int](0)

    @staticmethod
    def set_n_gpus(value: int):
        StaticService.n_gpus(value)

    @staticmethod
    def get_n_gpus():
        if not StaticService.n_gpus.used:
            raise ValueError(f"Value not set")
        return StaticService.n_gpus.value

    @staticmethod
    def set_mem_total(value: int):
        StaticService.mem_total(value)

    @staticmethod
    def get_mem_total():
        if not StaticService.mem_total.used:
            raise ValueError(f"Value not set")
        return StaticService.mem_total.value
