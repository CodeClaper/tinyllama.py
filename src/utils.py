import enum
import uuid
import torch

from platform import uname
from typing import Any, Hashable, Optional
from collections import OrderedDict

class Device(enum.Enum):
    GPU = enum.auto()
    CPU = enum.auto()

class PreemptionMode(enum.Enum):
    """
    Preemption mode.
    
    1. Swapping: Swap out the blocks of the preempted sequences to CPU memory
    and swap the back in when the sequences are resumed.
    2. Recomputation: Discard the blocks of the preempted sequence and recompute
    them when the sequences are resumed, treating the sequences as new prompts.
    """
    SWAP      = enum.auto()
    RECOMPUTE = enum.auto()

class Counter:
    def __init__(self, start: int = 0) -> None:
        self._counter = start;

    def __next__(self) -> int:
        id = self._counter
        self._counter += 1
        return id

    def reset(self) -> None:
        self._counter = 0

class LRUCache:
    
    def __init__(
        self,
        capacity: int,
    ) -> None:
        self.cache = OrderedDict()
        self.capacity = capacity

    def __contains__(self, key: Hashable) -> bool:
        return key in self.cache

    def __len__(self) -> int:
        return len(self.cache)

    def __getitem__(self, key: Hashable) -> Any:
        return self.get(key)

    def __delitem__(self, key: Hashable) -> None:
        self.pop(key)

    def __setitem__(self, key: Hashable, value: Any) -> None:
        self.put(key, value)

    def _on_remove(self, key: Hashable, value: Any) -> None:
        pass

    def _remove_old_if_needed(self) -> None:
        while len(self.cache) > self.capacity:
            self.remove_oldest()

    def remove_oldest(self) -> None:
        if not self.cache:
            return
        key, value = self.cache.popitem(last=False)
        self._on_remove(key, value)

    def get(self, key: Hashable, default_value: Optional[Any] = None) -> Any:
        if key in self.cache:
            value = self.cache[key]
            self.cache.move_to_end(key)
        else:
            value = default_value
        return value

    def put(self, key: Hashable, value: Any) -> None:
        self.cache[key] = value
        self.cache.move_to_end(key)
        self._remove_old_if_needed()

    def pop(self, key: Hashable, default_value: Optional[Any] = None) -> Any:
        has = key in self.cache
        value = self.cache.pop(key, default_value)
        if has:
            self._on_remove(key, value)
        return value

def random_uuid() -> str:
    """Returns random uuid str. """
    return str(uuid.uuid4().hex)

def is_hip() -> bool:
    return torch.version.hip is not None

def in_wsl() -> bool:
    # Reference: https://github.com/microsoft/WSL/issues/4071
    return "microsoft" in " ".join(uname()).lower()
