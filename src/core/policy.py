
import enum
from collections import deque
from typing import Deque
from src.sequence import SequenceGroup


class PolicyType(enum.Enum):
    FCFS = enum.auto()


class Policy:

    def get_priority(
        self, 
        now: float, 
        seq_grop: SequenceGroup,
    ) -> float:
        raise NotImplementedError()


    def sort_by_priority(
        self,
        now: float,
        seq_groups: Deque[SequenceGroup],
    ) -> Deque[SequenceGroup]:
        return deque(sorted(
            seq_groups, 
            key=lambda seq_grop: self.get_priority(now, seq_grop),
            reverse=True
        ))


class FCFS(Policy):
    
    def get_priority(
        self, 
        now: float, 
        seq_grop: SequenceGroup
    ) -> float:
        return now - seq_grop.arrival_time

class PolicyFactory:

    _POLICY_REGISTRY = {
        PolicyType.FCFS: FCFS
    }

    @classmethod
    def get_policy(cls, policy_name: PolicyType, **kwargs) -> Policy:
        if policy_name not in cls._POLICY_REGISTRY:
            raise ValueError(f"Not supported policy: {policy_name}")
        return cls._POLICY_REGISTRY[policy_name](**kwargs)

