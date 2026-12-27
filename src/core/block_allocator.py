import enum

from itertools import count
from abc import ABC, abstractmethod
from typing import Dict, List, Optional
from src.core import block
from src.core.block import PhysicalTokenBlock
from src.core.evictor import EvictionPolicy, Evictor, make_evictor
from src.utils import Device

class AllocStatus(enum.Enum):
    """
    Result for BlockSpaceManager.can_allocate.

    1. OK: seq_group can be allocated now.
    2. LATER: seq_group cannot be allocated. 
        The capacity of allocator is lager than seq_group required.
    3. NEVER: seq_group can never be allocated.
        The capacity is too large to be allocated in GPU.
    """
    OK = enum.auto()
    LATER = enum.auto()
    NEVER = enum.auto()

class BlockAllocatorBase(ABC):
    """
    Manages free physical token blocks for a device.

    The allocator maintains a list of free blocks and allocates a block when requested.
    When a block is freed, its reference count is decremented. When the reference count
    becomes zero, the block is added back to the free list.
    """
    
    @abstractmethod
    def __init__(
        self,
        device: Device,
        block_size: int,
        num_blocks: int,
        eviction_policy: EvictionPolicy = EvictionPolicy.LRU,
    ) -> None:
        pass

    @abstractmethod
    def allocate(
        self,
        block_hash: Optional[int] = None,
        num_hashed_tokens: int = 0,
    ) -> PhysicalTokenBlock:
        pass

    @abstractmethod
    def free(self, block: PhysicalTokenBlock) -> None:
        pass
    
    @abstractmethod
    def get_num_free_blocks(self) -> int:
        pass

class CachedBlockAllocator(BlockAllocatorBase):
    def __init__(
        self,
        device: Device,
        block_size: int,
        num_blocks: int,
        eviction_policy: EvictionPolicy = EvictionPolicy.LRU,
    ) -> None:
        self.device = device
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.current_num_blocks = 0
        self.cached_blocks: Dict[int, PhysicalTokenBlock] = {}
        self.evictor: Evictor = make_evictor(eviction_policy)
        self.default_has_counter = count()

    def _find_block(
        self,
        block_hash: int,
    ) -> PhysicalTokenBlock:
        assert block_hash not in self.cached_blocks
        block = self.evictor.remove(block_hash)
        assert block.ref_count == 0
        self.cached_blocks[block_hash] = block
        block.ref_count += 1
        assert block.block_hash == block_hash
        return block

    def _allocate_block(
        self,
        block_hash: int,
        num_hashed_tokens: int,
    ) -> PhysicalTokenBlock:
        if self.current_num_blocks == self.num_blocks:
            block = self.evictor.evict()
            block.block_hash = block_hash
            block.num_hashed_tokens = num_hashed_tokens
        else:
            block = PhysicalTokenBlock(
                device=self.device, 
                block_id=self.current_num_blocks, 
                block_size=self.block_size,
                block_hash=block_hash,
                num_hashed_tokens=num_hashed_tokens,
            )
            self.current_num_blocks += 1
        return block

    def allocate(
        self,
        block_hash: Optional[int] = None,
        num_hashed_tokens: int = 0,
    ) -> PhysicalTokenBlock:
        if block_hash is None:
            block_hash = next(self.default_has_counter)
        if block_hash in self.evictor:
            return self._find_block(block_hash)
        if block_hash not in self.cached_blocks:
            self.cached_blocks[block_hash] = self._allocate_block(block_hash, num_hashed_tokens)

        block = self.cached_blocks[block_hash]
        assert block.block_hash == block_hash
        block.ref_count += 1
        return block

    def free(self, block: PhysicalTokenBlock) -> None:
        if block.ref_count == 0:
            raise ValueError(f"Double freed! {block} is already freed.")
        block.ref_count -= 1
        if block.ref_count == 0:
            assert block.block_hash not in self.evictor
            self.evictor.add(block)
            # Remove the block from the cached_blocks.
            del self.cached_blocks[block.block_hash]
    
    def get_num_free_blocks(self) -> int:
        return (self.num_blocks - self.current_num_blocks + self.evictor.get_num_blocks())


class UnCachedBlockAllocator(BlockAllocatorBase):

    def __init__(
        self,
        device: Device,
        block_size: int,
        num_blocks: int,
        eviction_policy: EvictionPolicy = EvictionPolicy.LRU,
    ) -> None:
        self.device = device
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.free_list: List[PhysicalTokenBlock] = []
        for i in range(num_blocks):
            block = PhysicalTokenBlock(
                device=device, 
                block_id= i, 
                block_size=block_size,
                block_hash=-1,
                num_hashed_tokens=0,
            )
            self.free_list.append(block)

    def allocate(
        self,
        block_hash: Optional[int] = None,
        num_hashed_tokens: int = 0,
    ) -> PhysicalTokenBlock:
        if not self.free_list:
            raise ValueError("Out of memory! No free blocks are available.")
        block = self.free_list.pop()
        block.ref_count += 1
        return block

    def free(self, block: PhysicalTokenBlock) -> None:
        if block.ref_count == 0:
            raise ValueError(f"Double freed! {block} is already freed.")
        block.ref_count -= 1
        if block.ref_count == 0:
            self.free_list.append(block)
    
    def get_num_free_blocks(self) -> int:
        return len(self.free_list)
