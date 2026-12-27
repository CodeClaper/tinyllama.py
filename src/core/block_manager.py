from typing import List, Dict, Optional, Set, Tuple
from loguru import logger
from itertools import takewhile
from src.utils import Device
from src.config import CacheConfig
from src.core.block_allocator import AllocStatus, CachedBlockAllocator, UnCachedBlockAllocator
from src.core.block import PhysicalTokenBlock, BlockTable
from src.sequence import Sequence, SequenceGroup, SequenceStatus

class BlockSpaceManager:
    
    def __init__(
        self,
        cache_config: CacheConfig,
        watermark: float = 0.01,
        sliding_window: Optional[int] = None,
        enable_caching: bool = False,
    ) -> None:
        if enable_caching and sliding_window is not None:
            raise NotImplementedError("Sliding window is not allowed wit prefix cache enabled!")

        self.cache_config = cache_config
        self.block_sliding_window = None
        if sliding_window is not None:
            assert sliding_window % cache_config.block_size == 0, f"Bad sliding_window: {sliding_window} for block_size: {cache_config.block_size}"
            self.block_sliding_window = sliding_window // cache_config.block_size

        self.watermark = watermark
        assert self.watermark > 0
        self.watermark_blocks = int(watermark * self.cache_config.num_gpu_blocks)

        self.enable_caching = enable_caching
        if self.enable_caching:
            logger.info("Automiac prefix caching is enabled.")
            self.gpu_allocator = CachedBlockAllocator(Device.GPU, block_size=self.cache_config.block_size, num_blocks=self.cache_config.num_gpu_blocks)
            self.cpu_allocator = CachedBlockAllocator(Device.CPU, block_size=self.cache_config.block_size, num_blocks=self.cache_config.num_cpu_blocks)
        else:
            self.gpu_allocator = UnCachedBlockAllocator(Device.GPU, block_size=self.cache_config.block_size, num_blocks=self.cache_config.num_gpu_blocks)
            self.cpu_allocator = UnCachedBlockAllocator(Device.CPU, block_size=self.cache_config.block_size, num_blocks=self.cache_config.num_cpu_blocks)

        # Mapping: seq_id -> BlockTable.
        self.block_tables :Dict[int, BlockTable] = {}

    def get_num_free_blocks(self, device: Device) -> int:
        match device:
            case Device.GPU:
                return self.gpu_allocator.get_num_free_blocks()
            case Device.CPU:
                return self.cpu_allocator.get_num_free_blocks()
            case _:
                assert False, 'Invalid device type.'

    def get_block_table(self, seq: Sequence) -> List[int]:
        block_table = self.block_tables[seq.seq_id]
        return [block.block_id for block in block_table]

    def can_allocate(
        self, 
        seq_group: SequenceGroup,
    ) -> AllocStatus:
        # Here we assume that all sequences in the group are the same prompt.
        # This may not be true for preempted sequences.
        seq = seq_group.get_seqs(status=SequenceStatus.WAITING)[0]
        num_required_blocks = len(seq.logic_token_blocks)

        if self.block_sliding_window is not None:
            num_required_blocks = min(num_required_blocks, self.block_sliding_window)
        num_free_gpu_blocks = self.gpu_allocator.get_num_free_blocks()
        num_total_gpu_blocks = self.cache_config.num_gpu_blocks

        # Use watermark to avoid frequent cache eviction.
        if num_total_gpu_blocks - num_required_blocks < self.watermark_blocks:
            return AllocStatus.NEVER
        if num_free_gpu_blocks - num_required_blocks >= self.watermark_blocks:
            return AllocStatus.OK
        else:
            return AllocStatus.LATER

    def allocate(
        self, 
        seq_group: SequenceGroup,
    ) -> None:
        seqs = seq_group.get_seqs()
        # Here we assume that all sequences in the group are the same prompt.
        seq = seqs[0]

        block_table: BlockTable = []
        for _ in range(len(seq.logic_token_blocks)):
            block = self.gpu_allocator.allocate()
            block.ref_count = seq_group.get_num_seqs()
            block_table.append(block)

        for seq in seq_group.get_seqs():
            self.block_tables[seq.seq_id] = block_table.copy()

    def can_append_slot(
        self, 
        seq_group: SequenceGroup,
    ) -> bool:
        # Simple heuristic: If these is at least one free block
        # for each sequence, we can append.
        num_free_gpu_blocks = self.gpu_allocator.get_num_free_blocks()
        num_seqs = seq_group.get_num_seqs(SequenceStatus.RUNNING)
        return num_free_gpu_blocks - num_seqs >= 0

    def append_slot(
        self, 
        seq: Sequence,
    ) -> Optional[Tuple[int, int]]:
        """Allocate a physical slot for a new token."""
        logical_blocks = seq.logic_token_blocks
        block_table = self.block_tables[seq.seq_id]

        if len(block_table) < len(logical_blocks):
            # The sequence has a new logical block.
            # Allocate a new physical block.
            block = self.gpu_allocator.allocate()
            block_table.append(block)
            return None

        assert len(block_table) == len(logical_blocks)
        # We want to append the token to the last physical block.
        last_block = block_table[-1]
        assert last_block.device == Device.GPU
        if last_block.ref_count == 1:
            # Not shared with other sequences. Appendable.
            return None
        else:
            # The last block is shared with other sequences.
            # Copy on Write: Allocate a new block and copy the tokens.
            new_block = self.gpu_allocator.allocate()
            block_table[-1] = new_block
            self.gpu_allocator.free(last_block)
            return last_block.block_id, new_block.block_id

    def fork(self, parent_seq: Sequence, child_seq: Sequence) -> None:
        # NOTE: fork does not allocate a new physical block.
        # Thus, it is always safe from OOM.
        src_block_table = self.block_tables[parent_seq.seq_id]
        assert src_block_table, f"logic error, not found block_table by seq_id: {parent_seq.seq_id}"
        self.block_tables[child_seq.seq_id] = src_block_table.copy()
        for block in src_block_table:
            block.ref_count += 1
    
    def _free_block_table(self, block_table: BlockTable) -> None:
        for block in block_table:
            match block.device:
                case Device.GPU:
                    self.gpu_allocator.free(block)
                case Device.CPU:
                    self.cpu_allocator.free(block)
                case _:
                    assert False, 'Invalid device type.'

    def free(self, seq: Sequence) -> None:
        if seq.seq_id not in self.block_tables:
            return
        block_table = self.block_tables[seq.seq_id]
        self._free_block_table(block_table)
        del self.block_tables[seq.seq_id]

    def _get_physical_blocks(self, seq_group: SequenceGroup) -> List[PhysicalTokenBlock]:
        blocks: Set[PhysicalTokenBlock] = set()
        for seq in seq_group.get_seqs():
            if seq.is_finished():
                continue
            block_table = self.block_tables[seq.seq_id]
            for block in block_table:
                blocks.add(block)
        return list(blocks)

    def can_swap_in(self, seq_group: SequenceGroup) -> bool:
        blocks = self._get_physical_blocks(seq_group)
        num_swapped_seqs = seq_group.get_num_seqs(status=SequenceStatus.SWAPPED)
        num_free_blocks = self.gpu_allocator.get_num_free_blocks()
        num_required_blocks = len(blocks) + num_swapped_seqs
        return num_free_blocks - num_required_blocks >= self.watermark_blocks


    def swap_in(self, seq_group: SequenceGroup) -> Dict[int, int]:
        # CPU block -> GPU block.
        mapping: Dict[PhysicalTokenBlock, PhysicalTokenBlock] = {}
        for seq in seq_group.get_seqs():
            if seq.is_finished():
                continue
            new_block_table: BlockTable = []
            block_table = self.block_tables[seq.seq_id]
            for cpu_block in block_table:
                if cpu_block in mapping:
                    gpu_block = mapping[cpu_block]
                    gpu_block.ref_count += 1
                else:
                    gpu_block = self.gpu_allocator.allocate()
                    mapping[cpu_block] = gpu_block
                new_block_table.append(gpu_block)
                self.cpu_allocator.free(cpu_block)
            self.block_tables[seq.seq_id] = new_block_table

        block_number_mapping = {
            cpu_block.block_id: gpu_block.block_id
            for cpu_block, gpu_block in mapping.items()
        }
        return block_number_mapping


    def can_swap_out(self, seq_group: SequenceGroup) -> bool:
        blocks = self._get_physical_blocks(seq_group)
        num_free_blocks = self.cpu_allocator.get_num_free_blocks()
        return num_free_blocks >= len(blocks)

    def swap_out(self, seq_group: SequenceGroup) -> Dict[int, int]:
        # GPU block -> CPU block
        mapping: Dict[PhysicalTokenBlock, PhysicalTokenBlock] = {}
        for seq in seq_group.get_seqs():
            if seq.is_finished():
                continue
            new_block_table: BlockTable = []
            block_table = self.block_tables[seq.seq_id]
            for gpu_block in block_table:
                if gpu_block in mapping:
                    cpu_block = mapping[gpu_block]
                    cpu_block.ref_count += 1
                else:
                    cpu_block = self.cpu_allocator.allocate()
                    mapping[gpu_block] = cpu_block
                new_block_table.append(cpu_block)
                self.cpu_allocator.free(gpu_block)
            self.block_tables[seq.seq_id] = new_block_table

        block_number_mapping = {
            gpu_block.block_id: cpu_block.block_id
            for cpu_block, gpu_block in mapping.items()
        }
        return block_number_mapping

    def access_all_blocks_in_seq(
        self,
        seq: Sequence,
        access_time: float,
    ) -> None:
        if self.enable_caching:
            # Update the last accessed time for all the block
            # accessed in this step.
            block_table = self.block_tables[seq.seq_id]
            for block in block_table:
                block.last_accessed = access_time

    def get_all_computed_blocks(
        self,
        seq: Sequence,
    ) -> List[int]:
        if seq.seq_id not in self.block_tables:
            return []
        block_table = self.block_tables[seq.seq_id]
        # NOTE We exclude the last block to avoid the case where the 
        # entire prompt is cached. This would cause erroneous behavior
        # in model runner.
        return [
            b.block_id
            for b in takewhile(lambda b: b.computed, block_table[:-1])
        ]

    def get_common_computed_block_ids(
        self,
        seqs: List[Sequence],
    ) -> List[int]:
        """
        Return the block ids that are common for a given sequence group.
        
        Used in prefill (can skip prefill of some blocks).
        """
        if not self.enable_caching:
            return []
        ids_list = [self.get_all_computed_blocks(seq) for seq in seqs]
        ids_list = [ids for ids in ids_list if ids]
        if not ids_list:
            return []
        common: List[int] = []
        for block_ids in zip(*ids_list):
            if len(set(block_ids)) != 1:
                break
            common.append(block_ids[0])
        return common

    def compute_full_blocks_in_seq(
        self, 
        seq: Sequence,
    ) -> None:
        if seq.seq_id not in self.block_tables:
            return
        max_full_block = seq.get_len() // self.cache_config.block_size - 1
        block_table = self.block_tables[seq.seq_id]
        if max_full_block == -1:
            return
        for i in reversed(range(max_full_block)):
            if block_table[i].computed:
                break
            block_table[i].computed = True

    
    def mark_blocks_as_computed(
        self, 
        seq_group: SequenceGroup,
    ) -> None:
        if self.enable_caching:
            for seq in seq_group.seqs_dict.values():
                self.compute_full_blocks_in_seq(seq)

