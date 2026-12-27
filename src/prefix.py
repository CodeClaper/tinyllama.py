from typing import List, Optional

from src.core.block import BlockTable

class Prefix:
    """
    Data and states associate with a prefix of prompt tokens for mutiple
    sequence groups.

    NOTE: This feature is experimental and may be replaced with automatic
        prefix cache in the future.

    Args:
        token_ids: The token ids of the prefix.
        blocks_size: The block size of the executed model.
    """
    
    def __init__(
        self,
        token_ids: List[int],
        blocks_size: int,
    ) -> None:
        self.token_ids = token_ids
        self.blocks_size = blocks_size
        self.length = len(token_ids)
        self.hash = hash(token_ids)
        assert self.length % blocks_size == 0
        self.block_table: Optional[BlockTable] = None
        self.computed = False

    
    @property
    def allocated(self) -> bool:
        return self.block_table is not None

    def get_length(self) -> int:
        return self.length

    def get_num_blocks(self) -> int:
        return self.length // self.blocks_size

    def get_block_numbers(self) -> List[int]:
        assert self.block_table is not None
        return [block.block_id for block in self.block_table]
