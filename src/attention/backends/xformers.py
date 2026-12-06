import torch

from typing import List, Optional
from src.attention.backends.abstract import AttentionBackend, AttentionMetadata
from src.attention.paged_attn import PagedAttentionMetadata


class XFormersAttentionMetadata(AttentionMetadata, PagedAttentionMetadata):
    """
    Metadata for XFormersAttentionBackend
    """
    
    is_prompt: bool
    prompt_lens: List[int]
    prompt_lens_tensor: torch.Tensor
    num_prompt_tokens: int
    num_generation_tokens: int
    subquery_lens: List[int]
    max_subquery_len: int
    max_prompt_len: int
    subquery_start_loc: Optional[torch.Tensor]
    seq_start_loc: Optional[torch.Tensor]
    use_cuda_graph: bool

    def get_prompt_lens(self) -> List[int]:
        return self.prompt_lens

    def get_subquery_lens(self) -> List[int]:
        return self.subquery_lens


class XFormersBackend(AttentionBackend):
    pass
