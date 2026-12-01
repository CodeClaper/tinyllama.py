from typing import Optional

import torch
from torch import nn

from src.sampler_params import SamplerMetadata


class Sampler(nn.Module):
    """
    Samples the next tokens form the model's outputs.

    This layer dost the following:
    1. Discard the hidden states that are not used for sampling.
    2. Compute the logits for the next tokens.
    3. Apply presence, frequency and repetition penalities.
    4. Apply temperature scaling.
    5. Apply top-p and top-k truncation.
    6. Sample the next tokens.
    Here, each sequence group within the batch can have difference samping
    parameters (e.g., samping method, temperature, top-p, top-k, etc.).
    """

    def __init__(
        self,
        vocab_size: int,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
    
    def forward(
        self,
        embedding: torch.Tensor,
        hidden_stats: torch.Tensor,
        sampling_metadata: SamplerMetadata,
        embedding_bias: Optional[torch.Tensor] = None,
    ):
        # TODO: implement token sampling once model forward is complete.
        pass
