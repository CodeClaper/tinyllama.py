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
        org_vocab_size: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        # original vocabulary size (without LoRA).
        self.org_vocab_size = org_vocab_size or vocab_size
    
    def forward(
        self,
        embedding: torch.Tensor,
        hidden_states: torch.Tensor,
        sampling_metadata: SamplerMetadata,
        embedding_bias: Optional[torch.Tensor] = None,
    ):
        # Get the hidden states that use for sampling.
        hidden_states = self._prune_hidden_states(hidden_states, sampling_metadata)
        
        # Get the logits for next token.
        logits = self._get_logits(hidden_states, embedding, embedding_bias)
        assert logits is not None
        _, vocab_size = logits.shape


    def _prune_hidden_states(
        self, 
        hidden_states: torch.Tensor,
        sampling_metadata: SamplerMetadata,
    ) -> torch.Tensor:
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        return hidden_states.index_select(0, sampling_metadata.selected_token_indices)

    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        embedding: torch.Tensor,
        embedding_bias: Optional[torch.Tensor],
    ) -> torch.Tensor:
        logits = torch.matmul(hidden_states, embedding.t())
        if embedding_bias is not None:
            logits = torch.add(logits, embedding_bias)
        if logits is not None:
            logits = logits[:, :self.org_vocab_size]
        return logits

