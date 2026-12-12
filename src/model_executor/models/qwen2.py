import torch
import torch.nn as nn

from typing import List, Optional, Tuple
from transformers import Qwen2Config
from src.attention.backends.abstract import AttentionMetadata
from src.attention.layer import Attention
from src.defs import KVCache
from src.model_executor.layers.sampler import Sampler
from src.model_executor.layers.norm import RMSNorm
from src.model_executor.layers.rotary_embedding import RotaryEmbedding
from src.sampler_params import SamplerMetadata
from src.sequence import SamplerOutput

class Qwen2MLP(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
    ) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.SiLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

class Qwen2Attention(nn.Module):

    def __init__(
        self, 
        hidden_size: int, 
        num_heads: int,
        num_kv_heads: int,
        max_position: int = 4096 * 32,
        rope_theta: float = 10000.0,
        use_sliding_window: bool = False,
        sliding_window: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.scaling = self.head_dim ** -0.5
        self.max_position = max_position
        self.sliding_window = sliding_window if use_sliding_window else None
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.rotary_emb = RotaryEmbedding(
            head_size=self.head_dim,
            rotary_dim=self.head_dim,
            max_position_embeddings=self.max_position,
            base=rope_theta,
        )
        self.attn = Attention(
            num_heads=num_heads,
            head_size=self.head_dim,
            scale=self.scaling,
            num_kv_heads=self.num_kv_heads,
            sliding_window=self.sliding_window,
        )
    
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        kv_cache: KVCache,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        num_tokens = hidden_states.shape[0]

        query = self.q_proj(hidden_states)
        key = self.k_proj(hidden_states)
        value = self.v_proj(hidden_states)

        query = query.view(num_tokens, self.num_heads, self.head_dim)
        key = key.view(num_tokens, self.num_kv_heads, self.head_dim)
        value = value.view(num_tokens, self.num_kv_heads, self.head_dim)

        query, key = self.rotary_emb(positions, query, key)

        attn_output = self.attn(
            query.reshape(num_tokens, self.num_heads * self.head_dim),
            key.reshape(num_tokens, self.num_kv_heads * self.head_dim),
            value.reshape(num_tokens, self.num_kv_heads * self.head_dim),
            kv_cache,
            attn_metadata,
        )
        return self.o_proj(attn_output)


class Qwen2DecoderLayer(nn.Module):

    def __init__(self, config: Qwen2Config):
        super().__init__()
        self.self_attn = Qwen2Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=getattr(
                config, "num_key_value_heads", config.num_attention_heads
            ),
            rope_theta=getattr(config, "rope_theta", 10000.0)
        )
        self.mlp = Qwen2MLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        kv_cache: KVCache,
        attn_metadata: AttentionMetadata,
        residual: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)

        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            kv_cache=kv_cache,
            attn_metadata=attn_metadata
        )
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual

class Qwen2Model(nn.Module):

    def __init__(self, config:Qwen2Config) -> None:
        super().__init__()
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList([Qwen2DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self, 
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_caches: List[KVCache],
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for i in range(len(self.layers)):
            layer = self.layers[i]
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                kv_cache=kv_caches[i],
                attn_metadata=attn_metadata,
                residual=residual,
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen2ForCausalLM(nn.Module):
    
    def __init__(self, config) -> None:
        super().__init__()
        self.model = Qwen2Model(config)
        # The output embedding (unembedding) maps the final hidden states to
        # vocabulary logits. The sampler uses its weight matrix for that.
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
        )
        self.sampler = Sampler(config.vocab_size)
        self.tie_word_embeddings = getattr(
            config, "tie_word_embeddings", False
        )
        # Share the embedding matrix instead of allocating a second copy of
        # it. For a 3B model with a 152k vocabulary this saves ~600 MB on the
        # GPU, which matters a lot on 8 GB cards.
        if self.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self, 
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kv_caches: List[KVCache],
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        hidden_states = self.model(input_ids, positions, kv_caches, attn_metadata)
        # Sampling is not part of the model forward pass. The engine/worker
        # will sample from the hidden states once generation is implemented.
        return hidden_states

    def sample(
        self,
        hidden_states: torch.Tensor,
        sampling_metadata: SamplerMetadata,
    ) -> Optional[SamplerOutput]:
        return self.sampler(
            self.lm_head.weight,
            hidden_states,
            sampling_metadata,
        )

    def load_weights(
        self, 
        model_name_or_path: str,
        local_dir: str,
        use_np_weights: bool = False,
    ):
        from src.model_executor.model_loader import load_hf_weights

        params = dict(self.named_parameters())
        loaded = set()
        for name, weight in load_hf_weights(
            model_name_or_path,
            local_dir,
            use_np_weights,
        ):
            param = params.get(name)
            if param is None:
                continue
            # Copy directly (CPU -> GPU). Calling `.to(device=...)` first
            # allocates a full-size temporary on the GPU, which can OOM while
            # the model weights are already consuming most of the memory.
            param.data.copy_(weight)
            loaded.add(name)

        missing = set(params) - loaded
        # Some checkpoints with tied word embeddings do not store a separate
        # `lm_head.weight`. In that case reuse the input embedding matrix.
        if (
            "lm_head.weight" in missing
            and self.tie_word_embeddings
            and "model.embed_tokens.weight" in loaded
        ):
            params["lm_head.weight"].data.copy_(
                params["model.embed_tokens.weight"].data
            )
            missing.discard("lm_head.weight")

        if missing:
            raise ValueError(
                f"Missing weights for {len(missing)} parameters: "
                f"{sorted(missing)[:5]}"
            )

