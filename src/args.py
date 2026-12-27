import argparse
from dataclasses import dataclass
import dataclasses
from typing import Optional, Tuple

from src.config import ModelConfig, CacheConfig, SchedulerConfig, LoRAConfig

@dataclass
class EngineArgs:
    """Arguments for the engine."""
    model: str
    tokenizer: Optional[str] = None
    tokenizer_mode: str = 'auto'
    trust_remote_code: bool = False
    download_dir: Optional[str] = None
    local_dir: Optional[str] = None 
    dtype: str = 'auto'
    use_np_weights: bool = True
    max_model_len: Optional[int] = None
    block_size: int = 16
    swap_space: int = 4  #GiB
    enable_prefix_caching: bool = False
    gpu_memory_utilization: float = 0.90
    max_num_batched_tokens: Optional[int] = None
    max_num_seqs: int = 256
    max_paddings: int = 256
    enable_lora: bool = False
    max_loras: int = 1
    max_lora_rank: int = 16
    max_cpu_loras: Optional[int] = None


    def __post_init__(self):
        if self.tokenizer is None:
            self.tokenizer = self.model
    
    @classmethod
    def from_cli_args(cls, args: argparse.Namespace) -> "EngineArgs":
        # Get the list of attributes of the dataclass.
        attrs = [attr.name for attr in dataclasses.fields(cls)]
        # Set the attributes from the parsed arguments.
        return cls(**{attr: getattr(args, attr) for attr in attrs})
        
    def create_engine_configs(self) -> Tuple[ModelConfig, CacheConfig, SchedulerConfig, Optional[LoRAConfig]]:
        model_config = ModelConfig(
            model=self.model, 
            tokenizer=self.tokenizer,
            tokenizer_mode=self.tokenizer_mode,
            trust_remote_code=self.trust_remote_code,
            dtype=self.dtype, 
            download_dir=self.download_dir, 
            local_dir=self.local_dir, 
            use_np_weights=self.use_np_weights,
            max_model_len=self.max_model_len,
        )
        cache_config = CacheConfig(
            block_size=self.block_size, 
            swap_space=self.swap_space,
            gpu_memory_utilization=self.gpu_memory_utilization,
            enable_prefix_caching=self.enable_prefix_caching,
        )
        scheduler_config = SchedulerConfig(
            max_num_batched_tokens=self.max_num_batched_tokens,
            max_num_seqs=self.max_num_seqs,
            max_model_len=model_config.max_model_len,
            max_paddings=self.max_paddings,
        )
        max_cpu_loras=(
            (self.max_cpu_loras if self.max_cpu_loras and self.max_cpu_loras > 0 else None) 
            if self.enable_lora else None
        )
        lora_config = LoRAConfig(
            max_lora_rank=self.max_lora_rank,
            max_loras=self.max_loras,
            max_cpu_loras=max_cpu_loras,
        ) if self.enable_lora else None

        return (model_config, cache_config, scheduler_config, lora_config)

