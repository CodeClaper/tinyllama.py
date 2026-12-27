import sys

import torch

from dataclasses import dataclass
from typing import ClassVar, Optional
from loguru import logger
from transformers import AutoConfig, PretrainedConfig

_Gib = 1 << 30

def get_head_size(hf_config: PretrainedConfig) -> int:
    """Return the attention head size for a HuggingFace config."""
    text_config = getattr(hf_config, "text_config", hf_config)

    # Some models (e.g. Qwen3) set head_dim explicitly, and it is not
    # necessarily equal to hidden_size // num_attention_heads.
    head_dim = getattr(text_config, "head_dim", None)
    if head_dim is not None:
        return head_dim

    hidden_size = getattr(text_config, "hidden_size", None)
    if hidden_size is None:
        hidden_size = text_config.d_model  # encoder-decoder configs

    num_heads = text_config.num_attention_heads
    if hidden_size % num_heads != 0:
        raise ValueError(
            f"hidden_size ({hidden_size}) is not divisible by "
            f"num_attention_heads ({num_heads})"
        )
    return hidden_size // num_heads


class ModelConfig:
    """
    Configuration for the model.

    Args:
        model: Name or path of the HuggingFace model to use.
        tokenizer: Name or path of the HuggingFace tokenizer to use.
        tokenizer_mode: Tokenizer mode. "auto" will use the fast tokenizer if avaliable.
            and "slow" will always use the slow tokenizer.
        trust_remote_code: Trust remote code (e.g., from HuggingFace) when downloading 
            the model and tokenizer.
        dtype: Data type for model weights and activations. The "auto" option will use
            FP16 precision for FP32 and FP16 models. And BF16 precision for BF16 models.
        max_model_len: Maximum length of a sequence(including prompt and output). 
            If None, will be derived from the model.
    """

    def __init__(
        self,
        model: str,
        tokenizer: str,
        tokenizer_mode: str,
        trust_remote_code: bool,
        dtype: str,
        download_dir: Optional[str],
        local_dir: Optional[str],
        use_np_weights: bool,
        max_model_len: Optional[int] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.tokenizer_mode = tokenizer_mode
        self.trust_remote_code = trust_remote_code
        self.download_dir = download_dir
        self.local_dir = local_dir
        self.use_np_weights = use_np_weights

        if local_dir and download_dir:
            raise ValueError("--local-dir and --download-dir are mutually exclusive.")
        if local_dir:
            self.model_path = local_dir
            self.local_files_only = True
            logger.info(f"Load {model} from local directory.")
        else:
            self.model_path = model
            self.local_files_only = False
            logger.info(f"Load {model} by downloading.")

        hf_kwargs = {}
        if download_dir:
            hf_kwargs["cache_dir"] = download_dir
        self.hf_config: PretrainedConfig = AutoConfig.from_pretrained(
            self.model_path,
            local_files_only=self.local_files_only,
            **hf_kwargs,
        )
        self.dtype = _get_and_verify_dtype(self.hf_config, dtype)
        self.max_model_len = _get_and_verify_max_len(self.hf_config, max_model_len)

    def get_head_size(self) -> int:
        """Return the attention head size for a HuggingFace config."""
        return get_head_size(self.hf_config)
    
    def get_num_layers(self) -> int:
        """Return the number of layers for a HuggingFace config."""
        text_config = getattr(self.hf_config, "text_config", self.hf_config)

        for attr in (
            "num_hidden_layers",
            "num_decoder_layers",
            "num_layers",
            "n_layer",
        ):
            num_layers = getattr(text_config, attr, None)
            if num_layers is not None:
                return num_layers

        raise AttributeError(
            "Cannot determine the number of layers from the HuggingFace "
            f"config of type {type(text_config).__name__}."
        )

    def get_num_heads(self) -> int:
        """Return the number of attention heads for a HuggingFace config."""
        text_config = getattr(self.hf_config, "text_config", self.hf_config)

        for attr in ("num_attention_heads", "n_head"):
            num_heads = getattr(text_config, attr, None)
            if num_heads is not None:
                return num_heads

        raise AttributeError(
            "Cannot determine the number of attention heads from the "
            f"HuggingFace config of type {type(text_config).__name__}."
        )

    def get_num_kv_heads(self) -> int:
        """Return the number of key/value heads for a HuggingFace config."""
        text_config = getattr(self.hf_config, "text_config", self.hf_config)

        num_kv_heads = getattr(text_config, "num_key_value_heads", None)
        if num_kv_heads is not None:
            return num_kv_heads

        # Multi-head attention: one key/value head per query head.
        return self.get_num_heads()

    def get_sliding_window(self) -> Optional[int]:
        """Get the sliding window size or None if disabled."""
        
        # Some models, like Qwen2, Qwen1.5, use `use_sliding_window` in addition
        # to sliding window size. We check if that filed is present.
        text_config = getattr(self.hf_config, "text_config", self.hf_config)
        if (hasattr(text_config, "use_sliding_window")
                and not text_config.use_sliding_window):
            return None
        return getattr(text_config, "sliding_window", None)


class CacheConfig:
    """
    Configuration for cache.
    
    Args:
        block_size: Size of a cache block in mumber of tokens.
        swap_space: Size of the CPU swap space per GPU(in GiB).
        gpu_memory_utilication: Fraction of GPU memory to use for the Engine execution.
        enable_prefix_caching: Number of GPU blocks to use. 
    """

    def __init__(
        self,
        block_size: int,
        swap_space: int,
        gpu_memory_utilization: float,
        sliding_window: Optional[int] = None,
        enable_prefix_caching: bool = False,
    ) -> None:
        self.block_size = block_size
        self.gpu_memory_utilization = gpu_memory_utilization
        self.swap_space_bytes = swap_space * _Gib
        self.num_gpu_blocks = 0
        self.num_cpu_blocks = 0
        self.sliding_window = sliding_window
        self.enable_prefix_caching = enable_prefix_caching
        self._verify_args()

    def _verify_args(self):
        if self.gpu_memory_utilization > 1.0:
            raise ValueError(f"GPU memory utilization must be less than 1.0. Got {self.gpu_memory_utilization}")


class SchedulerConfig:
    """
    Schduler configuration.

    Args:
        max_num_batched_tokens: Maximum number of tokens to be process in a single iteration.
        max_num_seqs: Maximum number of sequences to be processed in a single iteration.
        max_model_len: Maximum length of a sequence(including prompt and generated text).
        max_paddings: Maximum number of paddings to be added to a batch.
    """
    def __init__(
        self,
        max_num_batched_tokens: Optional[int],
        max_num_seqs: int,
        max_model_len: int,
        max_paddings: int,
    ):  
        if max_num_batched_tokens is not None:
            self.max_num_batched_tokens = max_num_batched_tokens
        else:
            # If max_model_len is too short, use 2048 as the default value for 
            # higher throught.
            self.max_num_batched_tokens = max(max_model_len, 2048)
        self.max_num_seqs = max_num_seqs
        self.max_model_len = max_model_len
        self.max_paddings = max_paddings
        self._verify_args()

    def _verify_args(self) -> None:
        if self.max_num_batched_tokens < self.max_model_len:
            raise ValueError(
                f"max_num_batched_tokens ({self.max_num_batched_tokens}) is "
                f"smaller than max_model_len ({self.max_model_len}). "
                "This effectively limits the maximum sequence length to "
                "max_num_batched_tokens and makes vLLM reject longer "
                "sequences. Please increase max_num_batched_tokens or "
                "decrease max_model_len."
            )
        if self.max_num_batched_tokens < self.max_num_seqs:
            raise ValueError(
                f"max_num_batched_tokens ({self.max_num_batched_tokens}) must "
                "be greater than or equal to max_num_seqs "
                f"({self.max_num_seqs})."
            )

@dataclass
class LoRAConfig:
    max_lora_rank: int
    max_loras: int
    max_cpu_loras: Optional[int] = None
    lora_dtype: Optional[torch.dtype] = None
    lora_extra_vocab_size: int = 256
    lora_vocab_padding_size: ClassVar[int] = 256

    def __post_init__(self):
        possible_max_ranks = (8, 16, 32, 64)
        possible_lora_extra_vocab_size = (0, 256, 512)
        if self.max_lora_rank not in possible_max_ranks:
            raise ValueError(
                f"max_lora_rank ({self.max_lora_rank}) must be one of "
                f"{possible_max_ranks}.")
        if self.lora_extra_vocab_size not in possible_lora_extra_vocab_size:
            raise ValueError(
                f"lora_extra_vocab_size ({self.lora_extra_vocab_size}) "
                f"must be one of {possible_lora_extra_vocab_size}.")
        if self.max_loras < 1:
            raise ValueError(f"max_loras ({self.max_loras}) must be >= 1.")
        if self.max_cpu_loras is None:
            self.max_cpu_loras = self.max_loras
        elif self.max_cpu_loras < self.max_loras:
            raise ValueError(
                f"max_cpu_loras ({self.max_cpu_loras}) must be >= "
                f"max_num_seqs ({self.max_loras})")


_STR_DTYPE_TO_TORCH_DTYPE = {
    "half": torch.float16,
    "float16": torch.float16,
    "float": torch.float32,
    "bfloat16": torch.bfloat16
}

def _get_and_verify_dtype(
    hf_config: PretrainedConfig,
    dtype: str
):
    config_dtype = getattr(hf_config, "dtype", None)
    if config_dtype is None:
        config_dtype = torch.float32
    
    dtype = dtype.lower()
    if dtype == 'auto':
        if config_dtype == torch.float32:
            torch_dtype = torch.float16
        else:
            torch_dtype = config_dtype
    else:
        if dtype not in _STR_DTYPE_TO_TORCH_DTYPE:
            raise ValueError(f"Unknown dtype: {dtype}")
        torch_dtype = _STR_DTYPE_TO_TORCH_DTYPE[dtype]

    if torch_dtype != config_dtype:
        if torch_dtype == torch.float32 or config_dtype == torch.float32:
            pass
        else:
            logger.warning(f"Casting {config_dtype} to {torch_dtype}")

    if torch_dtype == torch.bfloat16:
        compute_capability = torch.cuda.get_device_capability()
        if compute_capability[0] < 8:
            gpu_name = torch.cuda.get_device_name()
            raise ValueError(
                "Bfloat16 is only supported on GPUs with compute capability "
                f"of at least 8.0. Your {gpu_name} GPU has compute capability "
                f"{compute_capability[0]}.{compute_capability[1]}."
            )
    return torch_dtype


def _get_and_verify_max_len(
    hf_config: PretrainedConfig,
    max_model_len: Optional[int],
) -> int:
    """Get and verify the model's maximum length."""
    derived_max_model_len = sys.maxsize
    max_len_key = None
    possible_keys = [
        # OPT
        "max_position_embeddings",
        # GPT-2
        "n_positions",
        # MPT
        "max_seq_len",
        # ChatGLM2
        "seq_length",
        # Others
        "max_sequence_length",
        "max_seq_length",
        "seq_len",
    ]
    for key in possible_keys:
        max_len_key = getattr(hf_config, key, None)
        if max_len_key is not None:
            derived_max_model_len = min(derived_max_model_len, max_len_key)
    if derived_max_model_len == sys.maxsize:
        if max_model_len is not None:
            # If max_model_len is specified, we use it.
            return max_model_len

        default_max_len = 2048
        logger.warning(
            "The model's config.json does not contain any of the following "
            "keys to determine the original maximum length of the model: "
            f"{possible_keys}. Assuming the model's maximum length is "
            f"{default_max_len}.")
        derived_max_model_len = default_max_len

    rope_scaling = getattr(hf_config, "rope_scaling", None)
    if rope_scaling is None:
        rope_scaling = getattr(hf_config, "rope_parameters", None)
    if rope_scaling is not None:
        rope_type = rope_scaling.get("type", rope_scaling.get("rope_type"))
        scaling_factor = rope_scaling.get("factor")
        if rope_type == "yarn":
            derived_max_model_len = rope_scaling[
                "original_max_position_embeddings"]
        if scaling_factor is not None:
            derived_max_model_len *= scaling_factor

    if max_model_len is None:
        return int(derived_max_model_len)
    if max_model_len > derived_max_model_len:
        raise ValueError(
            f"User-specified max_model_len ({max_model_len}) is greater than "
            f"the derived max_model_len ({max_len_key}={derived_max_model_len}"
            " in model's config.json). This may lead to incorrect model "
            "outputs or CUDA errors. Make sure the value is correct and "
            "within the model context size.")
    return int(max_model_len)






