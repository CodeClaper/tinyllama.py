from dataclasses import dataclass
from enum import IntEnum
from functools import cached_property

import torch

from typing import Dict, List, Optional, Tuple, Union
from src.sequence_data import SequenceData
from src.utils import in_wsl

_SAMPLING_EPS = 1e-5

class SamplerType(IntEnum):
    GREEDY = 0
    RANDOM = 1
    BEAM = 2

class SamplerParams:
    """Sample paramaters for text generation.
    Args:
        n: Number of output sequences to return for the given prompt.
        best_of: Number of output sequences that are generated from the prompt.
            From these `best_of` sequences, the top `n` sequences are returned.
            `best_of` must be greater than or equal to `n`. This is treated as
            the beam width when `use_beam_search` is True. By default, `best_of`
            is set to `n`.
        presence_penalty: Float that penalizes new tokens based on whether they
            appear in the generated text so far. Values > 0 encourage the model
            to use new tokens, while values < 0 encourage the model to repeat
            tokens.
        frequency_penalty: Float that penalizes new tokens based on their
            frequency in the generated text so far. Values > 0 encourage the
            model to use new tokens, while values < 0 encourage the model to
            repeat tokens.
        repetition_penalty: Float that penalizes new tokens based on whether
            they appear in the prompt and the generated text so far. Values > 1
            encourage the model to use new tokens, while values < 1 encourage
            the model to repeat tokens.
        temperature: Float that controls the randomness of the sampling. Lower
            values make the model more deterministic, while higher values make
            the model more random. Zero means greedy sampling.
        top_p: Float that controls the cumulative probability of the top tokens
            to consider. Must be in (0, 1]. Set to 1 to consider all tokens.
        top_k: Integer that controls the number of top tokens to consider. Set
            to -1 to consider all tokens.
        min_p: Float that represents the minimum probability for a token to be
            considered, relative to the probability of the most likely token.
            Must be in [0, 1]. Set to 0 to disable this.
        use_beam_search: Whether to use beam search instead of sampling.
        length_penalty: Float value that penalizes sequences based on their length.
        early_stopping: Controls the stopping condition for beam search. It accepts
            the following values: `True`, where the generation stops as soon as there
            are `best_of` complete candidates; `False`, where an heuristic is applied
            and the generation stops when is it very unlikey to find better canidates;
            `"never"`, where the beam search procedure only stops when there cannot be
            better candidates (canonical beam search algorithm).
        stop: List of strings that stop the generation when they are generated.
            The returned output will not contain the stop strings.
        stop_token_ids: List of tokens that stop the generation when they are
            generated. The returned output will contain the stop tokens unless
            the stop token are special tokens.
        include_stop_str_in_ouput: Wheter to include the stop strings in output
            tokens after the EOS token is generated.
        ignore_eos: Whether to ignore the EOS token and continue generating
            tokens after the EOS token is generated.
        max_tokens: Maximum number of tokens to generate per output sequence.
        min_tokens: Minimum number of tokens to generate per output sequence.
        logprobs: Number of log probabilities to return per output token.
        prompt_logprobs: Number of log probabilities to return per prompt token.
        skip_special_tokens: Wheter to skip special tokens in the output.
        space_between_special_tokens: Whether to add spaces between spacial token in the output. Default to True.
    """

    def __init__(
        self,
        n: int = 1,
        best_of: int | None = None,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
        min_p: float = 0.0,
        use_beam_search: bool = False,
        length_penalty: float = 1.0,
        early_stopping: Union[bool, str] = False,
        stop: Optional[Union[str, List[str]]] = None,
        stop_token_ids: Optional[List[int]] = None,
        include_stop_str_in_ouput: bool = False,
        ignore_eos: bool = False,
        max_tokens: int = 16,
        min_tokens: int = 0,
        logprobs: Optional[int] = None,
        prompt_logprobs: Optional[int] = None,
        skip_special_tokens: bool = True,
        space_between_special_tokens: bool = True,
    ) -> None:
        self.n = n
        self.best_of = best_of if best_of is not None else n
        self.presence_penalty = presence_penalty
        self.frequency_penalty = frequency_penalty
        self.repetition_penalty = repetition_penalty
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.use_beam_search = use_beam_search
        self.length_penalty = length_penalty
        self.early_stopping = early_stopping
        self.stop = [stop] if isinstance(stop, str) else list(stop) if stop is not None else []
        self.stop_token_ids = stop_token_ids if stop_token_ids is not None else []
        self.include_stop_str_in_ouput = include_stop_str_in_ouput
        self.ignore_eos = ignore_eos
        self.max_tokens = max_tokens
        self.min_tokens = min_tokens
        self.logprobs = logprobs
        self.prompt_logprobs = prompt_logprobs
        self.skip_special_tokens = skip_special_tokens
        self.space_between_special_tokens = space_between_special_tokens
        # Check arguements valid.
        self._check_args()
        
    @cached_property
    def sampling_type(self) -> SamplerType:
        if self.use_beam_search:
            return SamplerType.BEAM
        if self.temperature < _SAMPLING_EPS:
            return SamplerType.GREEDY
        return SamplerType.RANDOM

    def _check_args(self) -> None:
        """Check the input arguements valid. """
        if self.n < 1:
            raise ValueError(f"n must be at least 1, got n={self.n}.")
        if self.best_of < self.n:
            raise ValueError(f"best_of must be grrater than or equal to n, got n={self.n} and best_of={self.best_of}.")
        if not -2.0 <= self.presence_penalty <= 2.0:
            raise ValueError(f"presence_penalty must be in [-2, 2], got presence_penalty={self.presence_penalty}.")
        if not -2.0 <= self.frequency_penalty <= 2.0:
            raise ValueError(f"frequency_penalty must be in [-2, 2], got frequency_penalty={self.frequency_penalty}.")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be not-negative, got temperature={self.temperature}.")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got top_p={self.top_p}.")
        if self.top_k < -1 or self.top_k == 0:
            raise ValueError(f"top_k must be -1 (disable), or at least 1, got top_k={self.top_k}.")
        if self.max_tokens < 1:
            raise ValueError(f"max_tokens must be at least 1, got max_tokens={self.max_tokens}.")
        # check beam search
        if self.use_beam_search:
            if self.best_of == 1:
                raise ValueError("best_of must be greater than 1 when using beam " f"search. Got {self.best_of}.")
            if self.temperature > 0.0:
                raise ValueError("temperature must be 0 when using beam search.")
            if self.top_p < 1.0:
                raise ValueError("top_p must be 1 when using beam search.")
            if self.top_k != -1:
                raise ValueError("top_k must be -1 when using beam search.")
        # check greedy samping.
        elif self.temperature == 0.0:
            if self.best_of > 1:
                raise ValueError("best_of must be 1 when using greedy sampling." f"Got {self.best_of}.")
            if self.top_p < 1.0:
                raise ValueError("top_p must be 1 when using greedy sampling.")
            if self.top_k != -1:
                raise ValueError("top_k must be -1 when using greedy sampling.")

        
    def __repr__(self) -> str:
        return (f"SamplerParams(n={self.n}, "
                f"best_of={self.best_of}, "
                f"presence_penalty={self.presence_penalty}, "
                f"frequency_penalty={self.frequency_penalty}, "
                f"temperature={self.temperature}, "
                f"top_p={self.top_p}, "
                f"top_k={self.top_k}, "
                f"use_beam_search={self.use_beam_search}, "
                f"stop={self.stop}, "
                f"ignore_eos={self.ignore_eos}, "
                f"max_tokens={self.max_tokens}.")

class SamplerMetadata:
    """
    Metadata for input sequences. Used in sampler.

    """

    def __init__(
        self,
        seq_groups: List[Tuple[List[int], SamplerParams]],
        seq_data: Dict[int, SequenceData],
        prompt_lens: List[int],
        selected_token_indices: torch.Tensor,
        categorized_sample_indices: Optional[Dict[SamplerType, torch.Tensor]],
        generators: Optional[List[torch.Generator]] = None,
        perform_sampling: bool = True,
    ) -> None:
        self.seq_groups = seq_groups
        self.seq_data = seq_data
        self.prompt_lens = prompt_lens
        self.selected_token_indices = selected_token_indices
        self.categorized_sample_indices = categorized_sample_indices
        self.generators = generators
        self.perform_sampling = perform_sampling
        self.num_prompts = len(prompt_lens) if prompt_lens is not None else 0

    def __repr__(self) -> str:
        return (
            "SamplingMetadata("
            f"seq_groups={self.seq_groups}, "
            f"seq_data={self.seq_data}, "
            f"prompt_lens={self.prompt_lens}, "
            f"selected_token_indices={self.selected_token_indices}, "
            f"categorized_sample_indices={self.categorized_sample_indices}), "
            f"perform_sampling={self.perform_sampling})")

@dataclass
class SamplerTensors:
    """Tensor for sampling."""
    
    temperature_tensor: torch.Tensor
    top_p_tensor: torch.Tensor
    top_k_tensor: torch.Tensor
    min_p_tensor: torch.Tensor
    presence_penaltie_tensor: torch.Tensor
    frequency_penaltie_tensor: torch.Tensor
    repetition_penaltie_tensor: torch.Tensor
    prompt_token_tensor: torch.Tensor
    output_token_tensor: torch.Tensor
    
    @classmethod
    def build_sampler_tensor(
        cls, 
        sampling_metadata: SamplerMetadata,
        vocab_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple["SamplerTensors", bool, bool, bool]:
        temperatures: List[float] = []
        top_ps: List[float] = []
        top_ks: List[int] = []
        min_ps: List[float] = []
        presence_penalties: List[float] = []
        frequency_penalties: List[float] = []
        repetition_penalties: List[float] = []
        prompt_tokens: List[List[int]] = []
        output_tokens: List[List[int]] = []
        do_penalties = False
        do_top_p_top_k = False
        do_min_p = False
        assert sampling_metadata.seq_groups is not None
        for i, seq_group in enumerate(sampling_metadata.seq_groups):
            seq_ids, sampling_params = seq_group
            temperature = sampling_params.temperature
            p = sampling_params.presence_penalty
            f = sampling_params.frequency_penalty
            r = sampling_params.repetition_penalty
            top_p = sampling_params.top_p
            min_p = sampling_params.min_p
            top_k = min(sampling_params.top_k, vocab_size)
            top_k = vocab_size if top_k == -1 else top_k
            if temperature < _SAMPLING_EPS:
                temperature = 1.0
            if not do_top_p_top_k and (top_p < 1.0 - _SAMPLING_EPS or top_k != vocab_size):
                do_top_p_top_k = True
            if not do_min_p and min_p > _SAMPLING_EPS:
                do_min_p = True
            if not do_penalties and (abs(p) >= _SAMPLING_EPS or abs(f) >= _SAMPLING_EPS or abs(r -1.0) >= _SAMPLING_EPS):
                do_penalties = True
            if (i < sampling_metadata.num_prompts 
                and sampling_metadata.prompt_lens is not None 
                and sampling_params.prompt_logprobs is not None
            ):
                prompt_len = sampling_metadata.prompt_lens[i]
                temperatures += [temperature] * (prompt_len - 1)
                top_ps += [top_p] * (prompt_len - 1)
                top_ks += [top_k] * (prompt_len - 1)
                min_ps += [min_p] * (prompt_len - 1)
                presence_penalties += [0] * (prompt_len - 1)
                frequency_penalties += [0] * (prompt_len - 1)
                repetition_penalties += [1] * (prompt_len - 1)
                prompt_tokens.extend([] for _ in range(prompt_len - 1))
                output_tokens.extend([] for _ in range(prompt_len - 1))
            for seq_id in seq_ids:
                assert sampling_metadata.seq_data is not None
                seq_data = sampling_metadata.seq_data[seq_id]
                prompt_tokens.append(seq_data.prompt_token_ids)
                output_tokens.append(seq_data.output_token_ids)
            temperatures += [temperature] * len(seq_ids)
            top_ps += [top_p] * len(seq_ids)
            top_ks += [top_k] * len(seq_ids)
            min_ps += [min_p] * len(seq_ids)
            presence_penalties += [p] * len(seq_ids)
            frequency_penalties += [f] * len(seq_ids)
            repetition_penalties += [r] * len(seq_ids)
        sampling_tensors = SamplerTensors.build_sampler_tensor_exntend(
            temperatures=temperatures,
            top_ps=top_ps,
            top_ks=top_ks,
            min_ps=min_ps,
            presence_penalties=presence_penalties,
            frequency_penalties=frequency_penalties,
            repetition_penalties=repetition_penalties,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            vocab_size=vocab_size,
            device=device,
            dtype=dtype,
        )
        return (sampling_tensors, do_penalties, do_top_p_top_k, do_min_p)

    @classmethod
    def build_sampler_tensor_exntend(
        cls, 
        temperatures: List[float], 
        top_ps: List[float],
        top_ks: List[int], 
        min_ps: List[float],
        presence_penalties: List[float],
        frequency_penalties: List[float],
        repetition_penalties: List[float],
        prompt_tokens: List[List[int]],
        output_tokens: List[List[int]], 
        vocab_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "SamplerTensors":
        pin_memory = not in_wsl()
        prompt_max_len = max(len(tokens) for tokens in prompt_tokens)
        prompt_padded_tokens = [
            tokens + [vocab_size] * (prompt_max_len - len(tokens))
            for tokens in prompt_tokens
        ]
        output_max_len = max(len(tokens) for tokens in output_tokens)
        output_padded_tokens = [
            tokens + [vocab_size] * (output_max_len - len(tokens))
            for tokens in output_tokens
        ]
        temperature_tensor = torch.tensor(
            temperatures,
            device="cpu",
            dtype=dtype,
            pin_memory=pin_memory,
        )
        top_p_tensor = torch.tensor(
            top_ps,
            device="cpu",
            dtype=dtype,
            pin_memory=pin_memory,
        )
        min_p_tensor = torch.tensor(
            min_ps,
            device="cpu",
            dtype=dtype,
            pin_memory=pin_memory,
        )
        presence_penaltie_tensor = torch.tensor(
            presence_penalties,
            device="cpu",
            dtype=dtype,
            pin_memory=pin_memory,
        )
        frequency_penaltie_tensor = torch.tensor(
            frequency_penalties,
            device="cpu",
            dtype=dtype,
            pin_memory=pin_memory,
        )
        repetition_penaltie_tensor = torch.tensor(
            repetition_penalties,
            device="cpu",
            dtype=dtype,
            pin_memory=pin_memory,
        )
        top_k_tensor = torch.tensor(
            top_ks,
            device="cpu",
            dtype=dtype,
            pin_memory=pin_memory,
        )
        prompt_token_tensor = torch.tensor(
            prompt_padded_tokens,
            device="cpu",
            dtype=dtype,
            pin_memory=pin_memory,
        )
        output_token_tensor = torch.tensor(
            output_padded_tokens,
            device="cpu",
            dtype=dtype,
            pin_memory=pin_memory,
        )
        # Because the memory is pinned, we can do non-blocking
        # transfer to device.
        return cls(
            temperature_tensor=temperature_tensor.to(device=device, non_blocking=True),
            top_p_tensor=top_p_tensor.to(device=device, non_blocking=True),
            top_k_tensor=top_k_tensor.to(device=device, non_blocking=True),
            min_p_tensor=min_p_tensor.to(device=device, non_blocking=True),
            presence_penaltie_tensor=presence_penaltie_tensor.to(device=device, non_blocking=True),
            frequency_penaltie_tensor=frequency_penaltie_tensor.to(device=device, non_blocking=True),
            repetition_penaltie_tensor=repetition_penaltie_tensor.to(device=device, non_blocking=True),
            prompt_token_tensor=prompt_token_tensor.to(device=device, non_blocking=True),
            output_token_tensor=output_token_tensor.to(device=device, non_blocking=True),
        )

PromptLogprobs = List[Optional[Dict[int, float]]]
SampleLogprobs = List[Dict[int, float]]

