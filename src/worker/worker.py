import torch
import random
import numpy as np

from typing import Dict, List, Optional, Tuple, Set, Union
from src.attention.backends.abstract import AttentionMetadata
from src.attention.selector import get_attn_backend
from src.config import CacheConfig, ModelConfig, SchedulerConfig
from src.core.cache_engine import CacheEgnine
from src.lora.request import LoRARequest
from src.model_executor.model_loader import load_model
from src.sampler_params import SamplerMetadata, SamplerParams, SamplerType
from src.sequence import SequenceGroupMetadata, SequenceOutputs
from src.sequence_data import SequenceData
from src.utils import Device, in_wsl

class Worker:
    """A worker class that executes the model on a device."""

    def __init__(
        self,
        cache_config: CacheConfig,
        model_config: ModelConfig,
        schduler_config: SchedulerConfig,
    ) -> None:
        self.model_config = model_config
        self.schduler_config = schduler_config
        self.model = load_model(self.model_config)
        self.cache_engine = CacheEgnine(
            cache_config=cache_config,
            model_config=model_config,
        )
        self.cache_events = self.cache_engine.events
        self.block_size = cache_config.block_size
        self.attn_backend = get_attn_backend(
            self.model_config.dtype 
            if model_config is not None 
            else torch.get_default_dtype()
        )
        self.sliding_window = model_config.get_sliding_window()
        self.device = next(self.model.parameters()).device

    def _prepare_inputs(
        self, 
        seq_group_metadata_list: List[SequenceGroupMetadata]
    ) -> Tuple[torch.Tensor, torch.Tensor, AttentionMetadata, SamplerMetadata]:
        is_prompt = any(seq_group_metadata.is_prompt 
                        for seq_group_metadata in seq_group_metadata_list)
        if is_prompt:
            (input_tensor, position_tensor, attn_metadata) = self._prepare_prompt(seq_group_metadata_list)
        else:
            (input_tensor, position_tensor, attn_metadata) = self._prepare_decode(seq_group_metadata_list)

        sampling_metadata = self._prepare_sample(
                seq_group_metadata_list=seq_group_metadata_list, 
                prompt_lens=attn_metadata.get_prompt_lens(), 
                subquery_lens=attn_metadata.get_subquery_lens(),
        )
        return (input_tensor, position_tensor, attn_metadata, sampling_metadata)

    
    def _prepare_prompt(
        self, 
        seq_group_metadata_list: List[SequenceGroupMetadata]
    ) -> Tuple[torch.Tensor, torch.Tensor, AttentionMetadata]:
        assert len(seq_group_metadata_list) > 0
        seq_groups: List[Tuple[List[int], SamplerParams]] = []
        input_tokens: List[int] = []
        input_postions: List[int] = []
        slot_mappings: List[int] = []
        lora_requests: Set[LoRARequest] = set()
        lora_index_mapping: List[int] = []
        lora_prompt_mapping: List[int] = []

        # Add prompt tokens.
        context_lens: List[int] = []
        prompt_lens: List[int] = []
        subquery_lens: List[int] = []
        prefix_block_tables: List[List[int]] = []
        for seq_group_metadata in seq_group_metadata_list:
            assert seq_group_metadata.is_prompt
            seq_ids = list(seq_group_metadata.seq_data.keys())
            assert len(seq_ids) == 1
            seq_groups.append((seq_ids, seq_group_metadata.sampling_params))
            
            # Use any sequence in the group.
            seq_id = seq_ids[0]
            seq_data = seq_group_metadata.seq_data[seq_id]
            computed_len = seq_data.get_num_computed_tokens()
            token_chunk_size = seq_group_metadata.get_token_chunk_size()

            #NOTE: we should use get_len() here, because in case of preemption.
            # It contains ouput tokens.
            prefill_end = min(seq_data.get_len(), computed_len + token_chunk_size)
            prompt_tokens = seq_data.get_token_ids()[computed_len:prefill_end]
            prompt_len = len(prompt_tokens)
            # Roght now, the prefill_len is always same as the lenth of sequence.
            # However, onece chunked prefill is introduced, this assumption can 
            # be changed.
            assert prefill_end == seq_data.get_len()
            prompt_lens.append(prompt_len)
            
            computed_block_nums = seq_group_metadata.computed_block_nums
            if (computed_block_nums is not None 
                and len(computed_block_nums) > 0
                and self.sliding_window is None
            ):
                # Prefix prefill is not supported with sliding window.
                computed_len = len(computed_block_nums) * self.block_size
                prompt_tokens = prompt_tokens[computed_len:]
                prefix_block_tables.append(computed_block_nums)
            else:
                prefix_block_tables.append([])
                # Right now, prefill start is always 0.
                assert computed_len == 0

            # Actual prompt lens.
            context_lens.append(computed_len)
            subquery_lens.append(prompt_len - computed_len)

            input_tokens.extend(prompt_tokens)
            #NOTE: here we assume that the first token in the prompt
            # is always the first token in the sequence.
            input_postions.extend(list(range(computed_len, prefill_end)));
            
            lora_id = seq_group_metadata.get_lora_id()
            if lora_id > 0:
                assert seq_group_metadata.lora_request is not None
                lora_requests.add(seq_group_metadata.lora_request)

            lora_index_mapping += [lora_id] * (prompt_len - computed_len)
            lora_prompt_mapping.extend([lora_id] * (prompt_len - computed_len if seq_group_metadata.sampling_params.prompt_logprobs else 1))

            if seq_group_metadata.block_tables is None:
                # During memory profiling, the block table are not initialized
                # yet. In this case, we just use a dummy slot mapping.
                slot_mappings.extend([-1] * prompt_len)
                continue
            
            block_table = seq_group_metadata.block_tables[seq_id]
            start_idx = 0
            if self.sliding_window is not None:
                assert computed_len == 0, (
                    "Prefix caching is currently not supported with "
                    "sliding window attention")
                start_idx = max(0, prompt_len - self.sliding_window)

            for i in range(prompt_len):
                if i < start_idx:
                    slot_mappings.append(-1)
                    continue

                block_idx = block_table[i // self.block_size]
                block_offset = i % self.block_size
                slot = block_idx * self.block_size + block_offset
                slot_mappings.append(slot)
        
        max_prompt_block_table_len = max(len(t) for t in prefix_block_tables)
        block_tables = self._make_tensor_with_pad(
            x=prefix_block_tables,
            max_len=max_prompt_block_table_len,
            pad=0,
            dtype=torch.int,
            device=self.device
        )

        # Optimization: Pad the input length to be a alignment of 8.
        # This is requried for utilizing the Tensor Cores in NVIDIA GPUs.
        input_tokens = self._pad_to_aligment(input_tokens, alignment=8)
        input_postions = self._pad_to_aligment(input_postions, alignment=8)
        slot_mappings = self._pad_to_aligment(slot_mappings, alignment=8, pad=-1)

        input_tensor = torch.tensor(input_tokens, dtype=torch.long, device=self.device)
        position_tensor = torch.tensor(input_postions, dtype=torch.long, device=self.device)
        slot_mapping_tensor = torch.tensor(slot_mappings, dtype=torch.long, device=self.device)

        max_prompt_len = max(prompt_lens, default=0)
        max_subquery_len = max(subquery_lens)
        assert max_subquery_len > 0
        num_prompt_tokens = len(input_tokens)

        prompt_lens_tensor = torch.tensor(prompt_lens, dtype=torch.long, device=self.device)
        context_lens_tensor = torch.tensor(context_lens, dtype=torch.int32, device=self.device)
        seq_start_loc = torch.zeros(prompt_lens_tensor.shape[0] + 1, dtype=torch.int32, device=self.device)
        subquery_lens_tensor = torch.tensor(subquery_lens, dtype=torch.long, device=self.device)
        subquery_start_loc = torch.zeros(subquery_lens_tensor.shape[0] + 1, dtype=torch.int32, device=self.device)
        torch.cumsum(prompt_lens_tensor, dim=0, dtype=seq_start_loc.dtype, out=seq_start_loc[1:])
        torch.cumsum(subquery_lens_tensor, dim=0, dtype=subquery_start_loc.dtype, out=subquery_start_loc[1:])
        # The alignment padding is appended after the packed prompt tokens.
        # Account for it in the final sequence so that the cumulative lengths
        # cover every query token (the padded queries are masked out causally).
        seq_start_loc[-1] = num_prompt_tokens
        if prompt_lens:
            last_prompt_len = num_prompt_tokens - sum(prompt_lens[:-1])
            max_prompt_len = max(max_prompt_len, last_prompt_len)

        attn_metadata = self.attn_backend.make_metadata(
            is_prompt=True,
            slot_mapping=slot_mapping_tensor,
            prompt_lens=prompt_lens,
            prompt_lens_tensor=prompt_lens_tensor,
            num_prompt_tokens=num_prompt_tokens,
            num_generation_tokens=0,
            subquery_lens=subquery_lens,
            max_subquery_len=max_subquery_len,
            max_context_len=None,
            max_prompt_len=max_prompt_len,
            subquery_start_loc=subquery_start_loc,
            seq_start_loc=seq_start_loc,
            context_lens=context_lens_tensor,
            block_tables=block_tables,
            use_cuda_graph=False,
            kv_cache_dtype="auto",
        )

        return (input_tensor, position_tensor, attn_metadata)

    def _prepare_decode(
        self,
        seq_group_metadata_list: List[SequenceGroupMetadata]
    ) -> Tuple[torch.Tensor, torch.Tensor, AttentionMetadata]:
        assert len(seq_group_metadata_list) > 0
        input_tokens: List[int] = []
        input_postions: List[int] = []
        slot_mappings: List[int] = []
        context_lens: List[int] = []
        block_tables: List[List[int]] = []
        lora_requests: Set[LoRARequest] = set()
        lora_index_mapping: List[int] = []
        lora_prompt_mapping: List[int] = []

        for seq_group_metadata in seq_group_metadata_list:
            assert not seq_group_metadata.is_prompt
            seq_ids = list(seq_group_metadata.seq_data.keys())
            
            lora_id = seq_group_metadata.get_lora_id()
            if lora_id > 0:
                assert seq_group_metadata.lora_request is not None
                lora_requests.add(seq_group_metadata.lora_request)
            
            for seq_id in seq_ids:
                seq_data = seq_group_metadata.seq_data[seq_id]
                generate_token = seq_data.get_last_token_id()
                input_tokens.append(generate_token)

                seq_len = seq_data.get_len()
                postion = seq_len - 1
                input_postions.append(postion)

                context_len = seq_len if self.sliding_window is None else min(seq_len, self.sliding_window)
                context_lens.append(context_len)
                
                assert seq_group_metadata.block_tables is not None 
                block_table = seq_group_metadata.block_tables[seq_id]
                block_idx = block_table[postion // self.block_size]
                block_offset = postion % self.block_size
                slot = block_idx * self.block_size + block_offset
                slot_mappings.append(slot)
                lora_index_mapping.append(lora_id)
                lora_prompt_mapping.append(lora_id)

                if self.sliding_window is not None:
                    sliding_window_blocks = self.sliding_window // self.block_size
                    block_table = block_table[-sliding_window_blocks:]
                block_tables.append(block_table)

        max_context_len = max(context_lens)
        max_block_table_len = max(len(block_table) for block_table in block_tables)
        block_tables_tensor = self._make_tensor_with_pad(
            x=block_tables,
            max_len=max_block_table_len,
            pad=0,
            dtype=torch.int,
            device=self.device,
        )

        # Decoding processes one token per sequence. Do not pad here: the
        # paged-attention kernel treats the query batch dimension as the number
        # of sequences, so extra padded rows would be interpreted as sequences.
        input_tensor = torch.tensor(input_tokens, dtype=torch.long, device=self.device)
        position_tensor = torch.tensor(input_postions, dtype=torch.long, device=self.device)
        slot_mapping_tensor = torch.tensor(slot_mappings, dtype=torch.long, device=self.device)
        context_lens_tensor = torch.tensor(context_lens, dtype=torch.int32, device=self.device)
        attn_metadata = self.attn_backend.make_metadata(
            is_prompt=False,
            slot_mapping=slot_mapping_tensor,
            prompt_lens=None,
            prompt_lens_tensor=None,
            num_prompt_tokens=0,
            num_generation_tokens=len(input_tokens),
            subquery_lens=None,
            max_subquery_len=None,
            max_context_len=max_context_len,
            max_prompt_len=None,
            subquery_start_loc=None,
            seq_start_loc=None,
            context_lens=context_lens_tensor,
            block_tables=block_tables_tensor,
            use_cuda_graph=False,
            kv_cache_dtype="auto",
        )
        return (input_tensor, position_tensor, attn_metadata)

    def _prepare_sample(
        self,
        seq_group_metadata_list: List[SequenceGroupMetadata],
        prompt_lens: List[int],
        subquery_lens: Optional[List[int]],
    ) -> SamplerMetadata:
        seq_groups: List[Tuple[List[int], SamplerParams]] = []
        selected_token_indices: List[int] = []
        selected_token_start_idx = 0
        categorized_sample_indices = {t: [] for t in SamplerType}
        categorized_sample_indices_start_idx = 0
        max_subquery_len = max(subquery_lens) if subquery_lens else 1

        for i, seq_group_metadata in enumerate(seq_group_metadata_list):
            seq_ids = list(seq_group_metadata.seq_data.keys())
            sampling_params = seq_group_metadata.sampling_params
            seq_groups.append((seq_ids, sampling_params))

            if seq_group_metadata.is_prompt:
                assert len(seq_ids) == 1
                assert subquery_lens is not None
                subquery_len = subquery_lens[i]
                if sampling_params.prompt_logprobs is not None:
                    #NOTE: prompt token positions do not need sample, skip.
                    categorized_sample_indices_start_idx += subquery_len - 1
                categorized_sample_indices[sampling_params.sampling_type].append(categorized_sample_indices_start_idx)
                categorized_sample_indices_start_idx += 1

                if sampling_params.prompt_logprobs is not None:
                    selected_token_indices.extend(range(selected_token_start_idx, selected_token_start_idx + subquery_len - 1))
                selected_token_indices.append(selected_token_start_idx + subquery_len - 1)
                selected_token_start_idx += max_subquery_len
            else:
                num_seqs = len(seq_ids)
                selected_token_indices.extend(range(selected_token_start_idx, selected_token_start_idx + num_seqs))
                selected_token_start_idx += num_seqs

                categorized_sample_indices[sampling_params.sampling_type].extend(
                    range(categorized_sample_indices_start_idx, categorized_sample_indices_start_idx + num_seqs)
                )
                categorized_sample_indices_start_idx += num_seqs
        pin_memory = not in_wsl()
        selected_token_indices_tensor = self._async_h2d(selected_token_indices, dtype=torch.long, pin_memory=pin_memory)
        categorized_sample_indices = {
            t: self._async_h2d(seq_ids, dtype=torch.int, pin_memory=pin_memory)
            for t, seq_ids in categorized_sample_indices.items()
        }
        seq_data: Dict[int, SequenceData] = {}
        for seq_group_metadata in seq_group_metadata_list:
            seq_data.update(seq_group_metadata.seq_data)

        sampling_metadata = SamplerMetadata(
            seq_groups=seq_groups,
            seq_data=seq_data,
            prompt_lens=prompt_lens,
            selected_token_indices=selected_token_indices_tensor,
            categorized_sample_indices=categorized_sample_indices,
        )
        return sampling_metadata

    @torch.inference_mode()
    def profile_num_available_blocks(
        self,
        block_size: int,
        cpu_swap_space: int,
        gpu_memory_utilization: float,
    ) -> Tuple[int, int]:
        """
        Profile the memory usage of the model and get the maxium number of cache
        blocks than can be allocated with the remaining free memory.
        """
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_host_memory_stats()

        sample_params = SamplerParams(top_p=0.99, top_k=-1)
        max_num_batched_tokens = self.schduler_config.max_num_batched_tokens
        max_num_seqs = self.schduler_config.max_num_seqs
        seqs: List[SequenceGroupMetadata] = []
        for group_id in range(max_num_seqs):
            seq_len = (max_num_batched_tokens // max_num_seqs + (group_id < max_num_batched_tokens % max_num_seqs))
            seq_data = SequenceData(prompt_token_ids=[0] * seq_len)
            seq = SequenceGroupMetadata(
                request_id=str(group_id),
                is_prompt=True,
                seq_data={group_id: seq_data},
                sampling_params=sample_params,
                block_tables=None,
            )
            seqs.append(seq)
        input_tokens, input_postions, attn_metadata, _ = self._prepare_inputs(seqs)
        num_layers = self.model_config.get_num_layers()
        self.model(
            input_ids=input_tokens,
            positions=input_postions,
            kv_caches=[(None, None)] * num_layers,
            attn_metadata=attn_metadata,
        )

        # Calculate the number of blocks that can be allocated with 
        # the profiled peak memory.
        torch.cuda.synchronize(self.device)
        peak_memory = torch.cuda.max_memory_allocated(self.device)
        total_gpu_memory = torch.cuda.get_device_properties(self.device).total_memory
        cache_block_size = self.cache_engine.calculate_cache_block_size(block_size)
        assert total_gpu_memory * gpu_memory_utilization - peak_memory >= 0, "Not enough GPU memory to run the engine."
        num_gpu_blocks = int((total_gpu_memory * gpu_memory_utilization - peak_memory) // cache_block_size)
        num_cpu_blocks = int(cpu_swap_space // cache_block_size)
        
        # Reset the seed to ensure that the random state is not
        # affected by the model initialization and profiling.
        self.set_random_seed(0)
        return num_gpu_blocks, num_cpu_blocks
    
    @torch.inference_mode()
    def execute_model(
        self, 
        seq_group_metadata_list: List[SequenceGroupMetadata],
        blocks_to_swap_in: Dict[int, int],
        blocks_to_swap_out: Dict[int, int],
        blocks_to_copy: Dict[int, List[int]],
    ) -> Dict[int, SequenceOutputs]:
        # Swap cache.
        self._cache_swap(blocks_to_swap_in, blocks_to_swap_out, blocks_to_copy)

        input_tensor, position_tensor, attn_metadata, sampling_metadata = self._prepare_inputs(seq_group_metadata_list)
        kv_caches = self.cache_engine.get_kv_cache(Device.GPU)

        # Execute the model.
        hidden_states = self.model(
            input_ids=input_tensor,
            positions=position_tensor,
            kv_caches=kv_caches,
            attn_metadata=attn_metadata,
        )

        # Sample the next token.
        sample = getattr(self.model, 'sample', None)
        assert sample, f"Logic error, model {self.model_config.model} not implememt <sample> method."
        output = sample(
            hidden_states=hidden_states, 
            sampling_metadata=sampling_metadata
        )

        return output

    def set_random_seed(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    def _cache_swap(
        self, 
        blocks_to_swap_in: Dict[int, int],
        blocks_to_swap_out: Dict[int, int],
        blocks_to_copy: Dict[int, List[int]],
    ) -> None:
        # Handle caceh operatrions.
        issued_cache_op = False
        if blocks_to_swap_in:
            self.cache_engine.swap_in(blocks_to_swap_in)
            issued_cache_op = True
        if blocks_to_swap_out:
            self.cache_engine.swap_out(blocks_to_swap_out)
            issued_cache_op = True
        if blocks_to_copy:
            self.cache_engine.copy(blocks_to_copy)
            issued_cache_op = True
        
        cache_events = self.cache_events if issued_cache_op else None
        # Wait for cache operatrions to finish.
        if cache_events is not None:
            for event in cache_events:
                event.wait()

    def _pad_to_aligment(self, x: List[int], alignment: int, pad: int = 0) -> List[int]:
        num_pad = ((-len(x)) % alignment)
        return x + [pad] * num_pad

    def _pad_to_max_length(
        self,
        x: List[int],
        max_len: int,
        pad: int,
    ) -> List[int]:
        assert len(x) <= max_len
        return x + [pad] * (max_len - len(x))
    
    def _make_tensor_with_pad(
        self, 
        x: List[List[int]], 
        max_len: int,
        pad: int, 
        dtype: torch.dtype, 
        device: Optional[Union[str, torch.device]],
    ) -> torch.Tensor:
        """ Make a padded tensor of a 2D inputs. """
        padded_x = [self._pad_to_max_length(x_i, max_len, pad) for x_i in x]
        return torch.tensor(padded_x, dtype=dtype, device=device)
    
    def _async_h2d(
        self, data: List[int], 
        dtype: torch.dtype, 
        pin_memory: bool
    ) -> torch.Tensor:
        t = torch.tensor(data, dtype=dtype, pin_memory=pin_memory)
        return t.to(device="cuda", non_blocking=True)

