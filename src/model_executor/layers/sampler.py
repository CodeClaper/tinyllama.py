import torch

from torch import contiguous_format, nn
from typing import Optional, Tuple, List, Dict
from src.sampler_params import SamplerMetadata, SamplerParams, SamplerTensors, SamplerType
from src.sequence_data import SequenceData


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

        # Prepare samping tensors with pinned memory to avoid blocing.
        (sampling_tensors, do_penalties, do_top_p_top_k, do_min_p) = SamplerTensors.build_sampler_tensor(
            sampling_metadata=sampling_metadata,
            vocab_size=vocab_size,
            device=logits.device,
            dtype=logits.dtype,
        )

        # Apply presence and frequency penalties.
        if do_penalties:
            logits = self._apply_penalties(logits=logits, sampling_tensors=sampling_tensors) 

        # Apply temperature scaling.
        logits.div_(sampling_tensors.temperature_tensor.unsqueeze_(dim=1))
        
        # Apply top-p and top-k truncation.
        if do_top_p_top_k:
            logits = self._apply_top_k_top_p(logits=logits, p=sampling_tensors.top_p_tensor, k=sampling_tensors.top_k_tensor)
        
        # Apply min-p truncation.
        if do_min_p:
            logits = self._apply_min_p(logits=logits, min_p=sampling_tensors.min_p_tensor)
        
        # We use float32 for probablities and log probablities.
        probs = torch.softmax(logits, dim=-1, dtype=torch.float)
        # Use log_softmax to ensure numerical stablility.
        logprobs = torch.log_softmax(logits, dim=-1, dtype=torch.float)
        # Sample the next tokens.
        sample_results = self._sample(probs, logprobs, sampling_metadata)
        # Get the logprobs query results.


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


    def _apply_penalties(
        self,
        logits: torch.Tensor,
        sampling_tensors: SamplerTensors,
    ) -> torch.Tensor:
        repetition_penaltie_tensor = sampling_tensors.repetition_penaltie_tensor
        frequency_penaltie_tensor = sampling_tensors.frequency_penaltie_tensor
        presence_penaltie_tensor = sampling_tensors.presence_penaltie_tensor
        num_seqs, vocab_size = logits.shape

        _, prompt_mask = self._get_bin_counts_and_mask(sampling_tensors.prompt_token_tensor, vocab_size, num_seqs)
        output_bin_counts, output_mask = self._get_bin_counts_and_mask(sampling_tensors.output_token_tensor, vocab_size, num_seqs)

        repetition_penaltie_tensor = repetition_penaltie_tensor[:, None].repeat(1, vocab_size)
        repetition_penaltie_tensor[~(prompt_mask | output_mask)] = 1.0
        logits = torch.where(logits > 0, logits / repetition_penaltie_tensor, logits * repetition_penaltie_tensor)

        # We follow the definition in OpenAI API.
        # Refer to https://platform.openai.com/docs/api-reference/parameter-details
        logits -= frequency_penaltie_tensor.unsqueeze_(dim=1) * output_bin_counts
        logits -= presence_penaltie_tensor.unsqueeze_(dim=1) * output_mask
        return logits

    def _apply_top_k_top_p(
        self,
        logits: torch.Tensor,
        p: torch.Tensor,
        k: torch.Tensor,
    ) -> torch.Tensor:
        logits_sort, logits_idx = logits.sort(dim=-1, descending=False)

        # Apply top-k
        top_k_mask = logits_sort.size(1) - k.to(torch.long)
        top_k_mask = logits_sort.gather(1, top_k_mask.unsqueeze(dim=1))
        top_k_mask = logits_sort < top_k_mask
        logits_sort.masked_fill_(top_k_mask, -torch.inf)

        # Apply top-p.
        probs_sort = logits_sort.softmax(dim=-1)
        probs_sum = probs_sort.cumsum(dim=1)
        top_p_mask = probs_sum <= 1 - p.unsqueeze(dim=1)

        # At least one.
        top_p_mask[:, -1] = False
        logits_sort.masked_fill_(top_p_mask, -torch.inf)

        #Re-sort the probablities.
        src = torch.arange(logits_idx.shape[-1], device=logits_idx.device).expand_as(logits_idx)
        logits_idx_inv = torch.empty_like(logits_idx).scatter_(dim=-1, index=logits_idx, src=src)
        logits = torch.gather(logits_sort, dim=-1, index=logits_idx_inv)

        return logits

    def _apply_min_p(
        self, 
        logits: torch.Tensor, 
        min_p: torch.Tensor,
    ) -> torch.Tensor:
        """
        Adapted from
        https://github.com/oobabooga/text-generation-webui/blob/3146124ec01f02c8fb1650a6517cf1b60b537aaf/modules/sampler_hijack.py#L16C17-L16C17
        """
        probs = torch.softmax(logits, dim=-1)
        top_probs, _ = probs.max(dim=-1, keepdim=True)
        scaled_min_p = min_p.unsqueeze_(dim=1) * top_probs
        tokens_to_remove = probs < scaled_min_p
        logits = logits.masked_fill_(tokens_to_remove, -float("inf"))
        return logits

    
    def _get_bin_counts_and_mask(
        self,
        tokens: torch.Tensor,
        vocab_size: int,
        num_seqs: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Compute the bin counts for the tokens.
        # vocab_size + 1 for padding.
        bin_counts = torch.zeros((num_seqs, vocab_size + 1), dtype=torch.long, device=tokens.device)
        bin_counts.scatter_add_(1, tokens, torch.ones_like(tokens))
        bin_counts = bin_counts[:, :vocab_size]
        mask = bin_counts > 0
        return (bin_counts, mask)

    def _sample(
        self,
        probs: torch.Tensor,
        logprobs: torch.Tensor,
        sampling_metadata: SamplerMetadata,
    ):
        categorized_seq_group_ids = {t:[] for t in SamplerType}
        categorized_sample_indices = sampling_metadata.categorized_sample_indices
        assert categorized_sample_indices
        assert sampling_metadata.seq_groups
        for i, seq_group in enumerate(sampling_metadata.seq_groups):
            _, sampling_params = seq_group
            sampling_type = sampling_params.sampling_type
            categorized_seq_group_ids[sampling_type].append(i)

        sample_result_dict: Dict[int, Tuple[List[int], List[int]]] = {}
        sample_metadata = {}
        sample_outputs: Dict[SamplerType, torch.Tensor] = {}

        # Counterintiutively, having tow loops here is actually faster.
        # The first loop can run without waiting on GPU<->CPU sync.
        for sampling_type in SamplerType:
            sample_indices = categorized_sample_indices[sampling_type]
            num_tokens = len(sample_indices)
            if num_tokens == 0:
                continue
            seq_group_ids = categorized_seq_group_ids[sampling_type]
            seq_grpups = [sampling_metadata.seq_groups[i] for i in seq_group_ids]
            is_prompt = [i < sampling_metadata.num_prompts for i in seq_group_ids]
            sample_metadata[sampling_type] = (seq_group_ids, seq_group_ids, is_prompt, sample_indices)

            match sampling_type:
                case SamplerType.GREEDY:
                    sample_outputs[sampling_type] = torch.argmax(logprobs[sample_indices], dim=-1)
                case SamplerType.RANDOM:
                    max_best_of = 1
                    for seq_group, is_prompt in zip(seq_grpups, is_prompt):
                        if is_prompt:
                            _, sampling_params = seq_group
                            max_best_of = max(max_best_of, sampling_params.best_of)
                    sample_outputs[sampling_type] = self._multinomial(probs[sample_indices], max_best_of)
                case SamplerType.BEAM:
                    sample_outputs[sampling_type] = logprobs[sample_indices]
                case _:
                    raise ValueError(f"Unsupported sampling type: {sampling_type}")
        
        # GPU<->CPU async happends in the loop below.
        for sampling_type in SamplerType:
            if sampling_type not in sample_metadata:
                continue
            seq_group_ids, seq_groups, is_prompts, sample_indices = sample_metadata[sampling_type]
            match sampling_type:
                case SamplerType.GREEDY:
                    sample_results = self._greedy_sample(seq_groups, sample_outputs[sampling_type])
                case SamplerType.RANDOM:
                    sample_results = self._random_sample(seq_groups, is_prompts, sample_outputs[sampling_type])
                case SamplerType.BEAM:
                    assert sampling_metadata.seq_data
                    sample_results = self._beam_search_sample(seq_groups, is_prompts, sampling_metadata.seq_data, sample_outputs[sampling_type])
                case _:
                    raise ValueError(f"Unsupported sampling type: {sampling_type}")
            sample_result_dict.update(zip(seq_group_ids, sample_results))

        sample_results = [
            sample_result_dict[i]
            for i in range(len(sampling_metadata.seq_groups))
        ]
        return sample_results

    def _greedy_sample(
        self, 
        selected_seq_groups: List[Tuple[List[int], SamplerParams]],
        samples: torch.Tensor,
    ) -> List[Tuple[List[int], List[int]]]:
        sample_list = samples.tolist()
        sample_idx = 0
        results = []
        for seq_group in selected_seq_groups:
            seq_ids, _ = seq_group
            num_parent_seqs =len(seq_ids)
            assert num_parent_seqs == 1, "Greedy sampling should have only one seq."
            parent_ids = list(range(num_parent_seqs))
            next_token_ids = [sample_list[sample_idx]]
            results.append((next_token_ids, parent_ids))
            sample_idx += num_parent_seqs
        return results

    def _random_sample(
        self, 
        selected_seq_groups: List[Tuple[List[int], SamplerParams]],
        is_prompts: List[bool],
        samples: torch.Tensor,
    ) -> List[Tuple[List[int], List[int]]]:
        random_samples = samples.cpu()
        sample_idx = 0
        results = []
        for seq_group, is_prompt in zip(selected_seq_groups, is_prompts):
            seq_ids, sampling_params = seq_group
            num_parent_seqs = len(seq_ids)
            if is_prompt:
                # Prompt phase.
                parent_ids = [0] * sampling_params.best_of
                next_token_ids = random_samples[sample_idx, :sampling_params.best_of].tolist()
            else:
                # Generation phase.
                parent_ids = list(range(num_parent_seqs))
                next_token_ids = random_samples[sample_idx: sample_idx + num_parent_seqs, 0].tolist()
            results.append((next_token_ids, parent_ids))
            sample_idx += num_parent_seqs
        return results

    def _beam_search_sample(
        self, 
        selected_seq_groups: List[Tuple[List[int], SamplerParams]],
        is_prompts: List[bool],
        seq_data: Dict[int, SequenceData],
        logprobs: torch.Tensor,
    ) -> List[Tuple[List[int], List[int]]]:
        # We sample 2 * beam_width candidates to make sure that with high
        # probability we can get `beam_width` candidates in addition to
        # the finished sequences for the next iteration. See
        # https://github.com/tensorflow/tensor2tensor/blob/bafdc1b67730430d38d6ab802cbd51f9d053ba2e/tensor2tensor/utils/beam_search.py#L557-L563
        # for details. See also HF reference:
        # https://github.com/huggingface/transformers/blob/a4dd53d88e4852f023332d284ff07a01afcd5681/src/transformers/generation/utils.py#L3063-L3065
        #
        # NOTE: Beam search is not vectorized, so its speed can be slower than
        # other sampling methods.
        sample_idx = 0
        results = []
        for seq_group, is_prompt in zip(selected_seq_groups, is_prompts):
            seq_ids, sampling_params = seq_group
            
        return results

    def _multinomial(
        self, 
        probs: torch.Tensor, 
        num_samples: int,
    ):  
        # torch.multinomial forces a GPU<->CPU sync.
        # Therefore, we use an optimized implement instead.
        # Note that we always sample with replacement.
        # probs will be modified in place, but this is fine, as we pass
        # in a copy already.
        if num_samples > 1:
            # This is equivalent to torch.repeat_interleaved (which also
            # forces a GPU<->CPU sync).
            # This allows us to do samping with replacement by creating
            # num_samples copies of each row in the tensor, and then
            # batch samping the resulting tensor.
            probs = probs[:, None, :].expand(probs.shape[0], num_samples, probs.shape[1]).contiguous().view(-1, probs.shape[1])

        q = torch.empty_like(probs).exponential_(1)
        return probs.div_(q).argmax(dim=1).view(-1, num_samples)
