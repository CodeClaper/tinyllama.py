import time

from typing import Any, List, Optional, Tuple, Union

from loguru import logger
from transformers import PreTrainedTokenizer
from src.config import CacheConfig, LoRAConfig, ModelConfig, SchedulerConfig
from src.core.scheduler import Scheduler, SchedulerResult
from src.defs import RequestOutput
from src.lora.request import LoRARequest
from src.sampler_params import SamplerParams
from src.tokenizer import TokenizerGroup, detokenize_incrementally
from src.worker.worker import Worker
from src.utils import Counter
from src.sequence import SamplerOutput, Sequence, SequenceGroup, SequenceGroupOutput, SequenceOutputs, SequenceStatus

class Engine:
    """An engine that receives requests and generates texts."""

    def __init__(
        self,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        scheduler_config: SchedulerConfig,
        lora_config: Optional[LoRAConfig],
        log_stats: bool = False,
    ) -> None:
        self.model_config = model_config
        self.cache_config = cache_config
        self.scheduler_config = scheduler_config
        self.lora_config = lora_config
        self.log_stats = log_stats
        self.workers: List[Worker] = []
        self.tokenizer = TokenizerGroup(
            tokenizer_name=self.model_config.tokenizer, 
            enable_lora=bool(self.lora_config),
            max_num_seqs=scheduler_config.max_num_seqs,
            max_input_length=None,
        )
        self.counter = Counter()
        self._init_workers()
        self._init_cache()
        # Create the scheduler only after block counts are known.
        self.schduler = Scheduler(scheduler_config, cache_config, lora_config)

    def _init_workers(self) -> None:
        """Initialize the workers and their configuration. """
        worker = Worker(
            cache_config=self.cache_config,
            model_config=self.model_config,
            schduler_config=self.scheduler_config,
        )
        self.workers.append(worker)

    def _init_cache(self) -> None:
        """Profiles the memory usage and intializes the KV cache."""
        # Memory profiling is not implemented yet. Once the available block
        # counts are known, the KV cache can be allocated here.
        num_blocks = self._run_worker(
            "profile_num_available_blocks",
            if_all_ouputs=True,
            block_size=self.cache_config.block_size,
            cpu_swap_space=self.cache_config.swap_space_bytes,
            gpu_memory_utilization=self.cache_config.gpu_memory_utilization
        )

        # Since we use a shared centralized controller, we take the minium
        # number of blocks across all workers to make sure all the memory
        # operators can be applied to all workers.
        num_gpu_blocks = min(b[0] for b in num_blocks)
        num_cpu_blocks = min(b[1] for b in num_blocks)
        logger.info(f'# GPU blocks: {num_gpu_blocks}, '
                    f'# CPU blocks: {num_cpu_blocks}')
        self.cache_config.num_gpu_blocks = num_gpu_blocks
        self.cache_config.num_cpu_blocks = num_cpu_blocks
        for worker in self.workers:
            worker.cache_engine.initialize()

    def check_model_supported(self, want_model: str) -> Optional[str]:
        """Check if model is supported"""
        if want_model == self.model_config.model:
            return None
        return f"The model `{want_model}` does not exist."

    def has_unfinished_requests(self) -> bool:
        """Return True if there are requests still waiting, running, or swapped."""
        scheduler = self.schduler
        return bool(scheduler.waiting or scheduler.running or scheduler.swapped)
    
    def generate(
        self,
        prompt: Optional[str],
        sampling_params: SamplerParams,
        request_id: str,
        prompt_token_ids: Optional[List[int]] = None,
        lora_request: Optional[LoRARequest] = None,
    ) -> None:
        arrival_time = time.time()
        try:
            self.add_request(
                request_id=request_id,
                prompt=prompt,
                sampling_params=sampling_params,
                prompt_token_ids=prompt_token_ids,
                arrival_time=arrival_time
            )
        except Exception as e:
            self.abort(request_id=request_id)
            raise e

    def add_request(
        self,
        request_id: str,
        prompt: Optional[str],
        sampling_params: SamplerParams,
        prompt_token_ids: Optional[List[int]],
        arrival_time: Optional[float],
    ) -> None:
        """
        Add a request to the engine's request pool.

        The request is added to the request pool and will be prcessed by the scheduler as `engine.step()` is called.
        The exact scheduler policy is determined by the scheduler.
        """

        if arrival_time is None:
            arrival_time = time.time()
        if prompt_token_ids is None:
            assert prompt is not None
            prompt_token_ids = self.tokenizer.encode(prompt)
        
        block_size = self.cache_config.block_size
        seqs: List[Sequence] = []
        for _ in range(sampling_params.best_of):
            seq_id = next(self.counter)
            seq = Sequence(seq_id, prompt, prompt_token_ids, block_size)
            seqs.append(seq)

        seq_group = SequenceGroup(request_id, seqs, sampling_params, arrival_time)
        self.schduler.add_seq_group(seq_group)


    def abort(self, request_id: str) -> None:
        """
        Abort a request.

        Abort s submitted request. If the request is fnished or not fount, 
        this method will be a no-op.
        """

    
    def step(self) -> List[RequestOutput]:
        """
        Performs one decoding iteration and return newly generted result.

        This function performs one decoding iteration of the engine. It first schedules
        the sequence to be executed in the next iteration and the token blocks to be swapped
        in/out/copy. Then, it executes the model and updates the scheduler with the model output.
        Finally, it decodes the sequence and return the newly generated results.
        """
        
        # Do schedules.
        seq_group_metadata_list, schdule_results = self.schduler.schedule()
        if not seq_group_metadata_list and schdule_results.is_empty():
            # Nothing to do.
            return []
        
        # Execute the model.
        output = self._run_worker(
            "execute_model",
            seq_group_metadata_list=seq_group_metadata_list,
            blocks_to_swap_in=schdule_results.blocks_to_swap_in,
            blocks_to_swap_out=schdule_results.blocks_to_swap_out,
            blocks_to_copy=schdule_results.blocks_to_copy,
        )
        sampler_output = output[0]
        return self._process_model_output(sampler_output, schdule_results)

    def get_tokenizer_for_seq(self, sequence: Sequence) -> PreTrainedTokenizer:
        return self.tokenizer.get_lora_tokenizer(sequence.lora_request)

    def get_eos_token_id_for_seq(self, sequence: Sequence) -> Optional[int]:
        tokenizer = self.get_tokenizer_for_seq(sequence)
        eos_token_id = getattr(tokenizer, "eos_token_id", None)
        return int(eos_token_id) if eos_token_id is not None else None

    def _run_worker(
        self, 
        method: str, 
        if_all_ouputs: bool = False,
        *args,
        **kwargs,
    ) -> Any:
        """Run the given method on all workers."""
        all_ouputs = []
        for worker in self.workers:
            executor = getattr(worker, method)
            assert executor is not None, "Not found method: " + method
            output = executor(*args, **kwargs)
            all_ouputs.append(output)

        if if_all_ouputs:
            return all_ouputs
        
        # Make sure all works have the same results.
        first = all_ouputs[0]
        for other in all_ouputs[1:]:
            assert first == other
        return first

    def _decode_sequence(self, seq: Sequence, params: SamplerParams) -> None:
        """Decode the new token for a sequence."""
        (new_tokens, new_output_text, prefix_offset, 
         read_offset) = detokenize_incrementally(
            tokenizer=self.get_tokenizer_for_seq(seq),
            all_input_ids=seq.get_token_ids(),
            prev_tokens=seq.tokens,
            prefix_offset=seq.prefix_offset,
            read_offset=seq.read_offset,
            skip_special_tokens=params.skip_special_tokens,
            space_between_special_tokens=params.space_between_special_tokens,
        )
        if seq.tokens is None:
            seq.tokens = new_tokens
        else:
            seq.tokens.extend(new_tokens)
        seq.prefix_offset = prefix_offset
        seq.read_offset = read_offset
        seq.output_text += new_output_text

    def _check_stop(self, seq: Sequence, sampling_params: SamplerParams) -> None:
        """Stop the finished sequences."""
        for stop_str in sampling_params.stop:
            if seq.output_text.endswith(stop_str):
                if not sampling_params.include_stop_str_in_ouput:
                    # Truncate the output text so that the stop 
                    # string is not included in the ouput.
                    seq.output_text = seq.output_text[:-len(stop_str)]
                seq.status = SequenceStatus.FINISHED_STOPPED
                return
        if seq.get_last_token_id() in sampling_params.stop:
            seq.status = SequenceStatus.FINISHED_STOPPED
            return

        # Check if the sequence has reached max_model_len.
        if seq.get_len() > self.scheduler_config.max_model_len:
            seq.status = SequenceStatus.FINISHED_LENGTH_CAPPED
            return
        
        # Check if the sequence has reached max_token.
        if seq.get_output_len() >= sampling_params.max_tokens:
            seq.status = SequenceStatus.FINISHED_LENGTH_CAPPED
            return

        # Check if the sequence has generated the EOS token.
        if ((not sampling_params.ignore_eos) 
            and seq.get_last_token_id() == self.get_eos_token_id_for_seq(seq)
        ):
            seq.status = SequenceStatus.FINISHED_STOPPED
            return
    
    def _process_model_output(
        self,
        output: SamplerOutput,
        scheduler_result: SchedulerResult,
    ) -> List[RequestOutput]:
        # Update the scheduled sequence groups with the model outputs.
        scheduled_seq_groups = scheduler_result.scheduled_seq_groups
        for seq_group, outputs in zip(scheduled_seq_groups, output):
            self._process_sequence_group_ouputs(seq_group, outputs)

        # Free the finished sequence groups.
        self.schduler.free_finished_seq_groups()

        # Create the outputs.
        request_outputs: List[RequestOutput] = []
        for seq_group in scheduled_seq_groups:
            request_ouput = RequestOutput.from_seq_group(seq_group)
            request_outputs.append(request_ouput)
        for seq_group in scheduler_result.ignored_seq_groups:
            request_ouput = RequestOutput.from_seq_group(seq_group)
            request_outputs.append(request_ouput)

        # Update prefix state, now all the uncomputed prefixes are computed.
        for seq_group in scheduled_seq_groups:
            if (
                seq_group.prefix is not None 
                and seq_group.prefix.allocated
                and not seq_group.prefix.computed
            ):
                seq_group.prefix.computed = True

        if self.log_stats:
            self._log_system_stats(scheduler_result.prompt_run, scheduler_result.num_batched_tokens)
        return request_outputs

    def _process_sequence_group_ouputs(
        self,
        seq_group: SequenceGroup,
        outputs: SequenceGroupOutput,
    ) -> None:
        # Process prompt logprobs
        prompt_logprobs = outputs.prompt_logprobs
        if prompt_logprobs is not None:
            seq_group.prompt_logprobs = prompt_logprobs
        
        # Process samples.
        samples = outputs.samples
        parent_seqs = seq_group.get_seqs(status=SequenceStatus.RUNNING)
        existing_finished_seqs = seq_group.get_finished_seqs()
        parent_child_dict = {
            parent_seq.seq_id: []
            for parent_seq in parent_seqs
        }
        for sample in samples:
            parent_child_dict[sample.parent_seq_id].append(sample)
        # List of (child, parent)
        child_seqs: List[Tuple[Sequence, Sequence]] = []

        # Process the child samples for each parent sequence.
        for parent in parent_seqs:
            child_samples: List[SequenceOutputs] = parent_child_dict[parent.seq_id]
            if len(child_samples) == 0:
                # This parent sequence has no children samples. Remove the parent
                # sequence from the sequence grpup since it will not be used in 
                # the future iteration.
                parent.status =SequenceStatus.FINISHED_ABORTED
                seq_group.remove(parent.seq_id)
                self.schduler.free_seq(parent)
                continue

            # Fork the parent sequence if there are multiple child samples.
            for child_sample in child_samples[:-1]:
                new_child_seq_id = next(self.counter)
                child = parent.fork(new_child_seq_id)
                child.append_token_id(child_sample.output_token, child_sample.logprobs)
                child_seqs.append((child, parent))

            # Continue the parent sequence for the last child sample.
            # We reuse the parent sequence here to reduce redundant memory copies.
            # especially when using non-beam search samping methods.
            last_child_sample = child_samples[-1]
            parent.append_token_id(last_child_sample.output_token, last_child_sample.logprobs)
            child_seqs.append((parent, parent))

        for seq, _ in child_seqs:
            self._decode_sequence(seq, seq_group.sampling_params)
            self._check_stop(seq, seq_group.sampling_params)

        # Non-beam search case.
        if not seq_group.sampling_params.use_beam_search:
            # For newly created child sequences, add them to the sequence group
            # and fork them in block manager if they are not finished.
            for seq, parent in child_seqs:
                if seq is not parent:
                    seq_group.add(seq)
                    if not seq.is_finished():
                        self.schduler.fork_seq(parent, seq)
            
            # Free the finished and selected parent sequences' memory in block
            # manager. Keep them in the sequence group as candidate output.
            # NOTE: we need to fork the new sequences before freeing the old sequences.
            for seq, parent in child_seqs:
                if seq is parent and seq.is_finished():
                    self.schduler.free_seq(seq)
            return

        # Beam search case
        # Select the child sequences to keep in the sequence group.
        selected_child_seqs = []
        unselected_child_seqs = []
        beam_width = seq_group.sampling_params.best_of
        length_penalty = seq_group.sampling_params.length_penalty

        # Select the newly finished sequences with the highest scores
        # to replace existing finished sequences.
        # Tuple of (seq. parent, is_new)
        existing_finished_seqs = [(seq, None, False) for seq in existing_finished_seqs]
        new_finished_seqs = [(seq, parent, True) for seq, parent in child_seqs if seq.is_finished()]
        all_finished_seqs = existing_finished_seqs + new_finished_seqs
        # Sort the finished sequences by their scores.
        all_finished_seqs.sort(key=lambda x: x[0].get_beam_search_score(
            length_penalty=length_penalty,
            eos_token_id=self.get_eos_token_id_for_seq(x[0])
        ), reverse=True)
        
        for seq, parent, is_new in all_finished_seqs[:beam_width]:
            if is_new:
                # A newly generated child sequence finished and has a high
                # score, so we will add it into the sequence group.
                selected_child_seqs.append((seq, parent))
        for seq, parent, is_new in all_finished_seqs[beam_width:]:
            if is_new:
                # A newly generated child sequence finisheds but has a low
                # score, so we will not add it into the sequence group.
                # Additionally, if the sequence is a continuation of a 
                # parent sequence, we will need remove the parent sequence
                # from the sequence group
                unselected_child_seqs.append((seq, parent))
            else:
                # And existing finished sequence has a low score, so we will
                # remove it from the sequence group.
                seq_group.remove(seq.seq_id)

        # Select the top beam_width sequences from the running
        # sequences for the next iteration to continue the beam search
        running_child_seqs = [(seq, parent) for seq, parent in child_seqs if not seq.is_finished()]
        # Sort the running sequences by their scores.
        running_child_seqs.sort(key=lambda x: x[0].get_beam_search_score(
            length_penalty=length_penalty,
            eos_token_id=self.get_eos_token_id_for_seq(x[0]),
        ), reverse=True)

        # Check if we can stop beam search.
        if len(running_child_seqs) == 0:
            # No running sequences, stop the beam search.
            stop_beam_search = True
        elif len(all_finished_seqs) < beam_width:
            # Not enough finished sequences, continue the beam search.
            stop_beam_search = False
        else:
            # Check the early stopping criteria
            best_running_seq = running_child_seqs[0][0]
            current_worst_seq = all_finished_seqs[beam_width - 1][0]
            stop_beam_search = self._check_beam_search_early_stopping(
                early_stopping=seq_group.sampling_params.early_stopping,
                sampling_params=seq_group.sampling_params,
                best_running_seq=best_running_seq,
                current_worst_seq=current_worst_seq,
            )

        if stop_beam_search:
            # Stop the beam search and remove all the running sequences from 
            # the sequence group.
            unselected_child_seqs.extend(running_child_seqs)
        else:
            # Continue the beam search and select the top beam_width sequences
            # to continue the beam search.
            selected_child_seqs.extend(running_child_seqs[:beam_width])
            # The remaining running sequences will not be used in the next
            # iteration. Again, if there sequences are continuations of parent
            # sequences, we will need to remove the parent sequences from the 
            # sequence group.
            unselected_child_seqs.extend(running_child_seqs[beam_width:])


        # For newly created child sequence, add them to the sequence group and
        # fork them in block manager if are not finished.
        for seq, parent in selected_child_seqs:
            if seq is not parent:
                seq_group.add(seq)
                if not seq.is_finished():
                    self.schduler.fork_seq(parent, seq)

        # Free the finished and selected parent sequences's memory in block manager.
        # Keep them in the sequence group as candidate output.
        for seq, parent in selected_child_seqs:
            if seq is parent and seq.is_finished():
                self.schduler.free_seq(seq)

        # Remove the unselected parent sequences from the sequence group and free 
        # their memory in block manager.
        for seq, parent in unselected_child_seqs:
            if seq is parent:
                # Remove the parent sequence if it is 
                # not selected for next iteration.
                seq_group.remove(seq.seq_id)
                self.schduler.free_seq(seq)

    def _log_system_stats(
        self, 
        prompt_run: bool, 
        num_batched_tokens: int,
    ) -> None:
        pass


    def _check_beam_search_early_stopping(
        self,
        early_stopping: Union[bool, str],
        sampling_params: SamplerParams,
        best_running_seq: Sequence,
        current_worst_seq: Sequence,
    ) -> bool:
        assert sampling_params.use_beam_search
        length_penalty = sampling_params.length_penalty
        if early_stopping is True:
            return True

        current_worst_score = current_worst_seq.get_beam_search_score(
            length_penalty=length_penalty,
            eos_token_id=self.get_eos_token_id_for_seq(current_worst_seq),
        )
        if early_stopping is False:
            hightest_attainable_score = best_running_seq.get_beam_search_score(
                length_penalty=length_penalty,
                eos_token_id=self.get_eos_token_id_for_seq(best_running_seq),
            )
        else:
            assert early_stopping == "never"
            if length_penalty > 0.0:
                # If length_penalty > 0.0, beam search will prefer longer
                # sequences. The highest attainable score calculation is 
                # based on the longest possible sequence length in this case.
                max_possible_length = max(
                    best_running_seq.get_prompt_len() + sampling_params.max_tokens,
                    self.scheduler_config.max_model_len
                )
                hightest_attainable_score = best_running_seq.get_beam_search_score(
                    length_penalty=length_penalty,
                    eos_token_id=self.get_eos_token_id_for_seq(best_running_seq),
                    seq_len=max_possible_length,
                )
            else:
                # Otherwise, beam search will prefer shorter sequences. The highest
                # attainable score calculation is based on the current sequence length.
                hightest_attainable_score = best_running_seq.get_beam_search_score(
                    length_penalty=length_penalty,
                    eos_token_id=self.get_eos_token_id_for_seq(best_running_seq),
                )
        
        return current_worst_score >= hightest_attainable_score

