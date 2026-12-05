import time

from typing import Any, List, Optional

from loguru import logger
from src.config import CacheConfig, ModelConfig, SchedulerConfig
from src.core.scheduler import Scheduler
from src.defs import RequestOutput
from src.lora.request import LoRARequest
from src.model_executor.model_loader import detokenize_incrementally, load_hf_tokenizer
from src.sampler_params import SamplerParams
from src.worker.worker import Worker
from src.utils import Counter
from src.sequence import Sequence, SequenceGroup, SequenceStatus

class Engine:
    """An engine that receives requests and generates texts."""

    def __init__(
        self,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        scheduler_config: SchedulerConfig,
    ) -> None:
        self.model_config = model_config
        self.cache_config = cache_config
        self.scheduler_config = scheduler_config
        self.workers: List[Worker] = []
        self.tokenizer = load_hf_tokenizer(self.model_config.model)
        self.counter = Counter()
        self._init_workers()
        self._init_cache()
        # Create the scheduler only after block counts are known.
        self.schduler = Scheduler(scheduler_config, cache_config)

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
        
        # Update the schduler with the mode outputs.
        seq_groups = self.schduler.update(sampler_output)

        # Decode the sequences.
        self._decode_sequences(seq_groups)

        # Stop the sequence that meets the stopping criteria.
        self._stop_sequences(seq_groups)

        # Free the finished sequence groups.
        self.schduler.free_finished_seq_groups()

        # Create the outpus.
        request_outputs: List[RequestOutput] = []
        for seq_group in seq_groups:
            request_output = RequestOutput.from_seq_group(seq_group)
            request_outputs.append(request_output)
        return request_outputs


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

    def _decode_sequences(self, seq_groups: List[SequenceGroup]) -> None:
        """Decode the sequence outputs."""
        for seq_group in seq_groups:
            for seq in seq_group.get_seqs(status=SequenceStatus.RUNNING):
                new_token, new_output_text = detokenize_incrementally(
                    tokenizer=self.tokenizer,
                    prev_output_tokens=seq.output_tokens,
                    new_token_id=seq.get_last_token_id(),
                    skip_special_tokens=True,
                )
                if new_token is None:
                    continue
                seq.output_tokens.append(new_token)
                seq.output_text = new_output_text
    
    def _stop_sequences(self, seq_groups: List[SequenceGroup]) -> None:
        """Stop the finish sequences."""
        for seq_group in seq_groups:
            sampling_params = seq_group.sampling_params
            for seq in seq_group.get_seqs(status=SequenceStatus.RUNNING):
                # Check if the sequence has generated a stop string.
                stopped = False
                for stop_str in sampling_params.stop:
                    if seq.output_text.endswith(stop_str):
                        # Truncate the output text so that the stop string is
                        # no included in the output.
                        seq.output_text = seq.output_text[:-len(stop_str)]
                        self.schduler.free_seq(seq, SequenceStatus.FINISHED_STOPPED)
                        stopped = True
                        break
                if stopped:
                    continue

                # Check if the sequence has reached max_tokens.
                if seq.get_output_len() == sampling_params.max_tokens:
                    self.schduler.free_seq(seq, SequenceStatus.FINISHED_LENGTH_CAPPED)
                    continue

                #Check if the sequence has generated the EOS token.
                if not sampling_params.ignore_eos:
                    if seq.get_last_token_id() == self.tokenizer.eos_token_id:
                        self.schduler.free_seq(seq, SequenceStatus.FINISHED_STOPPED)
                        continue

