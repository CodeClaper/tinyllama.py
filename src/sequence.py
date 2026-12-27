import enum
import copy

from typing import Any, Dict, List, Optional
from src.core.block import LogicTokenBlock
from src.lora.request import LoRARequest
from src.prefix import Prefix
from src.sampler_params import PromptLogprobs, SamplerParams
from src.sequence_data import SequenceData

class SequenceStatus(enum.Enum):
    WAITING = enum.auto()
    RUNNING = enum.auto()
    SWAPPED = enum.auto()
    FINISHED_STOPPED = enum.auto()
    FINISHED_LENGTH_CAPPED = enum.auto()
    FINISHED_ABORTED = enum.auto()
    FINISHED_IGNORED = enum.auto()
    
    @staticmethod
    def is_finished(status: "SequenceStatus") -> bool:
        return status in [
            SequenceStatus.FINISHED_STOPPED,
            SequenceStatus.FINISHED_LENGTH_CAPPED,
            SequenceStatus.FINISHED_ABORTED,
            SequenceStatus.FINISHED_IGNORED,
        ]
    
    @staticmethod
    def get_finished_reason(status: "SequenceStatus") -> Optional[str]:
        match status:
            case SequenceStatus.FINISHED_STOPPED:
                finish_reason = "stop"
            case SequenceStatus.FINISHED_LENGTH_CAPPED:
                finish_reason = "length"
            case SequenceStatus.FINISHED_ABORTED:
                finish_reason = "abort"
            case _:
                finish_reason = None
        return finish_reason


class Sequence:

    def __init__(
        self,
        seq_id: int,
        prompt: Optional[str],
        prompt_token_ids: List[int],
        block_size: int,
        lora_request: Optional[LoRARequest] = None,
    ) -> None:
        self.seq_id = seq_id
        self.prompt = prompt
        self.data = SequenceData(prompt_token_ids)
        self.block_size = block_size
        self.lora_request = lora_request
        self.status = SequenceStatus.WAITING
        self.logic_token_blocks: List[LogicTokenBlock] = []

        # Initialize the logical token blocks with the prompt token ids.
        self._append_token_to_blocks(prompt_token_ids)
        self.output_logprobs: List[Dict[int, float]] = []
        self.output_text = ""

        # Used for incremental detokenization
        self.prefix_offset = 0
        self.read_offset = 0

        # Input + ouput tokens
        self.tokens: Optional[List[str]] = None

    def _append_logical_block(self) -> None:
        block = LogicTokenBlock(
            block_id=len(self.logic_token_blocks),
            block_size=self.block_size
        )
        self.logic_token_blocks.append(block)

    def _append_token_to_blocks(
        self,
        token_ids: List[int],
    ) -> None:
        while token_ids: 
            if not self.logic_token_blocks:
                self._append_logical_block()

            last_block = self.logic_token_blocks[-1]
            if last_block.is_full():
                self._append_logical_block()
                last_block = self.logic_token_blocks[-1]
            num_empty_slots = last_block.get_num_empty_slots()
            last_block.append_tokens(token_ids[:num_empty_slots])
            token_ids = token_ids[num_empty_slots:]

    def append_token_id(
        self,
        token_id: int,
        logprob: Dict[int, float],
    ) -> None:
        assert token_id in logprob
        self._append_token_to_blocks([token_id])
        self.output_logprobs.append(logprob)
        self.data.append_token_id(token_id, logprob=logprob[token_id])

    def get_len(self) -> int:
        return self.data.get_len()

    def get_prompt_len(self) -> int:
        return self.data.get_prompt_len()

    def get_output_len(self) -> int:
        return self.data.get_output_len()
    
    def get_token_ids(self) -> List[int]:
        return self.data.get_token_ids()

    def get_last_token_id(self) -> int:
        return self.data.get_last_token_id()

    def get_output_token_ids(self) -> List[int]:
        return self.data.output_token_ids

    def get_cumulative_logprob(self) -> float:
        return self.data.cumulative_logprob

    def get_beam_search_score(
        self,
        length_penalty: float = 0.0,
        seq_len: Optional[int] = None,
        eos_token_id: Optional[int] = None,
    ) -> float:
        """
        Calculate the beam search score with length penalty.
        Adapted from
        https://github.com/huggingface/transformers/blob/ccb92be23def445f2afdea94c31286f84b89eb5b/src/transformers/generation/beam_search.py#L938
        """
        if seq_len is None:
            seq_len = self.get_len()
            if (eos_token_id is not None 
                and self.get_last_token_id() == eos_token_id
            ):
                seq_len -= 1
        return self.get_cumulative_logprob() / (seq_len ** length_penalty)

    def is_finished(self) -> bool:
        return SequenceStatus.is_finished(self.status)
    
    def fork(self, new_seq_id: int) -> "Sequence":
        new_seq = copy.deepcopy(self)
        new_seq.seq_id = new_seq_id
        return new_seq

    def __repr__(self) -> str:
        return (f'Sequence(seq_id={self.seq_id}, '
                f'status={self.status.name}, '
                f'num_blocks={len(self.logic_token_blocks)})')

class SequenceGroup:
    """
    A group of sequence that are geneated from the same prompt.

    Args:
        request_id: The unique ID of the request.
        seqs: The list of sequences.
        sampling_params: The sampling parameters used to generate the outputs.
        arrival_time: The arrival time of the request.
        lora_request: LoRA request.
    """

    def __init__(
        self,
        request_id: str,
        seqs: List[Sequence],
        sampling_params: SamplerParams,
        arrival_time: float,
        lora_request: Optional[LoRARequest] = None,
    ) -> None:
        self.request_id = request_id
        self.seqs_dict = {seq.seq_id: seq for seq in seqs}
        self.sampling_params = sampling_params
        self.arrival_time = arrival_time
        self.lora_request = lora_request
        self.prompt_logprobs: Optional[PromptLogprobs] = None
    
    @property
    def prompt(self) -> Optional[str]:
        # All sequence in the group should have the same prompt. 
        # We use the prompt of an arbitrary sequence.
        return next(iter(self.seqs_dict.values())).prompt

    @property
    def prompt_token_ids(self) -> List[int]:
        # All sequence in the group should have the same prompt. 
        # We use the prompt of an arbitrary sequence.
        return next(iter(self.seqs_dict.values())).data.prompt_token_ids

    @property
    def lora_int_id(self) -> int:
        return self.lora_request.lora_id if self.lora_request else 0

    def get_seqs(
        self, 
        status: Optional[SequenceStatus] = None,
    ) -> List[Sequence]:
        if status is None:
            return list(self.seqs_dict.values())
        else:
            return [seq for seq in self.seqs_dict.values() if seq.status == status]

    def get_unfinished_seqs(self) -> List[Sequence]:
        return [
            seq for seq in self.seqs_dict.values() if not seq.is_finished()
        ]

    def get_finished_seqs(self) -> List[Sequence]:
        return [
            seq for seq in self.seqs_dict.values() if seq.is_finished()
        ]

    def get_num_seqs(
        self,
        status: Optional[SequenceStatus] = None,
    ) -> int:
        return len(self.get_seqs(status))

    def get_num_unfinished_seqs(self) -> int:
        return len(self.get_unfinished_seqs())

    def get_max_num_running_seqs(self) -> int:
        """
        The maximum number of sequences running in parallel in the remaing
        lifetime of the request.
        """
        if self.sampling_params.use_beam_search:
            # For beam search, maximally there will always be `best_of` beam
            # candidates running in the future.
            return self.sampling_params.best_of
        else:
            if self.sampling_params.best_of > self.get_num_seqs():
                # At prompt stage, the sequence group is not yet filled up
                # and only have one sequence running. However, in the generation
                # stage, we will have `best_of` sequences running.
                return self.sampling_params.best_of
            # At samping stages, return the number of actual sequences
            # that are not finished yet.
            return self.get_num_unfinished_seqs()

    def find(self, seq_id: int) -> Sequence:
        if seq_id not in self.seqs_dict:
            raise ValueError(f"Sequence {seq_id} not found.")
        return self.seqs_dict[seq_id]

    def add(self, seq: Sequence) -> None:
        if seq.seq_id in self.seqs_dict:
            raise ValueError(f"Sequence {seq.seq_id} aleady exists.")
        self.seqs_dict[seq.seq_id] = seq

    def remove(self, seq_id: int) -> None:
        if seq_id not in self.seqs_dict:
            raise ValueError(f"Sequence {seq_id} not found.")
        del self.seqs_dict[seq_id]

    def is_finished(self) -> bool:
        return all(seq.is_finished() for seq in self.get_seqs())

class SequenceGroupMetadata:
    """
    Metadata for a sequence group. Used to create AttentionMetadata.

    Args:
        request_id: The ID of the request.
        is_prompt: If the request is at prompt stage.
        seq_data: The sequence data.
        sampling_params: The sampling parameters used to generate the output.
        block_tables: The block tables. (Seq id -> list of physical block number)
        token_chunk_size: The number of tokens to be processed. None if chunking is not required.
        lora_request: LoRA request.
        computed_block_nums: The block numbers that are already computed and
            can be reused in prefix caching. Tokens in these blocks are skipped
            during prefill.
    """

    def __init__(
        self,
        request_id: str,
        is_prompt: bool,
        seq_data: Dict[int, SequenceData],
        sampling_params: SamplerParams,
        block_tables: Optional[Dict[int, List[int]]], # Seq id -> list of physical block number.
        token_chunk_size: Optional[int] = None,
        lora_request: Optional[LoRARequest] = None,
        computed_block_nums: Optional[List[int]] = None,
    ) -> None:
        self.request_id = request_id
        self.is_prompt = is_prompt
        self.seq_data = seq_data
        self.sampling_params = sampling_params
        self.block_tables = block_tables
        self.token_chunk_size = token_chunk_size
        self.lora_request = lora_request
        self.computed_block_nums = computed_block_nums
        if self.token_chunk_size is None:
            self.token_chunk_size = (
                list(self.seq_data.values())[0].get_len()
                if self.is_prompt
                else 1
            )

    def get_lora_id(self) -> int:
        return (
            self.lora_request.lora_id
            if self.lora_request
            else 0
        )

    def get_token_chunk_size(self) -> int: 
        assert self.token_chunk_size is not None
        return self.token_chunk_size


class SequenceOutputs:
    
    def __init__(
        self,
        parent_seq_id: int,
        output_token: int,
        logprobs: Dict[int, float],
    ) -> None:
        self.parent_seq_id = parent_seq_id
        self.output_token = output_token
        self.logprobs = logprobs

    def __repr__(self) -> str:
        return (f'SequenceOutputs('
                f'parent_seq_id={self.parent_seq_id}, '
                f'output_token={self.output_token}), '
                f'logprobs={self.logprobs}')

class SequenceGroupOutput:
    """The model output associated with a sequence group."""

    def __init__(
        self,
        samples: List[SequenceOutputs],
        prompt_logprobs: Optional[PromptLogprobs],
    ) -> None:
        self.samples = samples
        self.prompt_logprobs = prompt_logprobs

    def __repr__(self) -> str:
        return (f"SequenceGroupOutput(samples={self.samples}, "
                f"prompt_logprobs={self.prompt_logprobs})")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SequenceGroupOutput):
            raise NotImplementedError()
        return (self.samples == other.samples
                and self.prompt_logprobs == other.prompt_logprobs)

SamplerOutput = List[SequenceGroupOutput]

