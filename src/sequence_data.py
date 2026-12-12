from typing import List


class SequenceData:

    def __init__(
        self,
        prompt_token_ids: List[int],
    ) -> None:
        self.prompt_token_ids = prompt_token_ids
        self.output_token_ids: List[int] = []
        self.cumulative_logprob = 0.0
        # The number of tokens that are computed.
        self.num_computed_tokens = 0

    def append_token_id(
        self, 
        token_id: int, 
        logprob: float
    ) -> None:
        self.output_token_ids.append(token_id)
        self.cumulative_logprob += logprob

    def get_token_ids(self) -> List[int]:
        return self.prompt_token_ids + self.output_token_ids
    
    def get_len(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    def get_prompt_len(self) -> int:
        return len(self.prompt_token_ids)

    def get_output_len(self) -> int:
        return len(self.output_token_ids)

    def get_last_token_id(self) -> int:
        if not self.output_token_ids:
            return self.prompt_token_ids[-1]
        return self.output_token_ids[-1]

    def get_num_computed_tokens(self) -> int:
        """Return the number of prefill tokens that are already computed."""
        return self.num_computed_tokens

    def update_num_computed_tokens(self, num_new_computed_tokens: int) -> int:
        """Update number of tokens computd so far."""
        self.num_computed_tokens += num_new_computed_tokens
        return self.num_computed_tokens

    def reset_num_computed_tokens(self) -> None:
        """Reset the number of computed tokens from this Sequence."""
        self.num_computed_tokens = 0

    def get_num_uncomputed_tokens(self) -> int:
        """Return the number of prefill tokens that are not computed."""
        return self.get_len() - self.get_num_computed_tokens()
