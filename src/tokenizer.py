
from typing import List, Optional, Union, Tuple, cast
from loguru import logger
from transformers import AutoTokenizer, PreTrainedTokenizer, PreTrainedTokenizerFast

from src.lora.request import LoRARequest
from src.utils import LRUCache


class TokenizerGroup:
    """A group of tokenizer that can be used for LoRA and LoRA adapters."""

    def __init__(
        self,
        tokenizer_name: str,
        enable_lora: bool,
        max_num_seqs: int,
        max_input_length: Optional[int],
        **tokenizer_config,
    ) -> None:
        self.tokenizer_name = tokenizer_name
        self.tokenizer_config = tokenizer_config
        self.enable_lora = enable_lora
        self.max_input_length = max_input_length
        self.tokenizer = load_hf_tokenizer(tokenizer_name)
        self.lora_tokenizers = LRUCache(capacity=max_num_seqs) if enable_lora else None

    def encode(
        self, 
        prompt: str, 
        lora_request: Optional[LoRARequest]= None,
    ) -> List[int]:
        tokenizer = self.get_lora_tokenizer(lora_request)
        return tokenizer.encode(prompt)

    def get_lora_tokenizer(self, lora_request: Optional[LoRARequest]) -> PreTrainedTokenizer:
        if not lora_request or not self.enable_lora:
            return self.tokenizer
        assert self.lora_tokenizers
        if lora_request.lora_id not in self.lora_tokenizers:
            tokenizer = load_hf_lora_tokenizer(lora_request) or self.tokenizer
            self.lora_tokenizers.put(lora_request.lora_id, tokenizer)
            return tokenizer
        else:
            return self.lora_tokenizers.get(lora_request.lora_id)


def load_hf_tokenizer(tokenizer_name: str) -> PreTrainedTokenizer:
    """Gets a tokenizer for the given model name via Huggingface."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name,
            trust_remote_code=True,
            use_fast=True,
            padding_side="left",
            truncation_side="left",
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to load tokenizer for tokenizer name {tokenizer_name}."
        ) from e

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer

def load_hf_lora_tokenizer(lora_request: Optional[LoRARequest]) -> Optional[PreTrainedTokenizer]:
    if lora_request is None:
        return None
    try:
        return load_hf_tokenizer(lora_request.lora_local_path)
    except OSError as e:
        # No tokenizer was found in the LoRA folder,
        # use base model tokenizer.
        logger.warning(
            f"No tokenizer found in {lora_request.lora_local_path}, "
            f"using base model tokenizer instead. (Exception: {str(e)})"
        )
        return None


def detokenize_incrementally(
    tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
    all_input_ids: List[int],
    prev_tokens: Optional[List[str]],
    prefix_offset: int = 0,
    read_offset: int = 0,
    skip_special_tokens: bool = False,
    space_between_special_tokens: bool = True,
) -> Tuple[List[str], str, int, int]:
    new_token_id = all_input_ids[-1]
    # This is the first iteration for this sequence
    if prev_tokens is None:
        new_tokens = cast(List[str], tokenizer.convert_ids_to_tokens(
            all_input_ids, skip_special_tokens=skip_special_tokens
        ))
        output_tokens = new_tokens
        # 5 is an arbitrary value that should work for all
        # tokenizers (bigger = more conservative).
        # Subtract 1 extra to account for the generated token.
        prefix_offset = max(len(output_tokens) - 6, 0)
        # If the first new token is a special token, we can't skip 1 extra token.
        if skip_special_tokens and new_token_id in tokenizer.all_special_ids:
            read_offset = max(len(output_tokens), 0)
        else:
            read_offset = max(len(output_tokens) - 1, 0)
    else:
        # Put new_token_id in a list to skip_special_tokens is respected.
        new_tokens = cast(List[str], tokenizer.convert_ids_to_tokens(
            [new_token_id], skip_special_tokens=skip_special_tokens
        ))
        output_tokens = prev_tokens + new_tokens

    # The prefix text is necessary only to defeat cleanup algorithms in the 
    # decode which decide to add a space or not depending on the surrounding ids.
    get_added_vocab = getattr(tokenizer, "get_added_vocab")
    if tokenizer.is_fast or not get_added_vocab():
        prefix_text = tokenizer.convert_tokens_to_string(output_tokens[prefix_offset: read_offset])
        new_text = tokenizer.convert_tokens_to_string(output_tokens[prefix_offset:])
    else:
        prefix_text = _convert_tokens_to_string_with_added_encoders(
            tokenizer=tokenizer,
            output_tokens=output_tokens[prefix_offset:read_offset],
            skip_special_tokens=skip_special_tokens,
            space_between_special_tokens=space_between_special_tokens,
        )
        new_text = _convert_tokens_to_string_with_added_encoders(
            tokenizer=tokenizer,
            output_tokens=output_tokens[prefix_offset:],
            skip_special_tokens=skip_special_tokens,
            space_between_special_tokens=space_between_special_tokens,
        )
    
    if len(new_text) > len(prefix_text) and not new_text.endswith("�"):
        # utf-8 char at the end means it's a potential unfinished byte sequence
        # from byte fallback tokenization.
        # If it's in the middle, it's probably a real invalid id generated
        # by the model
        new_text = new_text[len(prefix_text):]
        return new_tokens, new_text, read_offset, len(output_tokens)
    else:
        return new_tokens, "", prefix_offset, read_offset


def _convert_tokens_to_string_with_added_encoders(
    tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
    output_tokens: List[str],
    skip_special_tokens: bool = False,
    space_between_special_tokens: bool = True,
) -> str:
    sub_texts = []
    current_sub_text = []
    all_special_tokens = set(tokenizer.all_special_tokens)
    get_added_vocab = getattr(tokenizer, "get_added_vocab")
    for token in output_tokens:
        if skip_special_tokens and token in all_special_tokens:
            continue
        if token in get_added_vocab():
            if current_sub_text:
                sub_text = tokenizer.convert_tokens_to_string(current_sub_text)
                sub_texts.append(sub_text)
                current_sub_text = []
            sub_texts.append(token)
        else:
            current_sub_text.append(token)
    if current_sub_text:
        sub_text = tokenizer.convert_tokens_to_string(current_sub_text)
        sub_texts.append(sub_text)
    if space_between_special_tokens:
        return " ".join(sub_texts)
    else:
        return "".join(sub_texts)
