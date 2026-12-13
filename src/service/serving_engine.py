
from http import HTTPStatus
from typing import List, Optional, Union

from src.defs import ChatCompletionRequest, CompletionRequest, ErrorResponse
from src.engine.engine import Engine
from src.tokenizer import load_hf_tokenizer


class ServingEngine:

    def __init__(
        self,
        engine: Engine,
        model: str,
    ) -> None:
        self.engine = engine
        self.model = model
        self.max_model_len = 0
        self.tokenizer = None
        self._post_init()
    
    def _post_init(self) -> None:
        model_config = self.engine.model_config
        self.max_model_len = model_config.max_model_len
        self.tokenizer = load_hf_tokenizer(model_config.tokenizer)

    def create_error_response(
        self,
        message: str,
        err_type: str = "BadRequestError",
        status_code: HTTPStatus = HTTPStatus.BAD_REQUEST,
    ) -> ErrorResponse:
        return ErrorResponse(
            message=message, 
            type=err_type,
            code=status_code.value
        )

    def _check_model(
        self, 
        request: Union[CompletionRequest, ChatCompletionRequest]
    ) -> Optional[ErrorResponse]:
        if request.model == self.model:
            return None
        return self.create_error_response(
            message=f"The model `{request.model}` does not exist.",
            err_type="NotFoundError",
            status_code=HTTPStatus.NOT_FOUND,
        )

    def _check_prompt_and_tokenize(
        self,
        request: Union[CompletionRequest, ChatCompletionRequest],
        prompt: Optional[str] = None,
        prompt_ids: Optional[List[int]] = None,
    ) -> List[int]:
        if not (prompt or prompt_ids):
            raise ValueError("Either prompt or prompt_ids should be provided.")
        if (prompt and prompt_ids):
            raise ValueError("Only one of prompt or prompt_ids should be provided.")
        
        assert self.tokenizer
        input_ids = (prompt_ids if prompt_ids is not None else self.tokenizer(prompt).input_ids)
        token_len = len(input_ids)

        if request.max_tokens is None:
            request.max_tokens = self.max_model_len - token_len

        if token_len + request.max_tokens > self.max_model_len:
            raise ValueError(
                f"This model's maximum context length is {self.max_model_len} tokens. "
                f"However, you requested {request.max_tokens + token_len} tokens "
                f"({token_len} in the messages, "
                f"{request.max_tokens} in the completion). "
                f"Please reduce the length of the messages or completion.", )
        
        return input_ids
