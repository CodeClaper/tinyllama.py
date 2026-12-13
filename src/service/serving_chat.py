from http import HTTPStatus
from time import time
from typing import Literal, Optional, Union, cast
from loguru import logger

from src.defs import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    ErrorResponse,
    UsageInfo,
)
from src.engine.engine import Engine
from src.service.serving_engine import ServingEngine
from src.utils import random_uuid


class ServingChatEngine(ServingEngine):

    def __init__(
        self,
        engine: Engine,
        model: str,
        response_role: str,
        chat_template: Optional[str] = None,
    ) -> None:
        super().__init__(engine=engine, model=model)
        self.response_role = response_role
        self._load_chat_template(chat_template)

    def create_chat_completion(
        self,
        request: ChatCompletionRequest,
    ) -> Union[ErrorResponse, ChatCompletionResponse]:
        """
        Chat completion API similar to OpenAI's API.
        """
        error_check_ret = self._check_model(request)
        if error_check_ret is not None:
            return error_check_ret

        if request.logit_bias is not None and len(request.logit_bias) > 0:
            return self.create_error_response("logit_bias is not currently supported")

        if self.tokenizer is None:
            return self.create_error_response(
                "No tokenizer available. Chat API is not supported.",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

        try:
            prompt = self.tokenizer.apply_chat_template(
                conversation=request.messages,
                tokenize=False,
                add_generation_prompt=request.add_generation_prompt,
            )
        except Exception as e:
            logger.error(f"Error in applying chat template from request: {str(e)}")
            return self.create_error_response(str(e))
        
        request_id = f"cmpl-{random_uuid()}"
        create_time = int(time())
        try:
            token_ids = self._check_prompt_and_tokenize(request, prompt=prompt)
            sampling_params = request.to_sampling_params()
        except Exception as e:
            return self.create_error_response(str(e))

        try:
            self.engine.generate(
                prompt=prompt,
                sampling_params=sampling_params,
                request_id=request_id,
                prompt_token_ids=token_ids,
            )
        except Exception as exc:
            logger.exception(f"Failed to generate chat completion for request {request_id}")
            return self.create_error_response(
                message=f"Failed to generate chat completion: {exc}", 
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR
            )

        # The engine processes requests one step at a time. Keep stepping until
        # the request shows up in the outputs and all of its sequences finish.
        final_output = None
        finished = False
        try:
            while not finished:
                request_outputs = self.engine.step()
                for request_output in request_outputs:
                    if request_output.request_id != request_id:
                        continue
                    final_output = request_output
                    finished = all(
                        output.finish_reason is not None
                        for output in request_output.outputs
                    )
                # If the engine has nothing left to do and we never got a result,
                # stop instead of spinning forever.
                if (not finished and not request_outputs
                    and not self.engine.has_unfinished_requests()
                ):
                    break
        except Exception as exc:  # noqa: BLE001
            logger.exception(f"Failed to generate chat completion for request {request_id}")
            return self.create_error_response(
                message=f"Failed to generate chat completion: {exc}",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

        if final_output is None:
            return self.create_error_response(
                message="Failed to generate chat completion.",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

        choices = []
        completion_tokens = 0
        for output in final_output.outputs:
            completion_tokens += len(output.token_ids)
            choices.append(
                ChatCompletionResponseChoice(
                    index=output.index,
                    message=ChatMessage(
                        role=self.response_role,
                        content=output.text,
                    ),
                    finish_reason=cast(
                        Optional[Literal["stop", "length", "abort"]],
                        output.finish_reason,
                    ),
                )
            )

        prompt_tokens = len(final_output.prompt_token_ids)
        return ChatCompletionResponse(
            id=request_id,
            created=create_time,
            model=request.model,
            choices=choices,
            usage=UsageInfo(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
        )

    def _load_chat_template(self, chat_template: Optional[str]) -> None:
        if self.tokenizer is None:
            logger.warning("No tokenizer available. Chat API will not work.")
            return

        if chat_template is not None:
            try:
                with open(chat_template, "r", encoding="utf-8") as f:
                    self.tokenizer.chat_template = f.read()
            except OSError:
                self.tokenizer.chat_template = chat_template.encode().decode("unicode_escape")
            logger.info(f"Using supplied chat template:\n{self.tokenizer.chat_template}")
        elif self.tokenizer.chat_template is not None:
            logger.info(f"Using default chat template:\n{self.tokenizer.chat_template}")
        else:
            logger.warning("No chat template provide. Chat API will not work.")


