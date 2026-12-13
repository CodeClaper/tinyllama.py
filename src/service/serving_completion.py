from http import HTTPStatus
from time import time
from typing import Literal, Optional, Union, cast

from loguru import logger

from src.defs import (
    CompletionRequest,
    CompletionResponse,
    CompletionResponseChoice,
    ErrorResponse,
    UsageInfo,
)
from src.engine.engine import Engine
from src.service.serving_engine import ServingEngine
from src.utils import random_uuid


class ServingCompletionEngine(ServingEngine):

    def __init__(
        self,
        engine: Engine,
        model: str,
    ) -> None:
        super().__init__(engine=engine, model=model)

    def create_completion(
        self,
        request: CompletionRequest,
    ) -> Union[ErrorResponse, CompletionResponse]:
        """
        Completion API similar to OpenAI's API.
        """
        error_check_ret = self._check_model(request)
        if error_check_ret is not None:
            return error_check_ret

        if request.stream:
            return self.create_error_response("Streaming is not supported yet.")

        request_id = f"cmpl-{random_uuid()}"
        prompt = request.prompt
        sampling_params = request.to_sampling_params()
        create_time = int(time())

        try:
            self.engine.generate(
                prompt=prompt,
                sampling_params=sampling_params,
                request_id=request_id,
            )

            # The engine processes requests one step at a time. Keep stepping until
            # the request shows up in the outputs and all of its sequences finish.
            final_output = None
            finished = False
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
                        and not self.engine.has_unfinished_requests()):
                    break
        except Exception as exc:  # noqa: BLE001
            logger.exception(f"Failed to generate completion for request {request_id}.")
            return self.create_error_response(
                message=f"Failed to generate completion: {exc}",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

        if final_output is None:
            return self.create_error_response(
                message="Failed to generate completion.",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )

        choices = []
        completion_tokens = 0
        for output in final_output.outputs:
            text = prompt + output.text if request.echo else output.text
            completion_tokens += len(output.token_ids)
            choices.append(
                CompletionResponseChoice(
                    text=text,
                    index=output.index,
                    logprobs=None,
                    finish_reason=cast(
                        Optional[Literal["stop", "length"]],
                        output.finish_reason,
                    ),
                )
            )

        prompt_tokens = len(final_output.prompt_token_ids)
        return CompletionResponse(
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
