import argparse
import json
import fastapi
import uvicorn

from http import HTTPStatus
from time import time
from loguru import logger
from fastapi import Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from src.args import EngineArgs
from src.defs import CompletionRequest, ErrorResponse
from src.engine.engine import Engine
from src.logger import setup_logging
from src.sampler_params import SamplerParams
from src.utils import random_uuid

app = fastapi.FastAPI()

def create_error_response(status_code: HTTPStatus, message: str) -> JSONResponse:
    return JSONResponse(
        ErrorResponse(message=message, type="invalid_request_error").model_dump(),
        status_code=status_code
    )


@app.get("/v1/models")
async def get_available_models():
    """Get all available models."""
    models_list = ["qwen2.5", "qwen3.5"]
    return models_list

@app.post("/v1/completions")
async def create_completion(raw_request: Request):
    """Completion API similar to OpenAI's API. """
    try:
        request = CompletionRequest(**await raw_request.json())
    except (json.JSONDecodeError, ValidationError) as exc:
        return create_error_response(HTTPStatus.BAD_REQUEST, f"Invalid request: {exc}")

    model_name = request.model
    error_check_ret = engine.check_model_supported(model_name)
    if error_check_ret is not None:
        return create_error_response(HTTPStatus.NOT_FOUND, error_check_ret)

    if request.stream:
        return create_error_response(HTTPStatus.BAD_REQUEST, "Streaming is not supported yet.")

    request_id = f"cmpl-{random_uuid()}"
    prompt = request.prompt
    create_time = int(time())
    try:
        sampling_params = SamplerParams(
            n=request.n,
            best_of=request.best_of,
            presence_penalty=request.presence_penalty,
            frequency_penalty=request.frequency_penalty,
            temperature=request.temperature,
            top_p=request.top_p,
            top_k=request.top_k,
            stop=request.stop,
            ignore_eos=request.ignore_eos,
            max_tokens=request.max_tokens,
            logprobs=request.logprobs,
            use_beam_search=request.use_beam_search,
        )
    except ValueError as exc:
        return create_error_response(HTTPStatus.BAD_REQUEST, f"Invalid request: {exc}")

    try:
        engine.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=request_id,
        )

        # The engine processes requests one step at a time. Keep stepping until
        # the request shows up in the outputs and all of its sequences finish.
        final_output = None
        finished = False
        while not finished:
            request_outputs = engine.step()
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
            if not finished and not request_outputs and not engine.has_unfinished_requests():
                break
    except Exception as exc:  # noqa: BLE001
        logger.exception(f"Failed to generate completion for request {request_id}.")
        return create_error_response(
            HTTPStatus.INTERNAL_SERVER_ERROR,
            f"Failed to generate completion: {exc}",
        )

    if final_output is None:
        return create_error_response(
            HTTPStatus.INTERNAL_SERVER_ERROR,
            "Failed to generate completion.",
        )

    choices = []
    completion_tokens = 0
    for output in final_output.outputs:
        text = prompt + output.text if request.echo else output.text
        completion_tokens += len(output.token_ids)
        choices.append({
            "text": text,
            "index": output.index,
            "logprobs": None,
            "finish_reason": output.finish_reason,
        })

    prompt_tokens = len(final_output.prompt_token_ids)
    return JSONResponse(content={
        "id": request_id,
        "object": "text_completion",
        "created": create_time,
        "model": model_name,
        "choices": choices,
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    })

if __name__ == "__main__":
    setup_logging()
    parser = argparse.ArgumentParser(prog="python -m src.api", description="Tinyllama.py OpenAI-Compatible RESTful API server.")
    parser.add_argument("--host",       type=str, default="localhost", help="host name")
    parser.add_argument("--port",       type=int, default=8080, help="port number")
    parser.add_argument("--model",      type=str, required=True, help="name or path the huggingface model to use.")
    parser.add_argument("--tokenizer",  type=str, default=None, help="name or path the huggingface tokenizer to use.")
    parser.add_argument("--tokenizer-mode",  type=str, default="auto", choices=['auto', 'slow'], help='tokenizer mode, "auto" will use fast tokenizer if available, and "slow" will alway use the slow tokenizer.')
    parser.add_argument("--trust-remote-code", action='store_true', help="trust remote code from huggingface," )
    parser.add_argument("--block-size", type=int, default=EngineArgs.block_size, choices=[8, 16, 32], help="token block size")
    parser.add_argument("--swap_space", type=int, default=EngineArgs.swap_space, help="CPU swap space size (GB) per GPU.")
    parser.add_argument("--max-model-len", type=int, default=EngineArgs.max_model_len, help='model context length. If unspecifid, will be automatically derived from model.')
    parser.add_argument("--dtype",      type=str, default="auto", choices=['auto', 'half', 'bfloat16', 'float'], help='data type for model weights and activations. '
                                                                                                                      'The "auto" option will use FP16 precision '
                                                                                                                      'for FP32 and FP16 models, and BF precision for BF16 models')
    parser.add_argument("--gpu-memory-utilization", type=float, default=EngineArgs.gpu_memory_utilization, help="the percentage of CPU memory to be usedd for the model executor")
    parser.add_argument('--download-dir', type=str, help='directory to download and load the weights.') 
    parser.add_argument('--local-dir', type=str, help='local directory to load the weights.') 
    parser.add_argument('--use-np-weights', action='store_true', help='save a numpy copy of model weights for faster loading. This can increase the disk usage by up to 2x.')
    parser.add_argument("--max-num-batched-tokens", type=int, default=EngineArgs.max_num_batched_tokens, help="maximum number of tokens processed in a single iteration")
    parser.add_argument("--max-num-seqs", type=int, default=EngineArgs.max_num_seqs, help="maximum number of sequences processed in a single iteration")
    parser.add_argument("--max-paddings", type=int, default=EngineArgs.max_paddings, help="maximum number of paddings in a batch.")
    parser.add_argument("--enable-lora", action="store_true", help="if true, enable handling of LoRA adapter.")
    parser.add_argument("--max-loras", type=int, default=EngineArgs.max_loras, help="max number of LoRAs in a single bath.")
    parser.add_argument("--max-lora-rank", type=int, default=EngineArgs.max_lora_rank, help="max LoRA rank.")
    parser.add_argument("--max-cpu-loras", type=int, default=EngineArgs.max_cpu_loras, help="max number of LoRAs to store in CPU memory. Must be >= than max_num_seqs. Default to max_num_seqs.")
    args = parser.parse_args()
    engine_args = EngineArgs.from_cli_args(args)
    model_config, cache_config, scheduler_config, lora_config = engine_args.create_engine_configs()
    engine = Engine(
        model_config=model_config,
        cache_config=cache_config,
        scheduler_config=scheduler_config,
        lora_config=lora_config,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    logger.info(f"Running model: {model_config.model}")
    uvicorn.run(app=app, host=args.host, port=args.port, log_level="info", log_config=None, timeout_keep_alive=10)

