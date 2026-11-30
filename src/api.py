import argparse
import json
import os
from http import HTTPStatus
from logging import INFO
from time import time

import fastapi
from loguru import logger
import uvicorn
from fastapi import Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from src.config import CacheConfig, ModelConfig, SchedulerConfig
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

def create_model_config(args: argparse.Namespace) -> ModelConfig:
    """Create the ModelConfig from the parsed command-line arguments. """
    return ModelConfig(
        model=args.model, 
        dtype=args.dtype, 
        download_dir=args.download_dir, 
        local_dir=args.local_dir, 
        use_np_weights=args.use_np_weights
    )

def create_cache_config(args: argparse.Namespace) -> CacheConfig:
    """Create the CacheConfig from the parsed command-line arguments. """
    return CacheConfig(
        block_size=args.block_size, 
        swap_space=args.swap_space,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )

def create_scheduler_config(args: argparse.Namespace) -> SchedulerConfig:
    """Create the SchedulerConfig from the parsed command-line arguments. """
    return SchedulerConfig(
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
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
            for request_output in engine.step():
                if request_output.request_id != request_id:
                    continue
                final_output = request_output
                finished = all(
                    output.finish_reason is not None
                    for output in request_output.outputs
                )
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
    parser.add_argument("--model",      type=str, required=True, help="name or path the huggingface model to use")
    parser.add_argument("--block-size", type=int, default=16, choices=[8, 16, 32], help="token block size")
    parser.add_argument("--swap_space", type=int, default=8, help="CPU swap space size (GB) per GPU.")
    parser.add_argument("--dtype",      type=str, default="auto", choices=['auto', 'half', 'bfloat16', 'float'], help='data type for model weights and activations. '
                                                                                                                      'The "auto" option will use FP16 precision '
                                                                                                                      'for FP32 and FP16 models, and BF precision for BF16 models')
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90, help="the percentage of CPU memory to be usedd for the model executor")
    parser.add_argument('--download-dir', type=str, help='directory to download and load the weights.') 
    parser.add_argument('--local-dir', type=str, help='local directory to load the weights.') 
    parser.add_argument('--use-np-weights', action='store_true', help='save a numpy copy of model weights for faster loading. This can increase the disk usage by up to 2x.')
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048, help="maximum number of tokens processed in a single iteration")
    parser.add_argument("--max-num-seqs", type=int, default=256, help="maximum number of sequences processed in a single iteration")
    args = parser.parse_args()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    model_config = create_model_config(args)
    cache_config = create_cache_config(args)
    scheduler_config = create_scheduler_config(args)
    engine = Engine(
        model_config=model_config,
        cache_config=cache_config,
        scheduler_config=scheduler_config,
    )
    logger.info(f"Running model: {model_config.model}")
    uvicorn.run(app=app, host=args.host, port=args.port, log_level="info", log_config=None, timeout_keep_alive=10)

