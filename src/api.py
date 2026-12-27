import argparse
import json
from http import HTTPStatus

import fastapi
import uvicorn
from fastapi import Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import ValidationError

from src.args import EngineArgs
from src.defs import ChatCompletionRequest, CompletionRequest, ErrorResponse
from src.engine.engine import Engine
from src.logger import setup_logging
from src.service.serving_chat import ServingChatEngine
from src.service.serving_completion import ServingCompletionEngine

app = fastapi.FastAPI()

serving_completion: ServingCompletionEngine
serving_chat: ServingChatEngine

def create_error_response(status_code: HTTPStatus, message: str) -> JSONResponse:
    return JSONResponse(
        ErrorResponse(message=message, type="invalid_request_error", code=HTTPStatus.BAD_REQUEST.value).model_dump(),
        status_code=status_code
    )


@app.get("/v1/models")
async def get_available_models():
    """Get all available models."""
    models_list = [serving_chat.model]
    return models_list

@app.post("/v1/completions")
async def create_completion(raw_request: Request):
    """Completion API similar to OpenAI's API. """
    try:
        request = CompletionRequest(**await raw_request.json())
    except (json.JSONDecodeError, ValidationError) as exc:
        return create_error_response(HTTPStatus.BAD_REQUEST, f"Invalid request: {exc}")

    response = serving_completion.create_completion(request)
    if isinstance(response, ErrorResponse):
        return JSONResponse(content=response.model_dump(), status_code=response.code)
    return JSONResponse(content=response.model_dump())

@app.post("/v1/chat/completions")
async def create_chat_completion(raw_request: Request):
    """ Chat completion API similar to OpenAI's API. """
    try:
        request = ChatCompletionRequest(**await raw_request.json())
    except (json.JSONDecodeError, ValidationError) as exc:
        return create_error_response(HTTPStatus.BAD_REQUEST, f"Invalid request: {exc}")

    response = serving_chat.create_chat_completion(request)
    if isinstance(response, ErrorResponse):
        return JSONResponse(content=response.model_dump(), status_code=response.code)
    return JSONResponse(content=response.model_dump())


if __name__ == "__main__":
    setup_logging()
    parser = argparse.ArgumentParser(prog="python -m src.api", description="Tinyllama.py OpenAI-Compatible RESTful API server.")
    parser.add_argument("--host",       type=str, default="localhost", help="host name")
    parser.add_argument("--port",       type=int, default=8080, help="port number")
    parser.add_argument("--chat-template", type=str,  default=None, help="The file path to the chat template, or the template in single-line form for the specified model.")
    parser.add_argument("--response-role", type=str,  default="assistant", help="The role name to return if `request.add_generation_prompt=true0`.")
    parser.add_argument("--model",      type=str, required=True, help="name or path the huggingface model to use.")
    parser.add_argument("--tokenizer",  type=str, default=None, help="name or path the huggingface tokenizer to use.")
    parser.add_argument("--tokenizer-mode",  type=str, default="auto", choices=['auto', 'slow'], help='tokenizer mode, "auto" will use fast tokenizer if available, and "slow" will alway use the slow tokenizer.')
    parser.add_argument("--trust-remote-code", action='store_true', help="trust remote code from huggingface," )
    parser.add_argument("--block-size", type=int, default=EngineArgs.block_size, choices=[8, 16, 32], help="token block size")
    parser.add_argument("--enable-prefix-caching", action='store_true', help="Enables automatics prefix caching.")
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
    serving_completion = ServingCompletionEngine(engine=engine, model=model_config.model)
    serving_chat = ServingChatEngine(engine=engine, model=model_config.model, response_role=args.response_role, chat_template=args.chat_template)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    logger.info(f"Running model: {model_config.model}")
    uvicorn.run(app=app, host=args.host, port=args.port, log_level="info", log_config=None, timeout_keep_alive=10)

