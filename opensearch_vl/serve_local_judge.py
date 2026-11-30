"""Serve a local text judge for OpenSearch-VL's chat-completions clients."""

from __future__ import annotations

import argparse
from pathlib import Path
from threading import Lock
from typing import Literal

import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int = Field(default=256, ge=1, le=1024)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    stream: bool = False


def create_app(model_path: Path, device: str) -> FastAPI:
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map={"": device},
    ).eval()
    model_name = model_path.name
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.eos_token_id
    generation_lock = Lock()
    app = FastAPI(title="OpenSearch-VL Local Judge")

    @app.get("/health")
    def health() -> dict:
        return {"status": "ready", "model": model_name}

    @app.post("/v1/chat/completions")
    def complete(request: ChatRequest) -> dict:
        if request.model != model_name:
            raise HTTPException(status_code=404, detail=f"Available model: {model_name}")
        if request.stream:
            raise HTTPException(status_code=400, detail="Streaming is unsupported")

        inputs = tokenizer.apply_chat_template(
            [message.model_dump() for message in request.messages],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        prompt_tokens = inputs.input_ids.shape[-1]
        if prompt_tokens + request.max_tokens > model.config.max_position_embeddings:
            raise HTTPException(status_code=400, detail="Request exceeds the judge's context length")

        do_sample = request.temperature > 0
        generation_args = {"temperature": request.temperature} if do_sample else {}
        with generation_lock, torch.inference_mode():
            outputs = model.generate(
                **inputs.to(model.device),
                max_new_tokens=request.max_tokens,
                do_sample=do_sample,
                pad_token_id=pad_token_id,
                **generation_args,
            )
            generated = outputs[0, prompt_tokens:].tolist()

        return {
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": tokenizer.decode(generated, skip_special_tokens=True).strip(),
                    },
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": len(generated),
                "total_tokens": prompt_tokens + len(generated),
            },
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Path to a downloaded instruction model")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    if not args.model.is_dir():
        parser.error(f"Model directory does not exist: {args.model}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Start with a GPU or pass --device cpu.")

    uvicorn.run(create_app(args.model, args.device), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
