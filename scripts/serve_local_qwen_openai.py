"""Minimal zero-mock OpenAI-compatible `/v1/chat/completions` server for local Qwen models.

Works cleanly on CPU (e.g., cse 24-core with Qwen2.5-0.5B-Instruct) or CUDA GPU (vLLM-free fallback).
Used by `agl-server` Gateway Proxy so Microsoft Agent Lightning v1.0.4 logs real LLM traces.
"""
from __future__ import annotations

import argparse
import time
import uuid

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer


class ChatReq(BaseModel):
    model: str
    messages: list[dict[str, str]]
    max_tokens: int = 48
    temperature: float = 0.2


def build_app(model_name: str, device: str, threads: int) -> FastAPI:
    if device == "cpu":
        torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float16 if device == "cuda" else torch.float32
    mdl = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    mdl.eval()
    app = FastAPI(title="KART-9000 Local Qwen OpenAI Server")

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "model": model_name, "device": device}

    @app.get("/v1/models")
    def list_models():
        return {"object": "list", "data": [{"id": model_name, "object": "model"}]}

    @app.post("/v1/chat/completions")
    @app.post("/chat/completions")
    def chat(req: ChatReq):
        t0 = time.perf_counter()
        prompt = tok.apply_chat_template(req.messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(prompt, return_tensors="pt").to(device)
        do_sample = req.temperature > 0.05
        with torch.no_grad():
            out = mdl.generate(
                **inputs,
                max_new_tokens=max(4, min(128, req.max_tokens)),
                do_sample=do_sample,
                temperature=req.temperature if do_sample else None,
                pad_token_id=tok.eos_token_id,
            )
        gen_ids = out[0, inputs["input_ids"].shape[1] :]
        text = tok.decode(gen_ids, skip_special_tokens=True).strip()
        p_tok = int(inputs["input_ids"].shape[1])
        c_tok = int(gen_ids.shape[0])
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
            },
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    app = build_app(args.model, args.device, args.threads)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
