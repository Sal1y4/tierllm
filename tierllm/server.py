"""OpenAI-compatible HTTP server.

The engine is single-threaded and owns the GPU: it runs in its own thread,
looping ``step()``. HTTP handlers (asyncio, uvicorn) hand requests over a
thread-safe queue, and the engine thread pushes new tokens back to each
request's asyncio queue with ``call_soon_threadsafe``. Streaming uses
server-sent events in the OpenAI chunk format.

Endpoints: POST /v1/completions, POST /v1/chat/completions, GET /v1/models,
GET /health, GET /stats.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import queue
import threading
import time
import uuid

import uvicorn
from fastapi import FastAPI, HTTPException, Request as HTTPRequest
from fastapi.responses import JSONResponse, StreamingResponse

from tierllm.config import EngineConfig
from tierllm.engine.engine import LLMEngine
from tierllm.engine.request import Request, SamplingParams

log = logging.getLogger("tierllm.server")


class EngineThread:
    def __init__(self, engine: LLMEngine):
        self.engine = engine
        self.inbox: queue.Queue = queue.Queue()
        self.active: dict[int, tuple[Request, asyncio.AbstractEventLoop, asyncio.Queue, list]] = {}
        self.thread = threading.Thread(target=self._loop, daemon=True, name="engine")
        self.stop = False

    def start(self):
        self.thread.start()

    def submit(self, prompt_ids, sp: SamplingParams, loop, out_q: asyncio.Queue) -> None:
        self.inbox.put((prompt_ids, sp, loop, out_q))

    def _drain_inbox(self, block: bool):
        try:
            item = self.inbox.get(timeout=0.05) if block else self.inbox.get_nowait()
        except queue.Empty:
            return
        while True:
            prompt_ids, sp, loop, out_q = item
            try:
                r = self.engine.add_request(prompt_ids, sp)
                self.active[r.rid] = (r, loop, out_q, [0])
            except ValueError as e:
                loop.call_soon_threadsafe(out_q.put_nowait, ("error", str(e)))
            try:
                item = self.inbox.get_nowait()
            except queue.Empty:
                return

    def _loop(self):
        eng = self.engine
        while not self.stop:
            self._drain_inbox(block=not eng.has_work())
            if not eng.has_work():
                continue
            finished = {r.rid for r in eng.step()}
            for rid, (r, loop, out_q, sent) in list(self.active.items()):
                n = len(r.output_ids)
                if n > sent[0]:
                    loop.call_soon_threadsafe(out_q.put_nowait, ("tokens", r.output_ids[sent[0]:n]))
                    sent[0] = n
                if rid in finished:
                    loop.call_soon_threadsafe(out_q.put_nowait, ("done", r))
                    del self.active[rid]


def build_app(engine: LLMEngine, model_name: str) -> FastAPI:
    app = FastAPI()
    worker = EngineThread(engine)
    worker.start()
    tok = engine.tokenizer

    def sampling_from(body) -> SamplingParams:
        stop_ids = []
        return SamplingParams(
            max_new_tokens=int(body.get("max_tokens") or body.get("max_completion_tokens") or 128),
            temperature=float(body.get("temperature", 1.0)),
            top_p=float(body.get("top_p", 1.0)),
            top_k=int(body.get("top_k", -1)),
            ignore_eos=bool(body.get("ignore_eos", False)),
            stop_token_ids=stop_ids,
        )

    def usage(r: Request):
        return {"prompt_tokens": len(r.prompt_ids), "completion_tokens": len(r.output_ids),
                "total_tokens": len(r.prompt_ids) + len(r.output_ids),
                "prompt_tokens_details": {"cached_tokens": r.cached_tokens_total}}

    async def run(prompt_ids, body, chat: bool):
        sp = sampling_from(body)
        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue = asyncio.Queue()
        worker.submit(prompt_ids, sp, loop, out_q)
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        obj = "chat.completion" if chat else "text_completion"

        if not body.get("stream"):
            ids = []
            while True:
                kind, val = await out_q.get()
                if kind == "error":
                    raise HTTPException(400, val)
                if kind == "tokens":
                    ids += val
                if kind == "done":
                    text = tok.decode(val.output_ids, skip_special_tokens=True)
                    choice = {"index": 0, "finish_reason": val.finish_reason}
                    if chat:
                        choice["message"] = {"role": "assistant", "content": text}
                    else:
                        choice["text"] = text
                    return JSONResponse({"id": rid, "object": obj, "created": created, "model": model_name,
                                         "choices": [choice], "usage": usage(val)})

        async def events():
            ids, sent_text = [], ""
            if chat:
                first = {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}
                yield _sse({"id": rid, "object": "chat.completion.chunk", "created": created,
                            "model": model_name, "choices": [first]})
            while True:
                kind, val = await out_q.get()
                if kind == "error":
                    yield _sse({"error": {"message": val}})
                    break
                if kind == "tokens":
                    ids += val
                    # Decode the whole output and send the new suffix, so
                    # multi-token characters are never split.
                    text = tok.decode(ids, skip_special_tokens=True)
                    if text.endswith("�"):
                        continue
                    delta, sent_text = text[len(sent_text):], text
                    if delta:
                        yield _sse(_chunk(rid, created, model_name, chat, delta, None))
                if kind == "done":
                    last = _chunk(rid, created, model_name, chat, "", val.finish_reason)
                    if body.get("stream_options", {}).get("include_usage"):
                        last["usage"] = usage(val)
                    yield _sse(last)
                    break
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.post("/v1/completions")
    async def completions(req: HTTPRequest):
        body = await req.json()
        p = body.get("prompt", "")
        if isinstance(p, list) and p and isinstance(p[0], int):
            ids = p
        elif isinstance(p, str):
            ids = tok.encode(p)
        else:
            raise HTTPException(400, "prompt must be a string or a list of token ids")
        return await run(ids, body, chat=False)

    @app.post("/v1/chat/completions")
    async def chat(req: HTTPRequest):
        body = await req.json()
        ids = tok.apply_chat_template(body["messages"], add_generation_prompt=True, tokenize=True,
                                      enable_thinking=bool(body.get("enable_thinking", False)))
        return await run(list(ids), body, chat=True)

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "tierllm"}]}

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.get("/stats")
    async def stats():
        c = engine.cache
        return {"scheduler": engine.scheduler.stats, "cache": c.stats.__dict__,
                "transfer": c.transfer.stats if c.transfer else {},
                "gpu_free_pages": c.gpu.num_free, "gpu_cached_pages": c.device_pages,
                "host_cached_pages": c.host_tree_pages}

    return app


def _chunk(rid, created, model, chat, text, finish):
    if chat:
        return {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": {"content": text} if text else {}, "finish_reason": finish}]}
    return {"id": rid, "object": "text_completion", "created": created, "model": model,
            "choices": [{"index": 0, "text": text, "finish_reason": finish}]}


def _sse(obj) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30010)
    ap.add_argument("--host-pages", type=int, default=0)
    ap.add_argument("--gpu-pages", type=int, default=None)
    ap.add_argument("--policy", default="write_back")
    ap.add_argument("--mem", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--max-running", type=int, default=128)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    eng = LLMEngine(EngineConfig(model=args.model, num_host_pages=args.host_pages, num_gpu_pages=args.gpu_pages,
                                 tier_policy=args.policy, gpu_memory_utilization=args.mem,
                                 max_model_len=args.max_model_len, chunk_size=args.chunk,
                                 max_running=args.max_running, cuda_graph_max_bs=min(128, args.max_running)))
    app = build_app(eng, args.model)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
