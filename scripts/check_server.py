"""Smoke-test a running server: completion, chat, streaming chat, concurrency,
and that a repeated conversation reports cached prompt tokens."""

import asyncio
import json
import sys

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:30010"


async def main():
    async with httpx.AsyncClient(base_url=BASE, timeout=120) as c:
        r = await c.post("/v1/completions", json={"prompt": "The capital of France is", "max_tokens": 12,
                                                   "temperature": 0})
        print("completion:", r.json()["choices"][0]["text"].strip()[:60], r.json()["usage"])
        msgs = [{"role": "user", "content": "Name three uses of a KV cache, briefly."}]
        r = await c.post("/v1/chat/completions", json={"messages": msgs, "max_tokens": 60, "temperature": 0})
        ans = r.json()["choices"][0]["message"]["content"]
        print("chat:", ans[:80].replace("\n", " "), r.json()["usage"])
        # Streaming, second turn of the same conversation: prefix should be cached.
        msgs += [{"role": "assistant", "content": ans}, {"role": "user", "content": "Now in one word."}]
        pieces, usage = [], None
        async with c.stream("POST", "/v1/chat/completions",
                            json={"messages": msgs, "max_tokens": 20, "temperature": 0, "stream": True,
                                  "stream_options": {"include_usage": True}}) as s:
            async for line in s.aiter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    d = json.loads(line[6:])
                    pieces.append(d["choices"][0]["delta"].get("content", ""))
                    usage = d.get("usage", usage)
        print("stream:", repr("".join(pieces)), usage)
        assert usage["prompt_tokens_details"]["cached_tokens"] > 0, "second turn should hit the prefix cache"

        async def one(i):
            r = await c.post("/v1/completions", json={"prompt": f"Count from {i}:", "max_tokens": 32,
                                                       "temperature": 0.7})
            return r.json()["usage"]["completion_tokens"]
        outs = await asyncio.gather(*[one(i) for i in range(32)])
        print("32 concurrent requests ok, completion tokens:", sum(outs))
        print("stats:", (await c.get("/stats")).json()["scheduler"])


asyncio.run(main())
