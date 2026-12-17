"""TEST DOUBLE: a deterministic OpenAI-compatible upstream for the browser end-to-end test only.
Odd calls return an answer that contradicts the document; even calls return a supported one."""
import itertools

from fastapi import FastAPI

app = FastAPI()
calls = itertools.count(1)
WRONG = "The Harlow Valley rail line has 25 stations and was built by Napoleon in 1750."
RIGHT = "The Harlow Valley rail line has 12 stations today."


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": "fake-model", "object": "model"}]}


@app.post("/v1/chat/completions")
def chat(body: dict):
    text = WRONG if next(calls) % 2 else RIGHT
    return {"model": body["model"], "usage": {"prompt_tokens": 50, "completion_tokens": 12},
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}]}
