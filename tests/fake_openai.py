"""
A stand-in for the OpenAI API, so that the tests and the demo need no key.

Its embeddings count the tokens of a text, so texts that share words are close to each other.
Its chat model answers with the prompt, which shows what the real model would be given.
"""

import math
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

API_KEY = "test-key"
DIMENSIONS = 256

app = FastAPI()


class EmbeddingRequest(BaseModel):
    model: str
    input: list[list[int]]


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: list[Message]
    temperature: float | None = None
    reasoning_effort: str = "medium"


@app.exception_handler(HTTPException)
async def error_response(request: Request, error: HTTPException) -> JSONResponse:
    return JSONResponse({"error": {"message": error.detail}}, status_code=error.status_code)


def check_key(authorization: str) -> None:
    if authorization != f"Bearer {API_KEY}":
        key = authorization.removeprefix("Bearer ")
        raise HTTPException(401, f"Incorrect API key provided: {key}.")


def embed(tokens: list[int]) -> list[float]:
    vector = [0.0] * DIMENSIONS
    for token in tokens:
        vector[token % DIMENSIONS] += 1
    length = math.hypot(*vector)
    return [value / length for value in vector]


@app.post("/v1/embeddings")
def embeddings(request: EmbeddingRequest, authorization: str = Header()) -> dict[str, Any]:
    check_key(authorization)
    return {
        "object": "list",
        "model": request.model,
        "data": [
            {"object": "embedding", "index": index, "embedding": embed(tokens)}
            for index, tokens in enumerate(request.input)
        ],
        "usage": {"prompt_tokens": 1, "total_tokens": 1},
    }


@app.post("/v1/chat/completions")
def chat(request: ChatRequest, authorization: str = Header()) -> dict[str, Any]:
    check_key(authorization)
    if request.temperature is not None and request.reasoning_effort != "none":
        raise HTTPException(400, "'temperature' is not supported with reasoning.")
    answer = {"role": "assistant", "content": request.messages[-1].content}
    return {
        "id": "chatcmpl-fake",
        "object": "chat.completion",
        "created": 0,
        "model": request.model,
        "choices": [{"index": 0, "finish_reason": "stop", "message": answer}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
