"""Chat page for the RAG API."""

import logging
import os

import chainlit as cl
import httpx2
from chainlit.config import SpontaneousFileUploadFeature, config

logger = logging.getLogger(__name__)

# Documents go to the API, so the page must not offer to attach files
config.features.spontaneous_file_upload = SpontaneousFileUploadFeature(enabled=False)

# Answers can take a while
api = httpx2.AsyncClient(base_url=os.environ.get("API_URL", "http://localhost:8000"), timeout=60)


@cl.on_chat_start
async def welcome() -> None:
    await cl.Message(
        "Welcome to the **RAG Knowledge Assistant**!\n\n"
        "1. Upload documents to the API with `POST /api/ingest`\n"
        "2. Ask me a question about them"
    ).send()


@cl.on_message
async def answer(message: cl.Message) -> None:
    try:
        response = await api.post("/api/query", json={"question": message.content})
        response.raise_for_status()
    except httpx2.HTTPError as error:
        logger.error("The API gave no answer: %r", error)
        await cl.Message(
            "Sorry, I could not get an answer. "
            "Please try again in a minute, or with a shorter question."
        ).send()
        return

    result = response.json()
    content = result["answer"]
    if result["sources"]:
        content += "\n\n**Sources**\n" + "\n".join(f"- {source}" for source in result["sources"])
    await cl.Message(content).send()
