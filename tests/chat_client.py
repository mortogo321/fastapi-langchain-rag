"""Talks to the chat page over its web socket, like the browser does."""

from collections.abc import Iterator
from contextlib import contextmanager
from uuid import uuid4

import socketio


@contextmanager
def connect(url: str) -> Iterator[socketio.SimpleClient]:
    with socketio.SimpleClient() as chat:
        session = {"sessionId": str(uuid4()), "clientType": "webapp"}
        chat.connect(url, auth=session, transports=["websocket"], socketio_path="/ws/socket.io")
        chat.emit("connection_successful")
        yield chat


def next_answer(chat: socketio.SimpleClient) -> str:
    while True:
        event, *data = chat.receive(timeout=30)
        if event == "new_message" and data[0]["type"] == "assistant_message":
            answer: str = data[0]["output"]
            return answer


def ask(chat: socketio.SimpleClient, question: str) -> str:
    message = {
        "id": str(uuid4()),
        "name": "User",
        "type": "user_message",
        "output": question,
        "createdAt": "2026-01-01T00:00:00Z",
    }
    chat.emit("client_message", {"message": message, "fileReferences": []})
    return next_answer(chat)
