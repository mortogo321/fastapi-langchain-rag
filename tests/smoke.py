"""Checks the running Docker stack from the outside. Not part of the normal tests: make smoke"""

import httpx2

from tests.chat_client import ask, connect, next_answer


def test_chat_answers_from_a_new_document() -> None:
    file = ("smoke-test.txt", b"The warranty of the smoke test drill is two years.")
    httpx2.post("http://localhost:8000/api/ingest", files={"file": file}).raise_for_status()

    with connect("http://localhost:8080") as chat:
        assert "Welcome" in next_answer(chat)
        answer = ask(chat, "How long is the warranty of the smoke test drill?")

    assert "two years" in answer
    assert "- smoke-test.txt" in answer
