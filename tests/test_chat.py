import os
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx2
from fastapi import FastAPI

from tests.chat_client import ask, connect, next_answer
from tests.conftest import serve


@contextmanager
def run_chat_page(api_url: str, folder: Path) -> Iterator[str]:
    """Run the chat page on a free port and give its URL."""
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "chainlit",
            "run",
            "chainlit_app.py",
            "--headless",
            f"--port={port}",
        ],
        env=os.environ | {"API_URL": api_url, "CHAINLIT_APP_ROOT": str(folder)},
    )
    try:
        wait_until_ready(url, process)
        yield url
    finally:
        process.terminate()
        process.wait()


def wait_until_ready(url: str, process: subprocess.Popen[bytes]) -> None:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        assert process.poll() is None, "The chat page did not start"
        try:
            httpx2.get(f"{url}/health").raise_for_status()
            return
        except httpx2.TransportError:
            time.sleep(0.2)
    raise AssertionError("The chat page did not answer in time")


def test_chat(make_app: Callable[..., FastAPI], tmp_path: Path) -> None:
    with (
        serve(make_app(RATE_LIMIT_PER_MINUTE=2)) as api_url,
        run_chat_page(api_url, tmp_path) as chat_url,
        connect(chat_url) as chat,
    ):
        assert "POST /api/ingest" in next_answer(chat)
        features = httpx2.get(f"{chat_url}/project/settings").json()["features"]
        assert not features["spontaneous_file_upload"]["enabled"]

        # The chat must also find documents that are added while it runs
        file = ("drill.txt", b"The warranty of the drill is two years.")
        httpx2.post(f"{api_url}/api/ingest", files={"file": file}).raise_for_status()
        answer = ask(chat, "How long is the warranty?")
        assert "two years" in answer
        assert answer.endswith("**Sources**\n- drill.txt")

        # The third request within a minute is over the limit
        assert "try again in a minute" in ask(chat, "How long is the warranty?")
