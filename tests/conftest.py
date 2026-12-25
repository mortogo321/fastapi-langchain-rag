import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests import fake_openai


@contextmanager
def serve(app: FastAPI) -> Iterator[str]:
    """Run an app on a free port and give its URL."""
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="warning"))
    thread = threading.Thread(target=server.run)
    thread.start()
    try:
        while not server.started:
            assert thread.is_alive(), "The server did not start"
            time.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join()


@pytest.fixture(scope="session")
def openai_url() -> Iterator[str]:
    with serve(fake_openai.app) as url:
        yield f"{url}/v1"


@pytest.fixture
def make_app(
    openai_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Callable[..., FastAPI]:
    """Give a function that creates the app with an empty store and the given settings."""
    monkeypatch.setenv("OPENAI_BASE_URL", openai_url)

    def make(**settings: Any) -> FastAPI:
        values: dict[str, Any] = {
            "OPENAI_API_KEY": fake_openai.API_KEY,
            "CHROMA_DB_PATH": str(tmp_path / "db"),
        }
        return create_app(Settings(_env_file=None, **(values | settings)))

    return make


@pytest.fixture
def client(make_app: Callable[..., FastAPI]) -> TestClient:
    return TestClient(make_app())
