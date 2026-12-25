import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx2 import Response
from pydantic import ValidationError
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.middleware import rate_limiter
from app.services.rag_chain import NO_ANSWER
from app.services.vector_store import VectorStoreService
from tests import fake_openai

ORIGIN = {"Origin": "https://example.com"}


def make_pdf(*pages: str, password: str = "", stream_filter: str = "") -> bytes:
    writer = PdfWriter()
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    fonts = DictionaryObject({NameObject("/F1"): font})
    for text in pages:
        content = DecodedStreamObject()
        content.set_data(f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode())
        if stream_filter:
            content[NameObject("/Filter")] = NameObject(stream_filter)
        page = writer.add_blank_page(612, 792)
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): fonts})
        page[NameObject("/Contents")] = content
    if password:
        writer.encrypt(password)
    file = BytesIO()
    writer.write(file)
    return file.getvalue()


def ingest(client: TestClient, name: str, content: bytes) -> Response:
    return client.post("/api/ingest", files={"file": (name, content)}, headers=ORIGIN)


def query(client: TestClient, question: str, k: int = 4) -> Response:
    return client.post("/api/query", json={"question": question, "k": k}, headers=ORIGIN)


def count_chunks(client: TestClient) -> int:
    count: int = client.get("/api/health").json()["chunks"]
    return count


def test_answers_from_the_closest_page_and_names_it(client: TestClient) -> None:
    ingest(client, "office.txt", b"The office opens at nine.")
    manual = make_pdf("Charge the battery before use.", "The warranty of the drill is two years.")
    response = ingest(client, "drill.pdf", manual)
    assert response.json() == {"message": "Successfully ingested drill.pdf", "chunks_created": 2}

    result = query(client, "How long is the warranty of the drill?", k=1).json()

    # The fake model answers with its prompt
    assert "two years" in result["answer"]
    assert "battery" not in result["answer"]
    assert result["sources"] == ["drill.pdf (page 2)"]


def test_names_a_source_once(client: TestClient) -> None:
    rules = "\n\n".join(f"Rule {number}. " + "Wear a helmet. " * 50 for number in range(3))
    assert ingest(client, "../rules.txt", rules.encode()).json()["chunks_created"] == 3
    assert query(client, "Which rule is about the helmet?").json()["sources"] == ["rules.txt"]


def test_a_file_with_the_same_name_replaces_the_earlier_one(
    make_app: Callable[..., FastAPI],
) -> None:
    client = TestClient(make_app(CHUNK_SIZE=100, CHUNK_OVERLAP=0))
    ingest(client, "office.txt", b"The office opens at nine.")
    # ChromaDB takes at most 5461 chunks at once
    assert ingest(client, "prices.txt", b"old price " * 60_000).json()["chunks_created"] > 5461

    ingest(client, "prices.txt", b"The new price is 20 baht.")

    assert count_chunks(client) == 2
    answer = query(client, "What is the price?").json()["answer"]
    assert "20 baht" in answer
    assert "old price" not in answer


def test_keeps_the_documents_of_each_embedding_model_apart(
    make_app: Callable[..., FastAPI],
) -> None:
    ingest(TestClient(make_app()), "office.txt", b"The office opens at nine.")
    assert count_chunks(TestClient(make_app())) == 1
    assert count_chunks(TestClient(make_app(EMBEDDING_MODEL="text-embedding-3-large"))) == 0


def test_does_not_ask_the_model_without_documents(client: TestClient) -> None:
    assert query(client, "Why?").json() == {"answer": NO_ANSWER, "sources": []}


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("notes.exe", b"text", "Only .pdf and .txt files are supported."),
        ("latin.txt", "café".encode("latin-1"), "The text file is not encoded as UTF-8."),
        ("spaces.txt", b" \n ", "The file contains no text. A scanned PDF needs OCR first."),
        ("scan.pdf", make_pdf(""), "The file contains no text. A scanned PDF needs OCR first."),
        ("cut.pdf", make_pdf("text")[:99], "The PDF is damaged and cannot be read."),
        (
            "filter.pdf",
            make_pdf("text", stream_filter="/Unknown"),
            "The PDF is damaged and cannot be read.",
        ),
        ("locked.pdf", make_pdf("text", password="x"), "The PDF is protected with a password."),
    ],
)
def test_explains_why_a_file_cannot_be_used(
    client: TestClient, name: str, content: bytes, message: str
) -> None:
    response = ingest(client, name, content)
    assert (response.status_code, response.json()) == (400, {"detail": message})
    assert count_chunks(client) == 0


def test_refuses_a_file_that_is_too_large(make_app: Callable[..., FastAPI]) -> None:
    client = TestClient(make_app(MAX_UPLOAD_BYTES=1024))
    assert ingest(client, "fits.txt", b"x" * 1024).status_code == 200
    assert ingest(client, "large.txt", b"x" * 1025).status_code == 413


@pytest.mark.parametrize(("question", "k"), [("  ", 4), ("x" * 2001, 4), ("Why?", 0), ("Why?", 21)])
def test_refuses_an_invalid_query(client: TestClient, question: str, k: int) -> None:
    assert query(client, question, k).status_code == 422


def test_health_answers_during_an_ingest(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    embedding, answered = threading.Event(), threading.Event()
    embed = fake_openai.embed

    def wait_and_embed(tokens: list[int]) -> list[float]:
        embedding.set()
        assert answered.wait(timeout=3), "The API did not answer during the ingest"
        return embed(tokens)

    monkeypatch.setattr(fake_openai, "embed", wait_and_embed)
    with client, ThreadPoolExecutor() as pool:
        response = pool.submit(ingest, client, "office.txt", b"The office opens at nine.")
        assert embedding.wait(timeout=30)
        assert count_chunks(client) == 0
        answered.set()
        assert response.result().status_code == 200


def test_limits_the_posts_of_each_client(
    make_app: Callable[..., FastAPI], monkeypatch: pytest.MonkeyPatch
) -> None:
    app = make_app(RATE_LIMIT_PER_MINUTE=2)
    client = TestClient(app)
    assert query(client, "Why?").status_code == 200
    assert query(client, "Why?").status_code == 200

    client.headers["X-Forwarded-For"] = "203.0.113.7"
    response = query(client, "Why?")
    assert response.status_code == 429
    assert 0 < int(response.headers["Retry-After"]) <= 60
    assert response.headers["Access-Control-Allow-Origin"] == "*"

    assert client.get("/api/health").status_code == 200
    assert query(TestClient(app, client=("203.0.113.8", 50000)), "Why?").status_code == 200

    monkeypatch.setattr(rate_limiter, "WINDOW_SECONDS", 0)
    assert query(client, "Why?").status_code == 200


def test_hides_the_details_of_an_openai_error(
    make_app: Callable[..., FastAPI], caplog: pytest.LogCaptureFixture
) -> None:
    response = ingest(TestClient(make_app(OPENAI_API_KEY="wrong-key")), "office.txt", b"text")
    assert response.status_code == 502
    assert response.json() == {"detail": "The request to OpenAI failed."}
    assert "Incorrect API key" in caplog.text


def test_hides_the_details_of_an_unexpected_error(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(*args: object) -> None:
        raise RuntimeError("Cannot write to /app/chroma_db")

    monkeypatch.setattr(VectorStoreService, "replace_document", fail)
    response = ingest(client, "office.txt", b"text")
    assert (response.status_code, response.json()) == (500, {"detail": "Internal server error"})
    assert response.headers["Access-Control-Allow-Origin"] == "*"
    assert "Cannot write to /app/chroma_db" in caplog.text


def test_logs_each_request_as_json(client: TestClient, caplog: pytest.LogCaptureFixture) -> None:
    client.get("/api/health")
    entry = json.loads(caplog.messages[-1])
    assert entry.pop("duration_ms") > 0
    assert entry == {"method": "GET", "path": "/api/health", "status": 200, "client": "testclient"}


@pytest.mark.parametrize("settings", [{"OPENAI_API_KEY": ""}, {"CHUNK_OVERLAP": 1000}])
def test_refuses_to_start_with_wrong_settings(
    make_app: Callable[..., FastAPI], settings: dict[str, object]
) -> None:
    with pytest.raises(ValidationError):
        make_app(**settings)
