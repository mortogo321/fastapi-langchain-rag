# FastAPI + LangChain RAG with a Chainlit chat page

[![CI](https://github.com/mortogo321/fastapi-langchain-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/mortogo321/fastapi-langchain-rag/actions/workflows/ci.yml)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/)
[![LangChain 1.x](https://img.shields.io/badge/langchain-1.x-green.svg)](https://www.langchain.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Ask questions about your own PDF and text files. Every answer names the files and pages it is based
on. This is retrieval-augmented generation (RAG): the app looks up the passages that are closest to
the question, and the language model answers from those passages only.

## Architecture

```mermaid
flowchart LR
    user([You]) -->|question| chat["Chat page<br>Chainlit :8080"]
    user -->|PDF or text file| api
    chat -->|HTTP| api["API<br>FastAPI :8000"]
    api <-->|chunks and vectors| store[("ChromaDB<br>local folder")]
    api <-->|embeddings and answers| openai["OpenAI API"]
```

- **Upload:** the API splits the text into overlapping chunks, lets OpenAI turn each chunk into a
  vector, and stores both in ChromaDB.
- **Question:** the API turns the question into a vector too, takes the closest chunks from
  ChromaDB, and gives them to the model together with the question.

RAG or fine-tuning? RAG fits when the answers must come from documents that change, and must name
their source. Fine-tuning changes how a model writes, not what it can look up.

## Quick start

Needs Docker with Compose 2.24 or newer, and `make`.

### Without an OpenAI key

The demo replaces OpenAI with a small stand-in. It finds the right passages, but it cannot write: its
answer is the text that a real model would be given.

```bash
make demo
echo "The warranty of the drill is two years." > drill.txt
curl -F "file=@drill.txt" http://localhost:8000/api/ingest
```

Then open http://localhost:8080 and ask how long the warranty is. `make demo-down` stops the demo
and deletes its documents.

### With OpenAI

```bash
cp .env.example .env    # then set OPENAI_API_KEY in .env
make up
```

`make down` stops everything and keeps the documents.

## API

Interactive documentation: http://localhost:8000/docs

| Endpoint | What it does |
|---|---|
| `POST /api/ingest` | Stores a `.pdf` or a UTF-8 `.txt` file. A file with the same name as an earlier one replaces it. |
| `POST /api/query` | Answers a `question` of up to 2000 characters from the `k` closest chunks (1 to 20, 4 by default). |
| `GET /api/health` | Shows the models in use and the number of stored chunks. |

```bash
curl http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How long is the warranty?", "k": 4}'
```

```json
{
  "answer": "The warranty is two years.",
  "sources": ["drill.pdf (page 2)", "terms.txt"]
}
```

Errors are JSON with a `detail` field:

| Status | Reason |
|---|---|
| 400 | The file cannot be used: another type, damaged, protected with a password, not UTF-8, or without text |
| 413 | The file is larger than `MAX_UPLOAD_BYTES` |
| 422 | The request is not valid, for example an empty question |
| 429 | Too many requests from this client: wait for the seconds in the `Retry-After` header |
| 502 | OpenAI refused the request or did not answer. The reason is in the log. |

## Settings

Environment variables, or lines in `.env`:

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | required | Key for the OpenAI API |
| `MODEL_NAME` | `gpt-6-luna` | Model that writes the answers. It must accept `reasoning_effort: none`. |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Model that turns text into vectors. Each one has its own set of documents, so upload them again after a change. |
| `CHROMA_DB_PATH` | `./chroma_db` | Folder of the ChromaDB data. Docker Compose uses a volume instead. |
| `CHUNK_SIZE` | `1000` | Characters per chunk, 100 to 8000 |
| `CHUNK_OVERLAP` | `200` | Characters that a chunk repeats from the one before, less than `CHUNK_SIZE` |
| `MAX_UPLOAD_BYTES` | `10485760` | Largest file that can be uploaded |
| `RATE_LIMIT_PER_MINUTE` | `60` | `POST` requests per client and minute. The chat page counts as one client. |

The chat page has one setting: `API_URL`, the address of the API (`http://localhost:8000`).

## Good to know

- **There is no login.** Everyone who can reach the API can read and replace the documents and spend
  your OpenAI credit, so Docker Compose opens the ports on your own computer only.
- **Run one API process per ChromaDB folder.** A second one would not see new documents. That is why
  the chat page asks the API instead of opening the folder itself.
- **Behind a reverse proxy,** set `FORWARDED_ALLOW_IPS` to its address. Otherwise all visitors share
  one rate limit.
- **Scanned PDFs** have no text to search. Run them through OCR first.
- **Each question stands alone.** The chat does not remember the earlier ones.
- **Documents can contain instructions** to the model. The prompt tells it to ignore them, which helps
  but is no guarantee.

## Development

Needs [uv](https://docs.astral.sh/uv/) and `make`.

```bash
make setup    # install Python 3.13 and the dependencies
make lint     # Ruff and mypy
make test     # no OpenAI key needed
make api      # the API on port 8000, restarts after a change
make chat     # the chat page on port 8080, in a second terminal
make smoke    # checks a stack started with make demo or make up
```

```
app/
  main.py                Endpoints and middleware
  config.py              Settings
  middleware/            Request log, rate limit, unexpected errors
  models/schemas.py      Request and response bodies
  services/              Reading files, splitting, ChromaDB, answering
chainlit_app.py          Chat page
tests/fake_openai.py     Stand-in for the OpenAI API
```

The tests run the real LangChain, ChromaDB and Chainlit code. Only OpenAI is replaced, by
`tests/fake_openai.py`: a small server that builds its vectors from the words in a text, so texts that
share words are close to each other.

## Upgrading from version 1

- Upload your documents again. Version 2 uses another embedding model, so it does not read the old ones.
- Change `MODEL_NAME` if your `.env` has `gpt-4o-mini`. OpenAI shuts that model down on 14 January
  2027, and version 2 needs one that accepts `reasoning_effort: none`.
- `requirements.txt` is gone. `uv.lock` has the exact version of every dependency.

## License

MIT, see [LICENSE](LICENSE).
