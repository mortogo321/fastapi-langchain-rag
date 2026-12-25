FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

FROM python:3.13-slim AS build
WORKDIR /app
COPY --from=uv /uv /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_CACHE=1
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev
# The vocabulary that turns text into tokens. Without it, the first request has to download it.
RUN TIKTOKEN_CACHE_DIR=/app/tiktoken .venv/bin/python -c \
    "import tiktoken; tiktoken.encoding_for_model('text-embedding-3-small')"

FROM python:3.13-slim
WORKDIR /app
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 TIKTOKEN_CACHE_DIR=/app/tiktoken
# Chainlit writes its configuration to /app
RUN useradd --create-home app && install -d -o app -g app /app /app/chroma_db
COPY --from=build /app/.venv .venv
COPY --from=build /app/tiktoken tiktoken
COPY app app
COPY chainlit_app.py chainlit.md ./
USER app
EXPOSE 8000
HEALTHCHECK --start-period=60s --start-interval=2s CMD ["python", "-c", \
    "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"]
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--no-access-log"]
