import logging
import os

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from openai import OpenAIError

from app.config import Settings
from app.middleware.error_handler import ErrorHandlerMiddleware
from app.middleware.rate_limiter import RateLimiterMiddleware
from app.middleware.request_logger import RequestLoggerMiddleware
from app.models.schemas import HealthResponse, IngestResponse, QueryRequest, QueryResponse
from app.services.document_loader import load_document
from app.services.rag_chain import RAGService
from app.services.text_splitter import split_documents
from app.services.vector_store import VectorStoreService

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    # Uvicorn sets up only its own loggers
    logging.basicConfig(format="%(message)s")
    logging.getLogger("app").setLevel(logging.INFO)

    settings = settings or Settings()
    vector_store = VectorStoreService(settings)
    rag = RAGService(settings, vector_store)

    app = FastAPI(
        title="RAG Pipeline API",
        description="Answers questions from your documents with LangChain, ChromaDB and OpenAI.",
        version="2.0.0",
    )

    # The last one added runs first, so every response is logged and has the CORS headers
    app.add_middleware(ErrorHandlerMiddleware)
    app.add_middleware(RateLimiterMiddleware, requests_per_minute=settings.RATE_LIMIT_PER_MINUTE)
    app.add_middleware(RequestLoggerMiddleware)
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"]
    )

    @app.exception_handler(OpenAIError)
    async def openai_error(request: Request, error: OpenAIError) -> JSONResponse:
        logger.error("OpenAI request failed on %s: %s", request.url.path, error)
        return JSONResponse({"detail": "The request to OpenAI failed."}, status_code=502)

    # Endpoints with blocking calls are not async, so that FastAPI runs them in a thread

    @app.get("/api/health")
    def health_check() -> HealthResponse:
        """Report the models in use and the number of stored chunks."""
        return HealthResponse(
            status="healthy",
            model=settings.MODEL_NAME,
            embedding_model=settings.EMBEDDING_MODEL,
            chunks=vector_store.count(),
        )

    @app.post("/api/ingest")
    def ingest_document(file: UploadFile) -> IngestResponse:
        """
        Store a PDF or a UTF-8 text file.

        A file with the same name as an earlier one replaces it.
        """
        name = os.path.basename(file.filename or "")
        if not name.lower().endswith((".pdf", ".txt")):
            raise HTTPException(400, "Only .pdf and .txt files are supported.")
        if (file.size or 0) > settings.MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"The file is larger than {settings.MAX_UPLOAD_BYTES} bytes.")

        try:
            documents = load_document(name, file.file.read())
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        chunks = split_documents(documents, settings)
        if not chunks:
            raise HTTPException(400, "The file contains no text. A scanned PDF needs OCR first.")

        vector_store.replace_document(name, chunks)
        return IngestResponse(
            message=f"Successfully ingested {name}",
            chunks_created=len(chunks),
        )

    @app.post("/api/query")
    async def query_documents(request: QueryRequest) -> QueryResponse:
        """Answer a question from the stored documents and name the sources."""
        return await rag.query(request.question, request.k)

    return app
