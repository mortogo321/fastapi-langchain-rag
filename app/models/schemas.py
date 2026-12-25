from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints


class QueryRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ] = Field(description="The question to answer from the ingested documents.")
    k: int = Field(default=4, ge=1, le=20, description="Number of document chunks to retrieve.")


class QueryResponse(BaseModel):
    answer: str
    sources: list[str] = Field(description="The files and pages that the answer is based on.")


class IngestResponse(BaseModel):
    message: str
    chunks_created: int


class HealthResponse(BaseModel):
    status: str
    model: str
    embedding_model: str
    chunks: int = Field(description="Number of document chunks in the vector store.")
