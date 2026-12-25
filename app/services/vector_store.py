import re
from itertools import batched

from chromadb import PersistentClient
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from app.config import Settings

# Keeps the memory use low for large documents. ChromaDB takes at most 5461 chunks at once.
BATCH_SIZE = 500


class VectorStoreService:
    """
    Stores document chunks with their embeddings in a local ChromaDB folder.

    Only one process may use the folder: another one would not see the new documents.
    """

    def __init__(self, settings: Settings) -> None:
        # The vectors of two models cannot be compared, so each model has its own collection
        collection = re.sub(r"[^a-zA-Z0-9._-]", "-", f"documents-{settings.EMBEDDING_MODEL}")
        self._store = Chroma(
            client=PersistentClient(settings.CHROMA_DB_PATH),
            collection_name=collection,
            embedding_function=OpenAIEmbeddings(
                model=settings.EMBEDDING_MODEL, openai_api_key=settings.OPENAI_API_KEY
            ),
        )

    def replace_document(self, source: str, chunks: list[Document]) -> None:
        """Store the chunks of a document in place of those of an earlier file with this name."""
        for number, chunk in enumerate(chunks):
            chunk.id = f"{source}#{number}"
            chunk.metadata["chunk"] = number
        for batch in batched(chunks, BATCH_SIZE, strict=False):
            self._store.add_documents(list(batch))
        # The earlier file may have had more chunks
        self._store.delete(
            where={"$and": [{"source": source}, {"chunk": {"$gte": len(chunks)}}]},
        )

    async def search(self, question: str, k: int) -> list[Document]:
        """Return the k chunks that are closest to the question."""
        return await self._store.asimilarity_search(question, k=k)

    def count(self) -> int:
        """Return the number of stored chunks."""
        return self._store._collection.count()
