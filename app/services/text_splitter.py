from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings


def split_documents(documents: list[Document], settings: Settings) -> list[Document]:
    """
    Split documents into overlapping chunks that keep the metadata of their document.

    Prefers to split between paragraphs, then lines, sentences and words. Text that is only
    whitespace gives no chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)
