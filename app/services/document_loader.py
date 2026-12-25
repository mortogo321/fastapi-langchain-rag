import logging
from io import BytesIO

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError

logger = logging.getLogger(__name__)


def load_document(name: str, content: bytes) -> list[Document]:
    """
    Read a PDF, which gives one document per page, or a UTF-8 text file.

    Raises:
        ValueError: If the file cannot be read. The message is meant for the user.
    """
    if name.lower().endswith(".pdf"):
        return _load_pdf(name, content)
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("The text file is not encoded as UTF-8.") from error
    return [Document(text, metadata={"source": name, "source_detail": name})]


def _load_pdf(name: str, content: bytes) -> list[Document]:
    try:
        pages = [page.extract_text() for page in PdfReader(BytesIO(content)).pages]
    except FileNotDecryptedError as error:
        raise ValueError("The PDF is protected with a password.") from error
    except Exception as error:
        # Not only PyPdfError: a damaged file can also cause a NotImplementedError, for example
        logger.warning("Cannot read %s: %r", name, error)
        raise ValueError("The PDF is damaged and cannot be read.") from error
    return [
        Document(text, metadata={"source": name, "source_detail": f"{name} (page {number})"})
        for number, text in enumerate(pages, start=1)
    ]
