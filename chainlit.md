# RAG Knowledge Assistant

This chat answers questions from the documents that were uploaded to the API, and names the files and pages it used.

1. Upload a PDF or a text file: `curl -F "file=@manual.pdf" http://localhost:8000/api/ingest`
2. Ask a question about it.

Each question is answered on its own, without the earlier ones. If an answer is missing, try the words that the document uses.
