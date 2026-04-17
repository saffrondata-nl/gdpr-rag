import re
import unicodedata
from collections.abc import Iterator

import fitz  # PyMuPDF
from langchain_core.documents import Document


def preprocess_text(text: str) -> str:
    # 1. Normalize Unicode
    text = unicodedata.normalize("NFKC", text)

    # 2. Remove zero-width chars
    text = re.sub(r"[\u200b\u200c\u200d]", "", text)

    # 3. Fix Hyphenation (join broken words at line breaks)
    text = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", text)

    # 4. Ensure spaces after punctuation (e.g., "word.word" -> "word. word")
    text = re.sub(r"([.!?])\s*(\w)", r"\1 \2", text)

    # 5. Only fix "merged" words that look like CamelCase or broken words
    # Pattern: lowercase letter + space + Uppercase letter (e.g., "data Subject")
    text = re.sub(r"([a-z])\s+([A-Z])", r"\1\2", text)

    # 6. Normalize multiple spaces to single space
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def stream_loader(pdf_path: str) -> Iterator[Document]:
    """
    Apply cleaning function to PDF pages without loading entire doc into memory
    """
    doc = fitz.open(pdf_path)

    try:
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()

            cleaned_text = preprocess_text(text)

            yield Document(
                page_content=cleaned_text, metadata={"source": pdf_path, "page": page_num + 1}
            )

    finally:
        doc.close()
