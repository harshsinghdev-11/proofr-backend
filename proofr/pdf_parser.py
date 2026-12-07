"""PDF validation, markdown extraction via pymupdf4llm, and text normalization."""

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
import unicodedata

import pymupdf4llm

from proofr.config import MAX_CV_BYTES


@dataclass
class ParsedDocument:
    doc_id: str
    file_name: str
    sha256: str
    text: str
    warnings: list[str] = field(default_factory=list)


def validate_pdf_file(file_path: Path) -> bytes:
    """Validate that the uploaded path is a non-empty PDF within size limits."""
    path = Path(file_path)
    if not path.is_file():
        raise ValueError("Uploaded PDF file was not found.")
    if path.suffix.lower() != ".pdf":
        raise ValueError("Invalid file type: please upload a .pdf file.")

    raw_bytes = path.read_bytes()
    if not raw_bytes:
        raise ValueError("Uploaded PDF file is empty.")
    if len(raw_bytes) > MAX_CV_BYTES:
        raise ValueError("Uploaded PDF exceeds the 10 MB size limit.")
    if raw_bytes[:4] != b"%PDF":
        raise ValueError("Invalid PDF header: file is not a valid PDF document.")
    return raw_bytes


def normalize_text(raw_text: str) -> str:
    """Clean extracted markdown text."""
    text = unicodedata.normalize("NFC", raw_text)
    text = text.replace("\x00", "")
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def parse_pdf_to_markdown(file_path: str | Path) -> ParsedDocument:
    """Extract normalized markdown and a deterministic 16-char doc_id from a PDF."""
    path = Path(file_path)
    raw_bytes = validate_pdf_file(path)
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    doc_id = sha256[:16]

    warnings: list[str] = []
    markdown = pymupdf4llm.to_markdown(str(path))
    raw_text = markdown if isinstance(markdown, str) else str(markdown)
    cleaned = normalize_text(raw_text)
    if not cleaned:
        warnings.append("extracted_text_is_empty")

    return ParsedDocument(
        doc_id=doc_id,
        file_name=path.name,
        sha256=sha256,
        text=cleaned,
        warnings=warnings,
    )
