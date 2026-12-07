"""PDF validation, layout-aware markdown extraction, link extraction, and normalization."""

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
import statistics
import unicodedata

import pymupdf
import pymupdf4llm

from proofr.config import MAX_CV_BYTES

_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\xa0": " ",
    "\u200b": "",
}


@dataclass
class ParsedDocument:
    doc_id: str
    file_name: str
    sha256: str
    text: str
    links: list[str] = field(default_factory=list)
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
    """Clean ligatures, hyphenated wraps, bullet symbols, and page footers."""
    text = unicodedata.normalize("NFC", raw_text).replace("\x00", "")
    for src, dst in _LIGATURES.items():
        text = text.replace(src, dst)

    # Rejoin soft-hyphenated words wrapped across lines
    text = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", text)
    # Normalize decorative bullets at line start
    text = re.sub(r"(?m)^[ \t]*[▪◦▸▹●‣⁃∙]+[ \t]*", "- ", text)
    # Strip standalone "Page X of Y" or numeric footer lines
    text = re.sub(r"(?im)^[ \t]*(?:page\s+\d+(?:\s+of\s+\d+)?|-\s*\d+\s*-)[ \t]*$", "", text)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def _dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        norm = item.strip().rstrip(".,);")
        if not norm:
            continue
        key = norm.lower()
        if key not in seen:
            seen.add(key)
            out.append(norm)
    return out


def extract_pdf_links(file_path: Path, text: str = "") -> list[str]:
    """Extract embedded URI link annotations and inline URLs from a PDF."""
    links: list[str] = []
    try:
        doc = pymupdf.open(str(file_path))
        try:
            for page in doc:
                for link in page.get_links():
                    uri = str(link.get("uri") or "").strip()
                    if uri.startswith(("http://", "https://", "mailto:")):
                        if uri.startswith("mailto:"):
                            continue
                        links.append(uri)
        finally:
            doc.close()
    except Exception:
        pass

    if text:
        for url in re.findall(r"https?://[^\s<>()\[\]]+", text):
            links.append(url)
        for domain_path in re.findall(
            r"\b(?:github\.com|linkedin\.com/in|x\.com|twitter\.com|huggingface\.co)/[A-Za-z0-9_.\-/]+",
            text,
            flags=re.I,
        ):
            links.append(f"https://{domain_path}")

    return _dedupe_keep_order(links)


def _extract_layout_markdown(file_path: Path) -> str:
    """Layout-aware pymupdf extractor handling bold/large headings and 2-column reading order."""
    doc = pymupdf.open(str(file_path))
    try:
        all_sizes: list[float] = []
        pages_blocks: list[tuple[float, list[tuple[float, float, float, float, list[tuple[str, float, bool]]]]]] = []

        for page in doc:
            page_width = float(page.rect.width or 600.0)
            page_dict = page.get_text("dict")
            parsed_blocks: list[tuple[float, float, float, float, list[tuple[str, float, bool]]]] = []

            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                bx0, by0, bx1, by1 = (float(v) for v in block.get("bbox", (0, 0, 0, 0)))
                lines_out: list[tuple[str, float, bool]] = []
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    line_text = "".join(str(s.get("text", "")) for s in spans).strip()
                    if not line_text:
                        continue
                    sizes = [float(s.get("size", 10.0)) for s in spans if str(s.get("text", "")).strip()]
                    avg_size = sum(sizes) / len(sizes) if sizes else 10.0
                    is_bold = any(
                        bool(int(s.get("flags", 0)) & 16) or "bold" in str(s.get("font", "")).lower()
                        for s in spans
                        if str(s.get("text", "")).strip()
                    )
                    all_sizes.append(avg_size)
                    lines_out.append((line_text, avg_size, is_bold))
                if lines_out:
                    parsed_blocks.append((bx0, by0, bx1, by1, lines_out))

            pages_blocks.append((page_width, parsed_blocks))

        body_size = statistics.median(all_sizes) if all_sizes else 10.5
        output_lines: list[str] = []

        for page_width, blocks in pages_blocks:
            if not blocks:
                continue

            midpoint = page_width * 0.48
            wide_top: list[tuple[float, float, float, float, list[tuple[str, float, bool]]]] = []
            left_col: list[tuple[float, float, float, float, list[tuple[str, float, bool]]]] = []
            right_col: list[tuple[float, float, float, float, list[tuple[str, float, bool]]]] = []

            non_wide = [b for b in blocks if (b[2] - b[0]) <= page_width * 0.62]
            has_left = any(b[2] <= page_width * 0.56 for b in non_wide)
            has_right = any(b[0] >= page_width * 0.42 for b in non_wide)
            is_two_col = len(non_wide) >= 4 and has_left and has_right

            if is_two_col:
                for b in blocks:
                    bx0, by0, bx1, _ = b[:4]
                    if (bx1 - bx0) > page_width * 0.62:
                        wide_top.append(b)
                    elif ((bx0 + bx1) / 2.0) < midpoint:
                        left_col.append(b)
                    else:
                        right_col.append(b)
                wide_top.sort(key=lambda b: (b[1], b[0]))
                left_col.sort(key=lambda b: (b[1], b[0]))
                right_col.sort(key=lambda b: (b[1], b[0]))
                ordered_blocks = [*wide_top, *left_col, *right_col]
            else:
                ordered_blocks = sorted(blocks, key=lambda b: (round(b[1], 1), b[0]))

            for _, _, _, _, block_lines in ordered_blocks:
                for line_text, avg_size, is_bold in block_lines:
                    is_short_header = (
                        len(line_text) <= 50
                        and not line_text.endswith(".")
                        and "," not in line_text
                        and (avg_size >= body_size * 1.15 or (is_bold and len(line_text.split()) <= 5))
                    )
                    if is_short_header and not line_text.startswith(("-", "•", "*")):
                        output_lines.append(f"## {line_text}")
                    else:
                        output_lines.append(line_text)
                output_lines.append("")

        return normalize_text("\n".join(output_lines))
    finally:
        doc.close()


def parse_pdf_to_markdown(file_path: str | Path) -> ParsedDocument:
    """Extract normalized markdown, embedded links, and deterministic 16-char doc_id."""
    path = Path(file_path)
    raw_bytes = validate_pdf_file(path)
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    doc_id = sha256[:16]

    warnings: list[str] = []
    markdown = pymupdf4llm.to_markdown(str(path))
    raw_text = markdown if isinstance(markdown, str) else str(markdown)
    cleaned = normalize_text(raw_text)

    has_md_headings = bool(re.search(r"^#{1,6}\s+", cleaned, re.M))
    if not cleaned or not has_md_headings:
        try:
            layout_text = _extract_layout_markdown(path)
        except Exception:
            layout_text = ""

        if layout_text and (
            not cleaned
            or re.search(r"^#{1,6}\s+", layout_text, re.M)
            or len(layout_text) > len(cleaned) * 1.05
        ):
            cleaned = layout_text

    if not cleaned:
        warnings.append("extracted_text_is_empty")

    links = extract_pdf_links(path, cleaned)

    return ParsedDocument(
        doc_id=doc_id,
        file_name=path.name,
        sha256=sha256,
        text=cleaned,
        links=links,
        warnings=warnings,
    )
