"""Format-specific document parsers for Markdown, HTML, DOCX, and PDF.

Each parser converts a source file into an ordered list of DocumentSection
objects preserving heading hierarchy and page numbers (where applicable).
"""

from __future__ import annotations

import re
from pathlib import Path

from src.models import DocumentSection

# Supported file extensions mapped to canonical doc_type labels.
EXTENSION_TO_DOC_TYPE: dict[str, str] = {
    ".md": "markdown",
    ".html": "html",
    ".htm": "html",
    ".docx": "docx",
    ".pdf": "pdf",
}

SUPPORTED_EXTENSIONS: set[str] = set(EXTENSION_TO_DOC_TYPE.keys())

# Matches ATX-style Markdown headings (# through ######), stripping optional closing #'s.
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")

# Matches opening or closing fenced code block markers (``` or ~~~).
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")

# Simple heuristic for heading lines in PDFs (e.g., "1. Overview", "2.1 Escalation SLA").
PDF_NUMBERED_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\.\s+([A-Z][^\n]{2,90})$")


def read_utf8_text(file_path: Path) -> str:
    """Read a UTF-8 text file (stripping BOM if present) and normalize line endings."""
    raw_text = file_path.read_text(encoding="utf-8-sig")
    return raw_text.replace("\r\n", "\n").replace("\r", "\n")


def update_fence_state(
    line: str,
    active_fence: tuple[str, int] | None,
) -> tuple[str, int] | None:
    """Track whether we are currently inside a fenced code block.

    Prevents '# comments' inside bash/python code blocks from being treated as headings.
    """
    match = FENCE_RE.match(line)
    if not match:
        return active_fence

    marker = match.group(1)
    rest = match.group(2).strip()
    fence_char = marker[0]
    fence_len = len(marker)

    if active_fence is None:
        return (fence_char, fence_len)

    active_char, active_len = active_fence
    if fence_char == active_char and fence_len >= active_len and rest == "":
        return None
    return active_fence


def parse_markdown_text(text: str) -> list[DocumentSection]:
    """Parse Markdown text into sections with breadcrumb heading hierarchy."""
    if not text.strip():
        return []

    sections: list[DocumentSection] = []
    heading_stack: list[tuple[int, str]] = []
    current_heading_line: str | None = None
    body_lines: list[str] = []
    active_fence: tuple[str, int] | None = None

    def current_section_title() -> str:
        if not heading_stack:
            return "Document Preamble"
        return " > ".join(title for _, title in heading_stack)

    def flush_section() -> None:
        body_text = "\n".join(body_lines).strip()
        if not body_text:
            return
        content = f"{current_heading_line}\n\n{body_text}" if current_heading_line else body_text
        sections.append(
            DocumentSection(
                section_title=current_section_title(),
                content=content,
                page_number=None,
            )
        )

    for line in text.split("\n"):
        if active_fence is not None:
            body_lines.append(line)
            active_fence = update_fence_state(line, active_fence)
            continue

        if FENCE_RE.match(line):
            body_lines.append(line)
            active_fence = update_fence_state(line, active_fence)
            continue

        heading_match = HEADING_RE.match(line)
        if heading_match:
            flush_section()
            body_lines = []

            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_heading_line = line.strip()
        else:
            body_lines.append(line)

    flush_section()
    return sections


def _table_to_markdown(rows: list[list[str]]) -> str:
    """Render extracted table rows as readable Markdown table syntax."""
    cleaned_rows = [[cell.replace("\n", " ").strip() for cell in row] for row in rows]
    cleaned_rows = [row for row in cleaned_rows if any(row)]
    if not cleaned_rows:
        return ""

    col_count = max(len(row) for row in cleaned_rows)
    padded = [row + [""] * (col_count - len(row)) for row in cleaned_rows]
    lines = ["| " + " | ".join(padded[0]) + " |"]
    lines.append("| " + " | ".join(["---"] * col_count) + " |")
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def parse_html_file(file_path: Path) -> list[DocumentSection]:
    """Parse an HTML file into structured sections using BeautifulSoup."""
    from bs4 import BeautifulSoup, Tag

    raw_html = read_utf8_text(file_path)
    if not raw_html.strip():
        return []

    soup = BeautifulSoup(raw_html, "html.parser")
    # Remove non-content elements so scripts/styles/nav do not pollute retrieval.
    for noise_tag in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
        noise_tag.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    doc_title = soup.title.get_text(" ", strip=True) if soup.title else ""

    sections: list[DocumentSection] = []
    heading_stack: list[tuple[int, str]] = []
    current_heading_line: str | None = None
    body_blocks: list[str] = []

    def current_section_title() -> str:
        if heading_stack:
            return " > ".join(title for _, title in heading_stack)
        return doc_title or "Document Preamble"

    def flush_section() -> None:
        body_text = "\n\n".join(block for block in body_blocks if block.strip()).strip()
        if not body_text:
            return
        content = f"{current_heading_line}\n\n{body_text}" if current_heading_line else body_text
        sections.append(
            DocumentSection(
                section_title=current_section_title(),
                content=content,
                page_number=None,
            )
        )

    def handle_element(el: Tag) -> None:
        nonlocal current_heading_line, body_blocks
        name = (el.name or "").lower()

        if name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            title = el.get_text(" ", strip=True)
            if not title:
                return
            flush_section()
            body_blocks = []
            level = int(name[1])
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            current_heading_line = f"{'#' * level} {title}"
            return

        if name == "p":
            text = el.get_text(" ", strip=True)
            if text:
                body_blocks.append(text)
            return

        if name in {"ul", "ol"}:
            items: list[str] = []
            for idx, li in enumerate(el.find_all("li", recursive=False), start=1):
                item_text = li.get_text(" ", strip=True)
                if item_text:
                    prefix = f"{idx}." if name == "ol" else "-"
                    items.append(f"{prefix} {item_text}")
            if items:
                body_blocks.append("\n".join(items))
            return

        if name == "table":
            rows = [
                [cell.get_text(" ", strip=True) for cell in tr.find_all(["th", "td"])]
                for tr in el.find_all("tr")
            ]
            table_md = _table_to_markdown(rows)
            if table_md:
                body_blocks.append(table_md)
            return

        if name == "pre":
            code = el.get_text("\n").rstrip()
            if code:
                body_blocks.append(f"```\n{code}\n```")
            return

        if name == "blockquote":
            text = el.get_text(" ", strip=True)
            if text:
                body_blocks.append(f"> {text}")
            return

        # Recurse through structural containers (div, section, article, main).
        if name in {"div", "section", "article", "main", "header", "body"}:
            for child in el.children:
                if isinstance(child, Tag):
                    handle_element(child)

    for child in root.children:
        if isinstance(child, Tag):
            handle_element(child)

    flush_section()

    # Fallback if HTML contained raw text outside recognized semantic tags.
    if not sections:
        fallback_text = root.get_text("\n", strip=True)
        if fallback_text:
            sections.append(
                DocumentSection(
                    section_title=doc_title or file_path.stem,
                    content=fallback_text,
                    page_number=None,
                )
            )

    return sections


def _docx_heading_level(style_name: str) -> int | None:
    """Map Word paragraph style names ('Title', 'Heading 1'..'Heading 6') to levels."""
    normalized = (style_name or "").strip().lower()
    if normalized == "title":
        return 1
    match = re.match(r"heading\s+([1-6])", normalized)
    if match:
        return int(match.group(1))
    return None


def _iter_docx_blocks(document):
    """Yield Word paragraphs and tables in exact document body order."""
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield ("paragraph", Paragraph(child, document))
        elif isinstance(child, CT_Tbl):
            yield ("table", Table(child, document))


def parse_docx_file(file_path: Path) -> list[DocumentSection]:
    """Parse a DOCX file into structured sections preserving headings, lists, and tables."""
    from docx import Document

    document = Document(str(file_path))
    sections: list[DocumentSection] = []
    heading_stack: list[tuple[int, str]] = []
    current_heading_line: str | None = None
    body_blocks: list[str] = []

    def current_section_title() -> str:
        if not heading_stack:
            return "Document Preamble"
        return " > ".join(title for _, title in heading_stack)

    def flush_section() -> None:
        body_text = "\n\n".join(b for b in body_blocks if b.strip()).strip()
        if not body_text:
            return
        content = f"{current_heading_line}\n\n{body_text}" if current_heading_line else body_text
        sections.append(
            DocumentSection(
                section_title=current_section_title(),
                content=content,
                page_number=None,  # DOCX has dynamic layout pagination, not fixed page numbers
            )
        )

    for block_type, block in _iter_docx_blocks(document):
        if block_type == "paragraph":
            text = block.text.strip()
            if not text:
                continue

            style_name = block.style.name if block.style else ""
            level = _docx_heading_level(style_name)
            if level is not None:
                flush_section()
                body_blocks = []
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, text))
                current_heading_line = f"{'#' * level} {text}"
                continue

            if "list" in (style_name or "").lower():
                prefix = "1." if "number" in style_name.lower() else "-"
                body_blocks.append(f"{prefix} {text}")
            else:
                body_blocks.append(text)

        elif block_type == "table":
            rows = [[cell.text.strip() for cell in row.cells] for row in block.rows]
            table_md = _table_to_markdown(rows)
            if table_md:
                body_blocks.append(table_md)

    flush_section()
    return sections


def _looks_like_pdf_heading(line: str) -> tuple[int, str] | None:
    """Detect common section heading lines in extracted PDF text."""
    stripped = line.strip()
    if not stripped or len(stripped) > 100:
        return None
    if stripped.endswith((".", ",", ";", ":")):
        return None

    numbered = PDF_NUMBERED_HEADING_RE.match(stripped)
    if numbered:
        depth = numbered.group(1).count(".") + 2
        return (min(depth, 6), stripped)

    # Short ALL-CAPS heading line (at least 4 letters)
    letters = [c for c in stripped if c.isalpha()]
    if len(letters) >= 4 and stripped.isupper() and len(stripped.split()) <= 8:
        return (1, stripped.title())

    return None


def _join_pdf_body_lines(lines: list[str]) -> str:
    """Rejoin soft-wrapped PDF prose lines while keeping bullet items separate."""
    paragraphs: list[str] = []
    current_parts: list[str] = []

    def flush() -> None:
        if current_parts:
            paragraphs.append(" ".join(current_parts).strip())
            current_parts.clear()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        is_list_item = bool(re.match(r"^(?:[-*•]|\d+[.)])\s+", stripped))
        if is_list_item:
            flush()
            current_parts.append(stripped)
        elif stripped.endswith(":"):
            current_parts.append(stripped)
            flush()
        else:
            current_parts.append(stripped)

    flush()
    return "\n".join(paragraphs).strip()


def parse_pdf_file(file_path: Path) -> list[DocumentSection]:
    """Parse a PDF page-by-page using pypdf, preserving page_number and inferred headings."""
    from pypdf import PdfReader

    reader = PdfReader(str(file_path))
    sections: list[DocumentSection] = []
    heading_stack: list[tuple[int, str]] = []

    for page_num, page in enumerate(reader.pages, start=1):
        raw_page_text = (page.extract_text() or "").replace("\r\n", "\n").replace("\r", "\n")
        if not raw_page_text.strip():
            continue

        body_lines: list[str] = []
        current_heading_line: str | None = None

        def current_section_title() -> str:
            if heading_stack:
                return " > ".join(title for _, title in heading_stack)
            return f"Page {page_num}"

        def flush_page_section() -> None:
            body_text = _join_pdf_body_lines(body_lines)
            if not body_text:
                return
            content = (
                f"{current_heading_line}\n\n{body_text}"
                if current_heading_line
                else body_text
            )
            sections.append(
                DocumentSection(
                    section_title=current_section_title(),
                    content=content,
                    page_number=page_num,
                )
            )

        for line in raw_page_text.split("\n"):
            stripped = line.strip()
            if not stripped:
                body_lines.append("")
                continue

            heading_info = _looks_like_pdf_heading(stripped)
            if heading_info:
                flush_page_section()
                body_lines = []
                level, title = heading_info
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                current_heading_line = f"{'#' * level} {title}"
            else:
                body_lines.append(stripped)

        flush_page_section()

    return sections


def parse_document(file_path: Path) -> tuple[str, list[DocumentSection]]:
    """Dispatch parsing based on file extension and return (doc_type, sections)."""
    suffix = file_path.suffix.lower()
    if suffix not in EXTENSION_TO_DOC_TYPE:
        raise ValueError(f"Unsupported document extension: {suffix!r} ({file_path.name})")

    doc_type = EXTENSION_TO_DOC_TYPE[suffix]
    if doc_type == "markdown":
        return doc_type, parse_markdown_text(read_utf8_text(file_path))
    if doc_type == "html":
        return doc_type, parse_html_file(file_path)
    if doc_type == "docx":
        return doc_type, parse_docx_file(file_path)
    if doc_type == "pdf":
        return doc_type, parse_pdf_file(file_path)

    raise ValueError(f"No parser implemented for doc_type={doc_type!r}")
