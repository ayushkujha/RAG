"""Document parsers preserving page numbers, headings, and tabular structure."""

from __future__ import annotations

import csv
import hashlib
import io
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader


@dataclass(slots=True)
class DocumentBlock:
    """A parsed unit of text tied to a source page and optional section."""

    text: str
    page: int = 1
    section: str = ""


@dataclass(slots=True)
class ParsedDocument:
    """Normalized output of parsing any supported document format."""

    file_name: str
    file_type: str
    sha256: str
    size_bytes: int
    page_count: int
    word_count: int
    char_count: int
    blocks: list[DocumentBlock] = field(default_factory=list)
    preview_text: str = ""


def _decode_bytes(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "utf-16", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_pdf(file_path: Path) -> tuple[list[DocumentBlock], int]:
    blocks: list[DocumentBlock] = []
    page_count = 0

    try:
        import fitz  # PyMuPDF

        with fitz.open(str(file_path)) as doc:
            page_count = len(doc)
            for idx, page in enumerate(doc):
                text = _clean_text(page.get_text("text") or "")
                if text:
                    section = _guess_heading(text)
                    blocks.append(DocumentBlock(text=text, page=idx + 1, section=section))
    except Exception:
        blocks = []

    if not blocks:
        try:
            reader = PdfReader(str(file_path))
            page_count = max(page_count, len(reader.pages))
            for idx, page in enumerate(reader.pages):
                text = _clean_text(page.extract_text() or "")
                if text:
                    section = _guess_heading(text)
                    blocks.append(DocumentBlock(text=text, page=idx + 1, section=section))
        except Exception as exc:
            raise ValueError(f"Could not read PDF '{file_path.name}': {exc}") from exc

    if not blocks:
        if page_count > 0:
            raise ValueError(
                f"'{file_path.name}' has {page_count} page(s) but no selectable text "
                "(it may be scanned images). Please use a text-based PDF or OCR it first."
            )
        raise ValueError(f"'{file_path.name}' appears to be empty.")

    return blocks, page_count


def _guess_heading(text: str) -> str:
    for line in text.splitlines()[:4]:
        candidate = line.strip()
        if 3 <= len(candidate) <= 80 and not candidate.endswith("."):
            return candidate
    return ""


def _parse_docx(file_path: Path) -> tuple[list[DocumentBlock], int]:
    import docx
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = docx.Document(str(file_path))
    blocks: list[DocumentBlock] = []
    current_section = "Overview"
    current_parts: list[str] = []
    virtual_page = 1
    chars_on_page = 0

    def flush() -> None:
        nonlocal virtual_page, chars_on_page
        text = _clean_text("\n\n".join(current_parts))
        if text:
            blocks.append(DocumentBlock(text=text, page=virtual_page, section=current_section))
            chars_on_page += len(text)
            if chars_on_page >= 2800:
                virtual_page += 1
                chars_on_page = 0
        current_parts.clear()

    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, document)
            txt = para.text.strip()
            if not txt:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            if "heading" in style_name or style_name == "title":
                flush()
                current_section = txt[:90]
                current_parts.append(txt)
            else:
                current_parts.append(txt)
        elif isinstance(child, CT_Tbl):
            table = Table(child, document)
            rows_md: list[str] = []
            for r_idx, row in enumerate(table.rows):
                cells = [re.sub(r"\s+", " ", cell.text).strip() for cell in row.cells]
                if any(cells):
                    rows_md.append("| " + " | ".join(cells) + " |")
                    if r_idx == 0:
                        rows_md.append("| " + " | ".join(["---"] * len(cells)) + " |")
            if rows_md:
                current_parts.append("\n".join(rows_md))

    flush()
    if not blocks:
        raise ValueError(f"'{file_path.name}' contains no readable text or tables.")
    return blocks, max(b.page for b in blocks)


def _rows_to_grouped_blocks(
    rows: list[list[str]],
    section: str,
    page: int = 1,
    rows_per_block: int = 20,
) -> list[DocumentBlock]:
    cleaned = [[cell.strip() for cell in r] for r in rows if any(cell.strip() for cell in r)]
    if not cleaned:
        return []

    header = cleaned[0]
    data_rows = cleaned[1:]
    if not data_rows:
        return [DocumentBlock(text=" | ".join(header), page=page, section=section)]

    header_line = " | ".join(header)
    separator = " | ".join(["---"] * len(header))
    blocks: list[DocumentBlock] = []
    for start in range(0, len(data_rows), rows_per_block):
        batch = data_rows[start : start + rows_per_block]
        lines = [f"Columns: {header_line}", separator]
        for row in batch:
            padded = row + [""] * max(0, len(header) - len(row))
            lines.append(" | ".join(padded[: len(header)]))
        row_range = f"rows {start + 1}-{start + len(batch)}"
        blocks.append(
            DocumentBlock(
                text="\n".join(lines),
                page=page,
                section=f"{section} ({row_range})" if section else row_range,
            )
        )
    return blocks


def _parse_csv(file_path: Path, display_stem: str | None = None) -> tuple[list[DocumentBlock], int]:
    raw_text = _decode_bytes(file_path.read_bytes())
    sample = raw_text[:4096]
    dialect: type[csv.Dialect] | csv.Dialect = csv.excel
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except Exception:
        pass
    rows = list(csv.reader(io.StringIO(raw_text), dialect=dialect))
    blocks = _rows_to_grouped_blocks(rows, section=display_stem or file_path.stem, page=1, rows_per_block=20)
    if not blocks:
        raise ValueError(f"'{file_path.name}' contains no readable CSV rows.")
    return blocks, 1


def _parse_xlsx(file_path: Path) -> tuple[list[DocumentBlock], int]:
    import openpyxl

    wb = openpyxl.load_workbook(str(file_path), read_only=True, data_only=True)
    blocks: list[DocumentBlock] = []
    sheet_count = len(wb.sheetnames)
    try:
        for s_idx, sheet_name in enumerate(wb.sheetnames):
            sheet = wb[sheet_name]
            rows: list[list[str]] = []
            for row in sheet.iter_rows(values_only=True):
                str_row = [str(val).strip() if val is not None else "" for val in row]
                if any(str_row):
                    rows.append(str_row)
            blocks.extend(
                _rows_to_grouped_blocks(rows, section=f"Sheet: {sheet_name}", page=s_idx + 1, rows_per_block=20)
            )
    finally:
        wb.close()

    if not blocks:
        raise ValueError(f"'{file_path.name}' contains no readable spreadsheet cells.")
    return blocks, max(1, sheet_count)


def _parse_text(file_path: Path, is_markdown: bool = False, display_stem: str | None = None) -> tuple[list[DocumentBlock], int]:
    raw = _clean_text(_decode_bytes(file_path.read_bytes()))
    if not raw:
        raise ValueError(f"'{file_path.name}' is empty.")

    stem = display_stem or file_path.stem
    if not is_markdown:
        return [DocumentBlock(text=raw, page=1, section=stem)], 1

    heading_pattern = re.compile(r"^(#{1,6})\s+(.+)$")
    blocks: list[DocumentBlock] = []
    current_section = stem
    buffer: list[str] = []

    for line in raw.splitlines():
        match = heading_pattern.match(line.strip())
        if match:
            if buffer:
                text = _clean_text("\n".join(buffer))
                if text:
                    blocks.append(DocumentBlock(text=text, page=1, section=current_section))
                buffer.clear()
            current_section = match.group(2).strip()[:90]
            buffer.append(line.strip())
        else:
            buffer.append(line)

    if buffer:
        text = _clean_text("\n".join(buffer))
        if text:
            blocks.append(DocumentBlock(text=text, page=1, section=current_section))

    return blocks or [DocumentBlock(text=raw, page=1, section=stem)], 1


def parse_document(file_path: str | Path, display_name: str | None = None) -> ParsedDocument:
    """Parse a local file into structured DocumentBlocks plus metadata."""
    path = Path(file_path)
    file_name = display_name or path.name
    display_stem = Path(file_name).stem
    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    ext = os.path.splitext(file_name)[1].lower().lstrip(".")

    if ext == "pdf":
        blocks, page_count = _parse_pdf(path)
    elif ext == "docx":
        blocks, page_count = _parse_docx(path)
    elif ext == "csv":
        blocks, page_count = _parse_csv(path, display_stem=display_stem)
    elif ext in ("xlsx", "xls"):
        blocks, page_count = _parse_xlsx(path)
    elif ext == "md":
        blocks, page_count = _parse_text(path, is_markdown=True, display_stem=display_stem)
    else:
        blocks, page_count = _parse_text(path, is_markdown=False, display_stem=display_stem)

    combined = "\n\n".join(b.text for b in blocks)
    char_count = len(combined)
    word_count = len(re.findall(r"\S+", combined))
    preview = combined[:1200]

    return ParsedDocument(
        file_name=file_name,
        file_type=ext or "txt",
        sha256=sha256,
        size_bytes=len(raw_bytes),
        page_count=max(1, page_count),
        word_count=word_count,
        char_count=char_count,
        blocks=blocks,
        preview_text=preview,
    )
