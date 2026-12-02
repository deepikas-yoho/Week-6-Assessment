import re
from datetime import datetime
from pathlib import Path

import fitz                     # PyMuPDF
from docx import Document      # python-docx

SUPPORTED = {".pdf": "PDF", ".docx": "DOCX", ".txt": "TXT"}
PSEUDO_PAGE_CHARS = 3000       # DOCX/TXT have no pages -> make ~3000-char pseudo pages


class EmptyDocument(ValueError):
    pass


def _paginate(text: str) -> list[tuple[int, str]]:
    pages, cur = [], ""
    for para in re.split(r"\n\s*\n", text):
        if cur and len(cur) + len(para) > PSEUDO_PAGE_CHARS:
            pages.append(cur)
            cur = ""
        cur += para + "\n\n"
    if cur.strip():
        pages.append(cur)
    return [(i + 1, p) for i, p in enumerate(pages)]


def load_document(path):
    """Returns (pages[(page_no, text)], doc_type, created_date)."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type: {ext}")
    if ext == ".pdf":
        with fitz.open(p) as doc:
            pages = [(i + 1, pg.get_text()) for i, pg in enumerate(doc)]
    elif ext == ".docx":
        paras = [x.text for x in Document(p).paragraphs if x.text.strip()]
        pages = _paginate("\n\n".join(paras))
    else:
        pages = _paginate(p.read_text(encoding="utf-8", errors="ignore"))
    pages = [(n, t) for n, t in pages if t.strip()]
    if not pages:
        raise EmptyDocument(f"No extractable text in {p.name}")
    created = datetime.fromtimestamp(p.stat().st_ctime).date().isoformat()
    return pages, SUPPORTED[ext], created


_HEADING = re.compile(r"^(\d+(\.\d+)*[.)]?\s+\S.{0,70}|[A-Z][A-Z0-9 &/,\-]{3,70})$")


def find_headings(text: str) -> list[tuple[int, str]]:
    """Heuristic: short line, no trailing punctuation, numbered or ALL CAPS."""
    out = []
    for m in re.finditer(r"^.+$", text, re.M):
        line = m.group().strip()
        if len(line) <= 80 and not line.endswith((".", ",", ";")) and _HEADING.match(line):
            out.append((m.start(), line))
    return out
