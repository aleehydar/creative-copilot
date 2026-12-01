"""Chunking that keeps provenance.

Every chunk remembers where it came from (PDF page, or line range + nearest heading for text), because
requirement 2 says answers drawn from uploads must say where the information came from.

Strategy: group lines into blocks (a blank line, a numbered item, a bullet or a heading starts a new
block), then pack blocks into chunks of up to MAX_CHARS. Numbered rules therefore stay intact instead of
being cut mid-sentence, and chunks never cross a PDF page boundary (so a page citation is always exact).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

MAX_CHARS = 700
OVERLAP_CHARS = 120

_NEW_BLOCK = re.compile(r"^\s*(?:rule\s+\d+\b|\d{1,2}[.)]\s|[-•*]\s|#{1,6}\s)", re.I)
_MD_HEADING = re.compile(r"^\s*#{1,6}\s+(.*\S)\s*$")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_NUMBERED_HEADING = re.compile(r"^\s*(?:rule|section|chapter|article|step)\s+\d+[.:)\-]\s*\S", re.I)


@dataclass
class Chunk:
    text: str
    page: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    section: str | None = None


def _heading(line: str) -> str | None:
    m = _MD_HEADING.match(line)
    if m:
        return m.group(1).strip()
    s = line.strip()
    if _NUMBERED_HEADING.match(s) and len(s) <= 80:      # "Rule 4. No fear or shame openers"
        return s
    letters = [c for c in s if c.isalpha()]
    if 3 <= len(s) <= 60 and len(letters) >= 3 and s.upper() == s and not s.endswith((".", ",")):
        return s.title() if s.isupper() else s   # ALL-CAPS lines act as headings
    return None


def _blocks(lines: list[tuple[int, str]]) -> list[list[tuple[int, str]]]:
    blocks: list[list[tuple[int, str]]] = []
    cur: list[tuple[int, str]] = []
    for no, line in lines:
        if not line.strip():
            if cur:
                blocks.append(cur); cur = []
            continue
        if cur and (_NEW_BLOCK.match(line) or _heading(line)):
            blocks.append(cur); cur = []
        cur.append((no, line.strip()))
    if cur:
        blocks.append(cur)
    return blocks


def _split_long(text: str) -> list[str]:
    """Split an oversized block on sentence boundaries with a little overlap."""
    sentences = _SENTENCE_SPLIT.split(text)
    out, cur = [], ""
    for sent in sentences:
        while len(sent) > MAX_CHARS:                      # pathological: no sentence breaks at all
            out.append((cur + " " + sent[:MAX_CHARS]).strip() if cur else sent[:MAX_CHARS])
            cur, sent = "", sent[MAX_CHARS - OVERLAP_CHARS:]
        if cur and len(cur) + 1 + len(sent) > MAX_CHARS:
            out.append(cur)
            cur = cur[-OVERLAP_CHARS:].split(" ", 1)[-1] + " " + sent   # overlap: tail of previous chunk
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        out.append(cur)
    return out


def _pack(lines: list[tuple[int, str]], *, page: int | None, section: str | None) -> tuple[list[Chunk], str | None]:
    chunks: list[Chunk] = []
    cur_text, cur_start, cur_end = "", None, None

    def flush():
        nonlocal cur_text, cur_start, cur_end
        if cur_text.strip():
            chunks.append(Chunk(cur_text.strip(), page, cur_start, cur_end, section))
        cur_text, cur_start, cur_end = "", None, None

    for block in _blocks(lines):
        first_line = block[0][1]
        h = _heading(first_line)
        if h:
            flush()
            section = h
        text = "\n".join(l for _, l in block)
        start, end = block[0][0], block[-1][0]
        if len(text) > MAX_CHARS:
            flush()
            for piece in _split_long(text):
                chunks.append(Chunk(piece, page, start, end, section))
            continue
        if cur_text and len(cur_text) + 1 + len(text) > MAX_CHARS:
            flush()
        if not cur_text:
            cur_start = start
        cur_text = f"{cur_text}\n{text}".strip()
        cur_end = end
    flush()
    return chunks, section


def chunk_pdf_pages(pages: list[str]) -> list[Chunk]:
    out: list[Chunk] = []
    section = None
    for i, page_text in enumerate(pages, start=1):
        lines = [(n, l) for n, l in enumerate(page_text.splitlines(), start=1)]
        chunks, section = _pack(lines, page=i, section=section)
        out += chunks
    return out


def chunk_text(text: str) -> list[Chunk]:
    lines = [(n, l) for n, l in enumerate(text.splitlines(), start=1)]
    chunks, _ = _pack(lines, page=None, section=None)
    return chunks
