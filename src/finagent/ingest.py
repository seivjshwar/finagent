"""Turn the 10-K HTML files into chunks (course 5: 200-500 tokens, cut at sections, document
title as prefix; financial tables: one row per chunk with the column headers repeated)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

ITEM_RE = re.compile(r"^\s*item\s+(\d+[a-c]?)\.?\s*(.{0,80})", re.IGNORECASE)
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
NUM_RE = re.compile(r"\d")
WORDS_PER_CHUNK = 280      # ~370 tokens
OVERLAP_WORDS = 40         # ~15 % overlap


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def load_soup(path: Path) -> BeautifulSoup:
    soup = BeautifulSoup(path.read_bytes(), "lxml")
    for tag in soup.find_all(["script", "style"]):
        tag.decompose()
    for tag in soup.find_all(lambda t: t.name and t.name.lower() in ("ix:header",)):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display:\s*none", re.I)):
        tag.decompose()
    return soup


def plain_text(path: Path) -> str:
    """Whole document as plain text (used by the test-set checker, independent of chunking)."""
    return clean(load_soup(path).get_text(" "))


def _row_cells(tr) -> list[str]:
    cells = [clean(td.get_text(" ")) for td in tr.find_all(["td", "th"])]
    cells = [c for c in cells if c and c not in ("$",)]
    merged: list[str] = []
    for c in cells:                       # glue "(1,234" + ")" style fragments
        if merged and c in (")", "%", "%)"):
            merged[-1] += c
        else:
            merged.append(c)
    return merged


def chunk_document(path: Path, doc_id: str, ticker: str, fiscal_year: int) -> list[dict]:
    soup = load_soup(path)
    body = soup.body or soup
    # Document title as prefix (course 5): company name, ticker and fiscal year in every chunk.
    from .config import COMPANY_NAMES
    prefix = f"{COMPANY_NAMES.get(ticker, ticker)} ({ticker}) 10-K annual report, fiscal year {fiscal_year}"
    chunks: list[dict] = []
    section = "Cover"
    buffer: list[str] = []
    last_text = ""

    def flush(force: bool = False) -> None:
        nonlocal buffer
        words = " ".join(buffer).split()
        while len(words) >= WORDS_PER_CHUNK or (force and words):
            piece = words[:WORDS_PER_CHUNK]
            chunks.append({"kind": "text", "section": section,
                           "text": f"[{prefix} | {section}] " + " ".join(piece)})
            if len(words) <= WORDS_PER_CHUNK:
                words = []
                break
            words = words[WORDS_PER_CHUNK - OVERLAP_WORDS:]
        buffer = [" ".join(words)] if words else []

    for el in body.find_all(["table", "p", "div", "span"], recursive=True):
        if el.name == "table":
            if el.find_parent("table"):
                continue
            rows = [r for r in (_row_cells(tr) for tr in el.find_all("tr")) if r]
            if not rows:
                continue
            numeric = [r for r in rows if any(NUM_RE.search(c) for c in r[1:])]
            if len(numeric) < 2:          # layout table: treat as text
                buffer.append(" ".join(" ".join(r) for r in rows))
                flush()
                continue
            flush(force=True)
            header = next((r for r in rows if YEAR_RE.search(" ".join(r))), [])
            caption = last_text[-150:]
            for r in rows:
                if r is header or not any(NUM_RE.search(c) for c in r[1:]):
                    continue
                chunks.append({"kind": "table_row", "section": section,
                               "text": f"[{prefix} | {section}] {caption} || columns: "
                                       f"{' | '.join(header)} || {' | '.join(r)}"})
            continue
        if el.find(["table", "p", "div"]):    # only leaf blocks carry text
            continue
        if el.find_parent("table"):
            continue
        if el.name == "span" and el.find_parent(["p", "div"]):
            continue
        txt = clean(el.get_text(" "))
        if not txt:
            continue
        m = ITEM_RE.match(txt)
        if m and len(txt) < 120:
            flush(force=True)
            section = clean(f"Item {m.group(1).upper()}. {m.group(2)}")[:90]
        buffer.append(txt)
        last_text = txt
        flush()
    flush(force=True)

    for i, c in enumerate(chunks):
        c.update({"id": f"{doc_id}#{i:05d}", "doc": doc_id, "ticker": ticker, "fiscal_year": fiscal_year})
    return chunks


def build_chunks(raw_dir: Path, manifest_path: Path, out_path: Path) -> list[dict]:
    manifest = json.loads(manifest_path.read_text())
    all_chunks: list[dict] = []
    for d in manifest["documents"]:
        path = raw_dir / "10k" / f"{d['doc']}.htm"
        cs = chunk_document(path, d["doc"], d["ticker"], d["fiscal_year"])
        print(f"{d['doc']}: {len(cs)} chunks")
        all_chunks += cs
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return all_chunks
