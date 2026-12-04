"""Structure-aware HTML chunker for Sphinx, Starlight, and Zensical docs."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from bs4 import BeautifulSoup, Tag

from src.config import ChunkingConfig, DocumentMeta


@dataclass
class ChunkRecord:
    """Single structured documentation chunk with full citation metadata."""

    chunk_id: str
    doc: str
    library: str
    version: str
    source_url: str
    section: str
    anchor: str
    location: str
    element_type: str
    symbol_name: str
    version_notes: str
    text: str
    ingestion_timestamp: str
    metadata: Dict[str, str] = field(default_factory=dict)


def _norm_ws(text: str) -> str:
    text = text.replace("\u00b6", " ")  # remove Sphinx/Zensical pilcrow
    return re.sub(r"\s+", " ", text).strip()


def _safe_id(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "-", raw.strip()).strip("-")
    return cleaned[:48] or "sec"


def _format_location(section: str, anchor: str) -> str:
    if anchor:
        return f"{section} (#{anchor})"
    return section


def _table_to_markdown_chunks(
    table: Tag,
    doc_meta: DocumentMeta,
    section: str,
    anchor: str,
    max_rows: int,
) -> List[str]:
    """Convert an HTML table into header-preserving Markdown chunks."""
    rows: List[List[str]] = []
    for tr in table.find_all("tr"):
        cells = [_norm_ws(c.get_text(" ", strip=True)).replace("|", "\\|") for c in tr.find_all(["th", "td"])]
        if any(cells):
            rows.append(cells)
    if not rows:
        return []

    ncols = max(len(r) for r in rows)
    norm_rows = [r + [""] * (ncols - len(r)) for r in rows]
    header = norm_rows[0]
    body = norm_rows[1:] if len(norm_rows) > 1 else []

    header_line = "| " + " | ".join(header) + " |"
    sep_line = "| " + " | ".join("---" for _ in header) + " |"
    prefix = f"[Document: {doc_meta.library} v{doc_meta.version} | Section: {section} | Table]\n"

    if not body:
        return [prefix + header_line + "\n" + sep_line]

    chunks: List[str] = []
    for start in range(0, len(body), max(1, max_rows)):
        slice_rows = body[start : start + max_rows]
        row_lines = ["| " + " | ".join(r) + " |" for r in slice_rows]
        chunks.append(prefix + "\n".join([header_line, sep_line, *row_lines]))
    return chunks


def _extract_version_notes(tag: Tag) -> List[str]:
    notes: List[str] = []
    for v in tag.find_all(class_=["versionchanged", "deprecated", "versionadded"]):
        # Avoid duplicating notes from nested <dl> elements
        if v.find_parent("dl") is tag or v.find_parent("dl") is None:
            txt = _norm_ws(v.get_text(" ", strip=True))
            if txt and txt not in notes:
                notes.append(txt)
    return notes


class StructureAwareChunker:
    """Parse HTML documentation into structure-preserving, citation-rich chunks."""

    def __init__(self, cfg: ChunkingConfig) -> None:
        self._cfg = cfg

    def chunk_document(
        self,
        html_path: Path,
        doc_meta: DocumentMeta,
        ingestion_timestamp: str,
    ) -> List[ChunkRecord]:
        """Parse one HTML documentation file into structured ChunkRecords."""
        soup = BeautifulSoup(html_path.read_bytes(), "lxml")
        raw_items: List[Tuple[str, str, str, str, str, str]] = []
        # tuple: (section, anchor, element_type, symbol_name, version_notes, text)

        profile = doc_meta.parser_profile.lower()
        if profile == "sphinx":
            main = soup.find("div", attrs={"role": "main"}) or soup.body
            if main:
                self._walk_sphinx(main, doc_meta, [], raw_items)
        else:
            if profile == "starlight":
                main = soup.find("div", class_="sl-markdown-content") or soup.find("main") or soup.body
            else:
                main = (
                    soup.find("article", class_="md-content__inner")
                    or soup.find("main")
                    or soup.body
                )
            if main:
                self._walk_flat_headings(main, doc_meta, raw_items)

        stem = html_path.stem
        records: List[ChunkRecord] = []
        for idx, (section, anchor, elem_type, symbol, vnotes, text) in enumerate(raw_items):
            if len(text.strip()) < self._cfg.min_chunk_chars and elem_type == "prose":
                continue
            chunk_id = f"{stem}__{_safe_id(anchor or section)}__{idx:03d}"
            location = _format_location(section, anchor)
            url_with_anchor = f"{doc_meta.source_url}#{anchor}" if anchor else doc_meta.source_url
            records.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    doc=doc_meta.doc_name,
                    library=doc_meta.library,
                    version=doc_meta.version,
                    source_url=url_with_anchor,
                    section=section,
                    anchor=anchor,
                    location=location,
                    element_type=elem_type,
                    symbol_name=symbol,
                    version_notes=vnotes,
                    text=text,
                    ingestion_timestamp=ingestion_timestamp,
                    metadata={
                        "library": doc_meta.library,
                        "version": doc_meta.version,
                        "element_type": elem_type,
                        "symbol_name": symbol,
                    },
                )
            )
        return records

    def _split_text_blocks(
        self,
        blocks: List[str],
        prefix: str,
        suffix: str = "",
    ) -> List[str]:
        """Pack paragraph/code blocks up to max_chunk_chars with controlled overlap."""
        if not blocks:
            return []
        max_chars = self._cfg.max_chunk_chars
        overlap = self._cfg.prose_overlap_chars
        chunks: List[str] = []
        current: List[str] = []
        current_len = len(prefix) + len(suffix)

        for blk in blocks:
            blk = blk.strip()
            if not blk:
                continue
            if current and current_len + len(blk) + 2 > max_chars:
                chunks.append(prefix + "\n\n".join(current) + suffix)
                # Carry trailing overlap block(s) only if next block will also fit
                carried: List[str] = []
                carried_len = 0
                for prev in reversed(current):
                    if carried_len + len(prev) <= overlap:
                        carried.insert(0, prev)
                        carried_len += len(prev) + 2
                    else:
                        break
                current = carried
                current_len = len(prefix) + len(suffix) + sum(len(x) + 2 for x in current)
                if current and current_len + len(blk) + 2 > max_chars:
                    current = []
                    current_len = len(prefix) + len(suffix)

            # If single block still exceeds max_chars, hard-split cleanly
            if len(prefix) + len(blk) + len(suffix) > max_chars:
                if current:
                    chunks.append(prefix + "\n\n".join(current) + suffix)
                    current = []
                    current_len = len(prefix) + len(suffix)
                budget = max(250, max_chars - len(prefix) - len(suffix))
                step = max(200, budget - overlap)
                start = 0
                while start < len(blk):
                    piece = blk[start : start + budget]
                    chunks.append(f"{prefix}{piece}{suffix}")
                    if start + len(piece) >= len(blk):
                        break
                    start += step
                continue

            current.append(blk)
            current_len += len(blk) + 2

        if current:
            chunks.append(prefix + "\n\n".join(current) + suffix)
        return chunks

    def _walk_sphinx(
        self,
        node: Tag,
        doc_meta: DocumentMeta,
        heading_stack: List[str],
        out: List[Tuple[str, str, str, str, str, str]],
    ) -> None:
        """Recursively traverse Sphinx <section> trees preserving tables and <dl> entries."""
        current_stack = list(heading_stack)
        section_anchor = node.get("id", "") if node.name == "section" else ""
        heading = node.find(["h1", "h2", "h3", "h4"], recursive=False)
        if heading:
            htxt = _norm_ws(heading.get_text(" ", strip=True))
            if htxt:
                current_stack.append(htxt)
            if not section_anchor:
                section_anchor = heading.get("id", "")

        section_label = " > ".join(current_stack) if current_stack else doc_meta.library
        prose_buf: List[str] = []

        def flush_prose() -> None:
            nonlocal prose_buf
            if not prose_buf:
                return
            prefix = f"[Document: {doc_meta.library} v{doc_meta.version} | Section: {section_label}]\n"
            for chunk_txt in self._split_text_blocks(prose_buf, prefix):
                out.append((section_label, section_anchor, "prose", "", "", chunk_txt))
            prose_buf = []

        for child in node.children:
            if not isinstance(child, Tag):
                continue
            if child.name in ("h1", "h2", "h3", "h4"):
                continue
            if child.name == "section":
                flush_prose()
                self._walk_sphinx(child, doc_meta, current_stack, out)
            elif child.name == "table":
                flush_prose()
                tbl_anc = child.get("id") or section_anchor
                for tbl_chunk in _table_to_markdown_chunks(
                    child, doc_meta, section_label, tbl_anc, self._cfg.table_max_rows_per_chunk
                ):
                    out.append((section_label, tbl_anc, "table", "", "", tbl_chunk))
            elif child.name == "dl" and "py" in (child.get("class") or []):
                flush_prose()
                self._extract_sphinx_dl(child, doc_meta, section_label, section_anchor, out)
            else:
                # Check if a container holds tables or nested sections
                if child.find("table") or child.find("dl", class_="py") or child.find("section"):
                    flush_prose()
                    self._walk_sphinx(child, doc_meta, current_stack, out)
                else:
                    txt = _norm_ws(child.get_text(" ", strip=True))
                    if txt:
                        prose_buf.append(txt)

        flush_prose()

    def _extract_sphinx_dl(
        self,
        dl: Tag,
        doc_meta: DocumentMeta,
        section_label: str,
        section_anchor: str,
        out: List[Tuple[str, str, str, str, str, str]],
    ) -> None:
        """Keep Sphinx <dl class='py ...'> signature, parameters, and version notes intact."""
        dt = dl.find("dt", recursive=False)
        dd = dl.find("dd", recursive=False)
        if not dt or not dd:
            return

        sig = _norm_ws(dt.get_text(" ", strip=True))
        anchor = dt.get("id") or section_anchor
        symbol = anchor or sig.split("(")[0].strip()
        vnotes_list = _extract_version_notes(dd)
        vnotes = " | ".join(vnotes_list)

        # Collect direct dd content (excluding nested <dl class='py'> and nested <table>)
        blocks: List[str] = []
        nested_dls: List[Tag] = []
        nested_tables: List[Tag] = []

        for child in dd.children:
            if not isinstance(child, Tag):
                continue
            if child.name == "dl" and "py" in (child.get("class") or []):
                nested_dls.append(child)
            elif child.name == "table":
                nested_tables.append(child)
            else:
                # collect any nested dl inside child wrappers too
                for sub_dl in child.find_all("dl", class_="py"):
                    if sub_dl not in nested_dls:
                        nested_dls.append(sub_dl)
                if not child.find("dl", class_="py"):
                    txt = _norm_ws(child.get_text(" ", strip=True))
                    if txt:
                        blocks.append(txt)

        prefix = (
            f"[Document: {doc_meta.library} v{doc_meta.version} | "
            f"Section: {section_label} | API: {sig}]\n"
        )
        suffix = f"\n[Version notes: {vnotes}]" if vnotes else ""

        if blocks:
            for chunk_txt in self._split_text_blocks(blocks, prefix, suffix=""):
                # Append version note reminder if split into multiple chunks and last chunk didn't include it
                if vnotes and vnotes not in chunk_txt:
                    chunk_txt = chunk_txt + suffix
                out.append((symbol or section_label, anchor, "api_entry", symbol, vnotes, chunk_txt))
        elif sig:
            out.append((symbol or section_label, anchor, "api_entry", symbol, vnotes, prefix.strip()))

        for tbl in nested_tables:
            for tbl_chunk in _table_to_markdown_chunks(
                tbl, doc_meta, section_label, anchor, self._cfg.table_max_rows_per_chunk
            ):
                out.append((section_label, anchor, "table", symbol, "", tbl_chunk))

        for sub_dl in nested_dls:
            self._extract_sphinx_dl(sub_dl, doc_meta, section_label, anchor, out)

    def _walk_flat_headings(
        self,
        main: Tag,
        doc_meta: DocumentMeta,
        out: List[Tuple[str, str, str, str, str, str]],
    ) -> None:
        """Walk Starlight / Zensical HTML sequentially by heading levels h1..h4."""
        heading_stack: List[Tuple[int, str]] = []
        current_anchor = ""
        prose_buf: List[str] = []

        def current_section() -> str:
            return " > ".join(t for _, t in heading_stack) if heading_stack else doc_meta.library

        def flush_prose() -> None:
            nonlocal prose_buf
            if not prose_buf:
                return
            sec = current_section()
            prefix = f"[Document: {doc_meta.library} v{doc_meta.version} | Section: {sec}]\n"
            for chunk_txt in self._split_text_blocks(prose_buf, prefix):
                out.append((sec, current_anchor, "prose", "", "", chunk_txt))
            prose_buf = []

        def handle_heading(h_tag: Tag) -> None:
            nonlocal current_anchor
            flush_prose()
            level = int(h_tag.name[1])
            htxt = _norm_ws(h_tag.get_text(" ", strip=True))
            anc = h_tag.get("id") or ""
            if not anc:
                a_link = h_tag.find("a", href=True)
                if a_link and a_link["href"].startswith("#"):
                    anc = a_link["href"][1:]
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            if htxt:
                heading_stack.append((level, htxt))
            if anc:
                current_anchor = anc

        for child in main.children:
            if not isinstance(child, Tag):
                continue
            # Starlight wraps headings in <div class="sl-heading-wrapper">
            if child.name == "div" and "sl-heading-wrapper" in (child.get("class") or []):
                h = child.find(["h1", "h2", "h3", "h4"])
                if h:
                    handle_heading(h)
                continue
            if child.name in ("h1", "h2", "h3", "h4"):
                handle_heading(child)
                continue
            if child.name == "table":
                flush_prose()
                sec = current_section()
                for tbl_chunk in _table_to_markdown_chunks(
                    child, doc_meta, sec, current_anchor, self._cfg.table_max_rows_per_chunk
                ):
                    out.append((sec, current_anchor, "table", "", "", tbl_chunk))
                continue
            # Skip navigation/toc boxes inside Starlight/Zensical if any
            classes = " ".join(child.get("class") or [])
            if any(skip in classes for skip in ("pagination", "toc", "sl-link-card")):
                continue
            if child.find(["h1", "h2", "h3", "h4", "table"]):
                self._walk_flat_headings(child, doc_meta, out)
            else:
                txt = _norm_ws(child.get_text(" ", strip=True))
                if txt:
                    prose_buf.append(txt)

        flush_prose()
