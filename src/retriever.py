"""Persisted FAISS + SQLite store with code-aware BM25 and Hybrid RRF retrieval."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src.chunker import ChunkRecord
from src.config import AppConfig, RetrievalConfig
from src.interfaces import EmbeddingProvider, ServiceUnavailableError


@dataclass
class RetrievedChunk:
    """Chunk returned by retrieval along with fusion score."""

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
    score: float
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None


def tokenize_code(text: str) -> List[str]:
    """Tokenize technical Python docs preserving format directives and symbols."""
    lowered = text.lower()
    # Keep %-directives intact (e.g. %:z, %u, %w) alongside word/identifier tokens
    raw_tokens = re.findall(r"%:?[a-z0-9]+|[a-z0-9_]+(?:\.[a-z0-9_]+)*", lowered)
    tokens: List[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        if "." in tok:
            for part in tok.split("."):
                if part:
                    tokens.append(part)
        if "_" in tok:
            for part in tok.split("_"):
                if part:
                    tokens.append(part)
    return tokens


def save_index(
    cfg: AppConfig,
    chunks: List[ChunkRecord],
    embeddings: np.ndarray,
    manifest: Dict[str, Any],
) -> None:
    """Persist chunks to SQLite, embeddings to FAISS, and manifest JSON to disk."""
    index_dir = cfg.resolve_path(cfg.storage.index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    db_path = index_dir / cfg.storage.sqlite_filename
    faiss_path = index_dir / cfg.storage.faiss_filename
    manifest_path = index_dir / cfg.storage.metadata_filename

    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE chunks (
                seq INTEGER PRIMARY KEY,
                chunk_id TEXT UNIQUE NOT NULL,
                doc TEXT NOT NULL,
                library TEXT NOT NULL,
                version TEXT NOT NULL,
                source_url TEXT NOT NULL,
                section TEXT NOT NULL,
                anchor TEXT NOT NULL,
                location TEXT NOT NULL,
                element_type TEXT NOT NULL,
                symbol_name TEXT NOT NULL,
                version_notes TEXT NOT NULL,
                text TEXT NOT NULL,
                ingestion_timestamp TEXT NOT NULL
            )
            """
        )
        conn.executemany(
            """
            INSERT INTO chunks (
                seq, chunk_id, doc, library, version, source_url,
                section, anchor, location, element_type, symbol_name,
                version_notes, text, ingestion_timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    idx,
                    c.chunk_id,
                    c.doc,
                    c.library,
                    c.version,
                    c.source_url,
                    c.section,
                    c.anchor,
                    c.location,
                    c.element_type,
                    c.symbol_name,
                    c.version_notes,
                    c.text,
                    c.ingestion_timestamp,
                )
                for idx, c in enumerate(chunks)
            ],
        )
        conn.commit()
    finally:
        conn.close()

    vecs = np.ascontiguousarray(embeddings, dtype=np.float32)
    if vecs.ndim != 2 or vecs.shape[0] != len(chunks):
        raise ValueError(f"Embedding shape {vecs.shape} does not match {len(chunks)} chunks")
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(faiss_path))

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


class HybridRetriever:
    """Loads persisted FAISS + SQLite index and performs Hybrid RRF search."""

    def __init__(self, cfg: AppConfig, embedder: EmbeddingProvider) -> None:
        self._cfg = cfg
        self._r_cfg: RetrievalConfig = cfg.retrieval
        self._embedder = embedder

        index_dir = cfg.resolve_path(cfg.storage.index_dir)
        self._db_path = index_dir / cfg.storage.sqlite_filename
        self._faiss_path = index_dir / cfg.storage.faiss_filename
        self._manifest_path = index_dir / cfg.storage.metadata_filename

        if not self._db_path.exists() or not self._faiss_path.exists():
            raise ServiceUnavailableError(
                f"Vector index not found in '{index_dir}'. Run ingest.py first."
            )

        try:
            self._faiss_index = faiss.read_index(str(self._faiss_path))
            conn = sqlite3.connect(str(self._db_path))
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM chunks ORDER BY seq ASC").fetchall()
            conn.close()
        except Exception as exc:
            raise ServiceUnavailableError(f"Failed to load persisted index: {exc}") from exc

        self._chunks: List[Dict[str, Any]] = [dict(r) for r in rows]
        if not self._chunks:
            raise ServiceUnavailableError("Persisted SQLite chunk table is empty.")

        tokenized_corpus = [tokenize_code(c["text"]) for c in self._chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def list_documents(self) -> List[Dict[str, Any]]:
        """Return per-document chunk counts and ingestion timestamps."""
        conn = sqlite3.connect(str(self._db_path))
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                """
                SELECT
                    doc AS document_name,
                    library,
                    version,
                    MIN(source_url) AS base_url,
                    COUNT(*) AS chunk_count,
                    MAX(ingestion_timestamp) AS ingestion_timestamp
                FROM chunks
                GROUP BY doc, library, version
                ORDER BY doc ASC
                """
            ).fetchall()
            result: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                # Strip fragment anchor from base URL if present
                d["source_url"] = d.pop("base_url").split("#")[0]
                result.append(d)
            return result
        finally:
            conn.close()

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        dense_weight: Optional[float] = None,
        bm25_weight: Optional[float] = None,
    ) -> List[RetrievedChunk]:
        """Run weighted Reciprocal Rank Fusion over FAISS dense + BM25 lexical ranks."""
        k = top_k or self._r_cfg.top_k
        w_dense = self._r_cfg.dense_weight if dense_weight is None else dense_weight
        w_bm25 = self._r_cfg.bm25_weight if bm25_weight is None else bm25_weight
        rrf_k = self._r_cfg.rrf_k
        cand_n = min(len(self._chunks), k * self._r_cfg.dense_candidate_multiplier)

        # 1. Dense search via FAISS
        q_vec = self._embedder.embed_query(query).reshape(1, -1)
        _, dense_indices = self._faiss_index.search(np.ascontiguousarray(q_vec, dtype=np.float32), cand_n)
        dense_ranks: Dict[int, int] = {}
        for rank, idx in enumerate(dense_indices[0], start=1):
            if idx >= 0:
                dense_ranks[int(idx)] = rank

        # 2. Lexical search via code-aware BM25
        q_tokens = tokenize_code(query)
        bm25_ranks: Dict[int, int] = {}
        if q_tokens:
            bm25_scores = self._bm25.get_scores(q_tokens)
            top_bm25 = np.argsort(-bm25_scores)[:cand_n]
            for rank, idx in enumerate(top_bm25, start=1):
                if bm25_scores[idx] > 0:
                    bm25_ranks[int(idx)] = rank

        # 3. Weighted RRF fusion
        all_indices = set(dense_ranks.keys()) | set(bm25_ranks.keys())
        fused: List[tuple[float, int]] = []
        for idx in all_indices:
            score = 0.0
            if idx in dense_ranks and w_dense > 0:
                score += w_dense / (rrf_k + dense_ranks[idx])
            if idx in bm25_ranks and w_bm25 > 0:
                score += w_bm25 / (rrf_k + bm25_ranks[idx])
            fused.append((score, idx))

        fused.sort(key=lambda item: item[0], reverse=True)

        results: List[RetrievedChunk] = []
        for score, idx in fused[:k]:
            c = self._chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=c["chunk_id"],
                    doc=c["doc"],
                    library=c["library"],
                    version=c["version"],
                    source_url=c["source_url"],
                    section=c["section"],
                    anchor=c["anchor"],
                    location=c["location"],
                    element_type=c["element_type"],
                    symbol_name=c["symbol_name"],
                    version_notes=c["version_notes"],
                    text=c["text"],
                    score=round(float(score), 6),
                    dense_rank=dense_ranks.get(idx),
                    bm25_rank=bm25_ranks.get(idx),
                )
            )
        return results
