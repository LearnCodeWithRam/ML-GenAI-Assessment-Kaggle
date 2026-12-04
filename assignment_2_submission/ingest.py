"""Standalone offline ingestion script: parse HTML docs, embed, and persist index."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from typing import Any, Dict, List

from src.chunker import ChunkRecord, StructureAwareChunker
from src.config import AppConfig, load_config
from src.interfaces import build_embedding_provider
from src.retriever import save_index


def run_ingestion(cfg: AppConfig) -> Dict[str, Any]:
    """Execute structure-aware chunking, local embedding, and disk persistence."""
    corpus_dir = cfg.resolve_path(cfg.corpus.dir)
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory does not exist: {corpus_dir}")

    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    chunker = StructureAwareChunker(cfg.chunking)

    all_chunks: List[ChunkRecord] = []
    per_doc_counts: Dict[str, int] = {}
    type_counts: Dict[str, int] = {}

    for fname, doc_meta in cfg.corpus.documents.items():
        html_path = corpus_dir / fname
        if not html_path.exists():
            raise FileNotFoundError(f"Missing pinned corpus file: {html_path}")
        doc_chunks = chunker.chunk_document(html_path, doc_meta, ts)
        all_chunks.extend(doc_chunks)
        per_doc_counts[fname] = len(doc_chunks)
        for ch in doc_chunks:
            type_counts[ch.element_type] = type_counts.get(ch.element_type, 0) + 1

    print(f"Parsed {len(all_chunks)} structured chunks across {len(per_doc_counts)} documents:")
    for doc, cnt in per_doc_counts.items():
        print(f"  - {doc}: {cnt} chunks")
    print(f"Element types: {type_counts}")

    embedder = build_embedding_provider(cfg.embeddings)
    embedder.health_check()
    texts = [c.text for c in all_chunks]
    embeddings = embedder.embed_documents(texts)

    manifest: Dict[str, Any] = {
        "ingestion_timestamp": ts,
        "embedding_model": cfg.embeddings.model_name,
        "total_chunks": len(all_chunks),
        "per_document_chunks": per_doc_counts,
        "element_type_counts": type_counts,
    }
    save_index(cfg, all_chunks, embeddings, manifest)
    print(f"Persisted FAISS + SQLite index to {cfg.resolve_path(cfg.storage.index_dir)}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest pinned HTML documentation locally.")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    run_ingestion(cfg)


if __name__ == "__main__":
    main()
