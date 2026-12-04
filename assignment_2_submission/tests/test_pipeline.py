"""Unit and FastAPI integration tests using local fake LLM/embeddings where needed."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.chunker import StructureAwareChunker
from src.config import load_config
from src.graph import build_rag_graph, initial_state
from src.interfaces import LLMProvider, ServiceUnavailableError


class StubLLM(LLMProvider):
    """Deterministic stub LLM for fast offline graph & API contract testing."""

    def __init__(self, mode: str = "happy", sleep_s: float = 0.0) -> None:
        self.mode = mode
        self.sleep_s = sleep_s
        self.calls = 0

    def health_check(self) -> None:
        if self.mode == "down":
            raise ServiceUnavailableError("Stub LLM unavailable")

    def generate(
        self,
        prompt: str,
        system: str = "",
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        json_mode: bool = False,
    ) -> str:
        self.calls += 1
        if self.sleep_s > 0:
            time.sleep(self.sleep_s)
        if self.mode == "down":
            raise ServiceUnavailableError("Stub LLM crashed")

        if "sufficiency grader" in system.lower() or "evaluate whether retrieved" in system.lower():
            if self.mode == "refuse":
                return json.dumps(
                    {
                        "sufficient": False,
                        "retained_ids": [],
                        "reason": "Missing topic in passages.",
                    }
                )
            # Extract first chunk_id from prompt
            for line in prompt.splitlines():
                if line.startswith("[") and "]" in line:
                    cid = line[1 : line.index("]")]
                    return json.dumps(
                        {
                            "sufficient": True,
                            "retained_ids": [cid],
                            "reason": "Relevant passage found.",
                        }
                    )
            return json.dumps({"sufficient": False, "retained_ids": [], "reason": "No chunks"})

        if "rewrite search queries" in system.lower():
            return "rewritten python documentation query"

        if "groundedness verifier" in system.lower():
            if self.mode == "unverified":
                return json.dumps(
                    {
                        "verified": False,
                        "unsupported_claims": ["Claim not supported"],
                        "reason": "Unsupported factual claim detected.",
                    }
                )
            return json.dumps({"verified": True, "unsupported_claims": [], "reason": "Supported."})

        # Generator
        for line in prompt.splitlines():
            if line.startswith("[") and "]" in line:
                cid = line[1 : line.index("]")]
                return f"Supported answer based on documentation [{cid}]."
        return "Answer without citations."


def test_chunker_preserves_tables_and_api_entries() -> None:
    cfg = load_config("config.yaml")
    chunker = StructureAwareChunker(cfg.chunking)
    dt_path = cfg.resolve_path(cfg.corpus.dir) / "python_datetime.html"
    chunks = chunker.chunk_document(
        dt_path,
        cfg.corpus.documents["python_datetime.html"],
        "2026-12-04T00:00:00+00:00",
    )
    tables = [c for c in chunks if c.element_type == "table"]
    apis = [c for c in chunks if c.element_type == "api_entry"]
    assert len(tables) >= 5
    # Verify split format-code table repeats header in every sub-chunk
    fmt_tables = [c for c in tables if "Directive" in c.text and "Meaning" in c.text]
    assert len(fmt_tables) >= 2
    assert any("%:z" in c.text for c in fmt_tables)
    # Verify utcnow keeps Deprecated since version 3.12 note
    utcnow_chunks = [c for c in apis if c.anchor == "datetime.datetime.utcnow"]
    assert len(utcnow_chunks) >= 1
    assert any("Deprecated since version 3.12" in c.text for c in utcnow_chunks)


def test_graph_termination_paths(tmp_path: Path) -> None:
    cfg = load_config("config.yaml")
    if not (cfg.resolve_path(cfg.storage.index_dir) / cfg.storage.faiss_filename).exists():
        pytest.skip("Index not built yet; run ingest.py first.")

    from src.interfaces import build_embedding_provider
    from src.retriever import HybridRetriever

    embedder = build_embedding_provider(cfg.embeddings)
    retriever = HybridRetriever(cfg, embedder)

    # Path 1: Refusal via retry limit
    g_refuse = build_rag_graph(cfg, retriever, StubLLM(mode="refuse"))
    out1 = g_refuse.invoke(initial_state("How does calendar.monthrange work?"))
    assert out1["refused"] is True
    assert out1["verified"] is None
    assert out1["retries"] == cfg.workflow.max_retries
    assert out1["termination"] in ("retry_limit", "refused_no_context")

    # Path 2: Unverified after bounded regen -> refused_unverified
    g_unver = build_rag_graph(cfg, retriever, StubLLM(mode="unverified"))
    out2 = g_unver.invoke(initial_state("What does ZoneInfoNotFoundError inherit from?"))
    assert out2["refused"] is True
    assert out2["verified"] is False
    assert out2["regen_count"] == cfg.workflow.max_regen
    assert out2["termination"] == "refused_unverified"

    # Path 3: Happy answered path
    g_happy = build_rag_graph(cfg, retriever, StubLLM(mode="happy"))
    out3 = g_happy.invoke(initial_state("What does ZoneInfoNotFoundError inherit from?"))
    assert out3["refused"] is False
    assert out3["verified"] is True
    assert out3["termination"] == "answered"
    assert len(out3["citations"]) >= 1


def test_api_validation_and_status_codes() -> None:
    cfg = load_config("config.yaml")
    if not (cfg.resolve_path(cfg.storage.index_dir) / cfg.storage.faiss_filename).exists():
        pytest.skip("Index not built yet; run ingest.py first.")

    app = create_app("config.yaml")
    # Inject stub runtime directly so API tests run fast and deterministically
    with TestClient(app) as client:
        rt = app.state.runtime
        if rt.retriever is None:
            pytest.skip("Retriever unavailable")

        # 1. GET /documents
        r_docs = client.get("/documents")
        assert r_docs.status_code == 200
        docs = r_docs.json()
        assert len(docs) == 5
        assert all("chunk_count" in d and "ingestion_timestamp" in d for d in docs)

        # 2. Validation errors
        r_empty = client.post("/query", json={"question": "   "})
        assert r_empty.status_code == 422

        r_big = client.post("/query", json={"question": "a" * (cfg.api.max_question_chars + 10)})
        assert r_big.status_code == 422

        r_ctype = client.post("/query", data="question=hi", headers={"Content-Type": "text/plain"})
        assert r_ctype.status_code == 415

        # 3. Refusal is HTTP 200 with refused: true
        rt.llm = StubLLM(mode="refuse")
        rt.graph = build_rag_graph(cfg, rt.retriever, rt.llm)
        r_refuse = client.post("/query", json={"question": "What is calendar.monthrange?"})
        assert r_refuse.status_code == 200
        body = r_refuse.json()
        assert body["refused"] is True
        assert "request_id" in body

        # 4. Timeout is HTTP 504
        cfg_fast_timeout = load_config("config.yaml")
        cfg_fast_timeout.workflow.graph_timeout_s = 0.05
        rt.cfg.workflow.graph_timeout_s = 0.05
        rt.llm = StubLLM(mode="happy", sleep_s=0.3)
        rt.graph = build_rag_graph(cfg_fast_timeout, rt.retriever, rt.llm)
        r_to = client.post("/query", json={"question": "What does ZoneInfoNotFoundError inherit from?"})
        assert r_to.status_code == 504

        # 5. Model unavailable is HTTP 503 (never 500)
        rt.cfg.workflow.graph_timeout_s = 5.0
        rt.graph = None
        rt.startup_error = "Ollama not running"
        r_503 = client.post("/query", json={"question": "What is datetime.utcnow?"})
        assert r_503.status_code == 503
