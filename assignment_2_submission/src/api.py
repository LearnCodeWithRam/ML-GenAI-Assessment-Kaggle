"""FastAPI service exposing POST /query and GET /documents over the compiled LangGraph."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from src.config import AppConfig, load_config
from src.graph import build_rag_graph, export_graph_diagrams, initial_state
from src.interfaces import (
    EmbeddingProvider,
    LLMProvider,
    ServiceUnavailableError,
    build_embedding_provider,
    build_llm_provider,
)
from src.retriever import HybridRetriever


@dataclass
class AppRuntime:
    """Holds startup-initialized runtime dependencies or startup error."""

    cfg: AppConfig
    retriever: Optional[HybridRetriever] = None
    embedder: Optional[EmbeddingProvider] = None
    llm: Optional[LLMProvider] = None
    graph: Any = None
    startup_error: Optional[str] = None


class CitationOut(BaseModel):
    """Citation entry matching results.jsonl schema."""

    doc: str
    location: str
    chunk_id: str


class QueryResponse(BaseModel):
    """POST /query response matching Section 6 schema plus request_id."""

    request_id: str
    answer: str
    refused: bool
    citations: List[CitationOut]
    retrieved: List[str]
    retained: List[str]
    verified: Optional[bool]
    retries: int
    termination: str
    latency_s: float


class DocumentInfo(BaseModel):
    """GET /documents item schema."""

    document_name: str
    library: str
    version: str
    source_url: str
    chunk_count: int
    ingestion_timestamp: str


def _append_trace(cfg: AppConfig, request_id: str, question: str, state: Dict[str, Any]) -> None:
    """Persist per-request node timing trace locally for observability."""
    trace_path = cfg.resolve_path(cfg.workflow.trace_log_path)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "request_id": request_id,
        "question": question,
        "termination": state.get("termination"),
        "retries": state.get("retries"),
        "trace": state.get("trace", []),
    }
    with trace_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def create_app(config_path: Optional[str] = None) -> FastAPI:
    """Build the FastAPI application, loading models and compiling the graph once."""
    cfg = load_config(config_path)
    max_q_chars = cfg.api.max_question_chars

    class QueryRequest(BaseModel):
        question: str = Field(..., description="Natural-language question over the local corpus.")

        @field_validator("question")
        @classmethod
        def validate_question(cls, value: str) -> str:
            stripped = value.strip()
            if not stripped:
                raise ValueError("Question must not be empty or whitespace-only.")
            if len(stripped) > max_q_chars:
                raise ValueError(
                    f"Question length ({len(stripped)}) exceeds limit of {max_q_chars} characters."
                )
            return stripped

    runtime = AppRuntime(cfg=cfg)

    def _init_runtime() -> None:
        try:
            embedder = build_embedding_provider(cfg.embeddings)
            embedder.health_check()
            retriever = HybridRetriever(cfg, embedder)
            runtime.embedder = embedder
            runtime.retriever = retriever
        except Exception as exc:
            runtime.startup_error = str(exc)
            return

        try:
            llm = build_llm_provider(cfg.llm)
            if cfg.api.startup_check_llm:
                llm.health_check()
            graph = build_rag_graph(cfg, retriever, llm)
            export_graph_diagrams(graph, cfg)
            runtime.llm = llm
            runtime.graph = graph
            runtime.startup_error = None
        except Exception as exc:
            runtime.startup_error = str(exc)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _init_runtime()
        yield

    app = FastAPI(
        title="Offline Python Documentation RAG Assistant",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.runtime = runtime

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_req: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={"detail": "Invalid request payload.", "errors": exc.errors()},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_req: Request, exc: Exception):
        return JSONResponse(
            status_code=503,
            content={"detail": f"Service error: {exc}"},
        )

    @app.get("/documents", response_model=List[DocumentInfo])
    async def list_documents() -> List[DocumentInfo]:
        if runtime.retriever is None:
            raise HTTPException(
                status_code=503,
                detail=runtime.startup_error or "Document index failed to load.",
            )
        return [DocumentInfo(**d) for d in runtime.retriever.list_documents()]

    @app.post("/query", response_model=QueryResponse)
    async def query_docs(request: Request) -> QueryResponse:
        ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            return JSONResponse(
                status_code=415,
                content={"detail": "Content-Type must be application/json."},
            )

        try:
            raw_body = await request.json()
        except Exception:
            return JSONResponse(
                status_code=422,
                content={"detail": "Request body must be valid JSON."},
            )

        try:
            payload = QueryRequest.model_validate(raw_body)
        except Exception as exc:
            return JSONResponse(
                status_code=422,
                content={"detail": f"Validation error: {exc}"},
            )

        if runtime.graph is None or runtime.retriever is None or runtime.llm is None:
            return JSONResponse(
                status_code=503,
                content={"detail": runtime.startup_error or "RAG models failed to load."},
            )

        request_id = str(uuid.uuid4())
        t0 = time.perf_counter()

        try:
            final_state = await asyncio.wait_for(
                asyncio.to_thread(runtime.graph.invoke, initial_state(payload.question)),
                timeout=cfg.workflow.graph_timeout_s,
            )
        except asyncio.TimeoutError:
            return JSONResponse(
                status_code=504,
                content={
                    "request_id": request_id,
                    "detail": (
                        f"Query exceeded {cfg.workflow.graph_timeout_s}s timeout "
                        "and was aborted cleanly."
                    ),
                },
            )
        except TimeoutError as exc:
            return JSONResponse(
                status_code=504,
                content={"request_id": request_id, "detail": str(exc)},
            )
        except ServiceUnavailableError as exc:
            return JSONResponse(
                status_code=503,
                content={"request_id": request_id, "detail": str(exc)},
            )

        latency_s = round(time.perf_counter() - t0, 3)
        _append_trace(cfg, request_id, payload.question, final_state)

        retained_ids = [c["chunk_id"] for c in final_state.get("retained_chunks", [])]
        return QueryResponse(
            request_id=request_id,
            answer=final_state["answer"],
            refused=bool(final_state["refused"]),
            citations=[CitationOut(**c) for c in final_state.get("citations", [])],
            retrieved=list(final_state.get("all_retrieved_ids", [])),
            retained=retained_ids,
            verified=final_state.get("verified"),
            retries=int(final_state.get("retries", 0)),
            termination=str(final_state.get("termination", "")),
            latency_s=latency_s,
        )

    return app


app = create_app()
