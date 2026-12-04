"""Typed configuration loader backed by config.yaml."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict

import yaml
from pydantic import BaseModel, Field


class DocumentMeta(BaseModel):
    """Metadata describing one pinned documentation source."""

    doc_name: str
    library: str
    version: str
    source_url: str
    parser_profile: str


class CorpusConfig(BaseModel):
    """Corpus directory and document registry."""

    dir: str
    documents: Dict[str, DocumentMeta]


class ChunkingConfig(BaseModel):
    """Structure-aware chunking parameters."""

    max_chunk_chars: int
    min_chunk_chars: int
    prose_overlap_chars: int
    table_max_rows_per_chunk: int


class StorageConfig(BaseModel):
    """Local persisted index paths."""

    index_dir: str
    sqlite_filename: str
    faiss_filename: str
    metadata_filename: str


class EmbeddingsConfig(BaseModel):
    """Embedding backend configuration."""

    provider: str
    model_name: str
    local_files_only: bool
    normalize_embeddings: bool
    batch_size: int
    base_url: str = ""
    request_timeout_s: float = 30.0


class MaxTokensConfig(BaseModel):
    """Per-node generation token budgets."""

    grade: int
    recover: int
    generate: int
    verify: int


class LLMConfig(BaseModel):
    """Local LLM backend configuration."""

    provider: str
    base_url: str
    model: str
    temperature: float
    num_ctx: int
    num_gpu: int
    num_thread: int
    keep_alive: str = "15m"
    request_timeout_s: float
    max_tokens: MaxTokensConfig
    model_path: str = ""


class RetrievalConfig(BaseModel):
    """Hybrid dense + BM25 retrieval settings."""

    top_k: int
    recovery_top_k: int
    dense_weight: float
    bm25_weight: float
    recovery_dense_weight: float
    recovery_bm25_weight: float
    rrf_k: int
    max_context_chars: int
    grade_chunk_preview_chars: int = 420
    verify_max_context_chars: int = 1400
    dense_candidate_multiplier: int


class WorkflowConfig(BaseModel):
    """LangGraph execution limits and artifact paths."""

    max_retries: int
    max_regen: int
    graph_timeout_s: float
    graph_mermaid_path: str
    graph_png_path: str
    trace_log_path: str


class APIConfig(BaseModel):
    """FastAPI server settings."""

    host: str
    port: int
    max_question_chars: int
    startup_check_llm: bool


class EvaluationConfig(BaseModel):
    """Evaluation script paths and matching rules."""

    questions_path: str
    results_path: str
    quote_token_overlap_threshold: float


class AppConfig(BaseModel):
    """Root application configuration loaded from config.yaml."""

    corpus: CorpusConfig
    chunking: ChunkingConfig
    storage: StorageConfig
    embeddings: EmbeddingsConfig
    llm: LLMConfig
    retrieval: RetrievalConfig
    workflow: WorkflowConfig
    api: APIConfig
    evaluation: EvaluationConfig
    project_root: Path = Field(default_factory=Path.cwd)

    def resolve_path(self, rel_or_abs: str | Path) -> Path:
        """Resolve a path relative to the project root."""
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.project_root / p)


def load_config(config_path: str | Path | None = None) -> AppConfig:
    """Load and validate configuration from YAML without hardcoded defaults."""
    env_path = os.environ.get("RAG_CONFIG_PATH")
    if config_path is not None:
        target = Path(config_path).resolve()
    elif env_path:
        target = Path(env_path).resolve()
    elif Path("config.yaml").exists():
        target = Path("config.yaml").resolve()
    else:
        target = (Path(__file__).resolve().parent.parent / "config.yaml").resolve()
    with target.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    cfg = AppConfig(**raw, project_root=target.parent)
    return cfg
