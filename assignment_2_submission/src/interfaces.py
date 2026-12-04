"""Abstract interfaces and local implementations for LLM and embeddings."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import httpx
import numpy as np

from src.config import EmbeddingsConfig, LLMConfig


class ServiceUnavailableError(RuntimeError):
    """Raised when a local model backend or index cannot be reached/loaded."""


class EmbeddingProvider(ABC):
    """Interface for embedding text documents and queries."""

    @abstractmethod
    def embed_documents(self, texts: List[str]) -> np.ndarray:
        """Return L2-normalized float32 embeddings of shape (N, D)."""

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """Return a 1D float32 embedding vector of shape (D,)."""

    @abstractmethod
    def health_check(self) -> None:
        """Verify the embedding model is loaded and ready."""


class LLMProvider(ABC):
    """Interface for local text generation models."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system: str = "",
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        json_mode: bool = False,
    ) -> str:
        """Generate a completion synchronously."""

    @abstractmethod
    def health_check(self) -> None:
        """Verify the LLM backend and configured model are available."""


class SentenceTransformerEmbeddings(EmbeddingProvider):
    """Local sentence-transformers embedding provider (CPU/offline capable)."""

    def __init__(self, cfg: EmbeddingsConfig) -> None:
        from sentence_transformers import SentenceTransformer

        self._cfg = cfg
        try:
            self._model = SentenceTransformer(
                cfg.model_name,
                device="cpu",
                local_files_only=cfg.local_files_only,
            )
        except Exception as exc:
            raise ServiceUnavailableError(
                f"Failed to load embedding model '{cfg.model_name}': {exc}"
            ) from exc

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vecs = self._model.encode(
            texts,
            batch_size=self._cfg.batch_size,
            normalize_embeddings=self._cfg.normalize_embeddings,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vec = self._model.encode(
            [text],
            batch_size=1,
            normalize_embeddings=self._cfg.normalize_embeddings,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vec[0], dtype=np.float32)

    def health_check(self) -> None:
        if hasattr(self._model, "get_embedding_dimension"):
            _ = self._model.get_embedding_dimension()
        else:
            _ = self._model.get_sentence_embedding_dimension()


class OllamaEmbeddings(EmbeddingProvider):
    """Local Ollama-served embedding provider (e.g., nomic-embed-text)."""

    def __init__(self, cfg: EmbeddingsConfig) -> None:
        self._cfg = cfg
        self._base_url = cfg.base_url.rstrip("/")

    def _embed_single(self, text: str) -> List[float]:
        try:
            with httpx.Client(timeout=self._cfg.request_timeout_s, trust_env=False) as client:
                resp = client.post(
                    f"{self._base_url}/api/embeddings",
                    json={"model": self._cfg.model_name, "prompt": text},
                )
                resp.raise_for_status()
                return resp.json()["embedding"]
        except Exception as exc:
            raise ServiceUnavailableError(
                f"Ollama embedding request failed for '{self._cfg.model_name}': {exc}"
            ) from exc

    def embed_documents(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        arr = np.asarray([self._embed_single(t) for t in texts], dtype=np.float32)
        if self._cfg.normalize_embeddings:
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            arr = arr / np.maximum(norms, 1e-12)
        return arr

    def embed_query(self, text: str) -> np.ndarray:
        vec = np.asarray(self._embed_single(text), dtype=np.float32)
        if self._cfg.normalize_embeddings:
            vec = vec / max(float(np.linalg.norm(vec)), 1e-12)
        return vec

    def health_check(self) -> None:
        try:
            with httpx.Client(timeout=5.0, trust_env=False) as client:
                resp = client.get(f"{self._base_url}/api/tags")
                resp.raise_for_status()
                names = {m.get("name", "") for m in resp.json().get("models", [])}
                if not any(self._cfg.model_name in n for n in names):
                    raise ServiceUnavailableError(
                        f"Embedding model '{self._cfg.model_name}' not pulled in Ollama."
                    )
        except ServiceUnavailableError:
            raise
        except Exception as exc:
            raise ServiceUnavailableError(f"Ollama unreachable: {exc}") from exc


class OllamaLLM(LLMProvider):
    """Local Ollama chat/generate client configured for CPU-only execution."""

    def __init__(self, cfg: LLMConfig) -> None:
        self._cfg = cfg
        self._base_url = cfg.base_url.rstrip("/")

    def generate(
        self,
        prompt: str,
        system: str = "",
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        json_mode: bool = False,
    ) -> str:
        payload: Dict[str, Any] = {
            "model": self._cfg.model,
            "stream": False,
            "keep_alive": self._cfg.keep_alive,
            "messages": [],
            "options": {
                "temperature": self._cfg.temperature if temperature is None else temperature,
                "num_ctx": self._cfg.num_ctx,
                "num_gpu": self._cfg.num_gpu,
                "num_thread": self._cfg.num_thread,
            },
        }
        if max_tokens is not None:
            payload["options"]["num_predict"] = max_tokens
        if json_mode:
            payload["format"] = "json"
        if system:
            payload["messages"].append({"role": "system", "content": system})
        payload["messages"].append({"role": "user", "content": prompt})

        try:
            with httpx.Client(timeout=self._cfg.request_timeout_s, trust_env=False) as client:
                resp = client.post(f"{self._base_url}/api/chat", json=payload)
                resp.raise_for_status()
                data = resp.json()
                return (data.get("message", {}) or {}).get("content", "").strip()
        except httpx.TimeoutException as exc:
            raise TimeoutError(f"Ollama generation timed out after {self._cfg.request_timeout_s}s") from exc
        except Exception as exc:
            raise ServiceUnavailableError(
                f"Ollama generation failed for '{self._cfg.model}': {exc}"
            ) from exc

    def health_check(self) -> None:
        try:
            with httpx.Client(timeout=5.0, trust_env=False) as client:
                resp = client.get(f"{self._base_url}/api/tags")
                resp.raise_for_status()
                models = [m.get("name", "") for m in resp.json().get("models", [])]
                if not any(
                    n == self._cfg.model or n.startswith(f"{self._cfg.model}:")
                    for n in models
                ):
                    raise ServiceUnavailableError(
                        f"Configured Ollama model '{self._cfg.model}' is not available locally. "
                        f"Available: {models}"
                    )
                # Warm up model into RAM so first /query does not pay cold-load latency
                client.post(
                    f"{self._base_url}/api/chat",
                    json={
                        "model": self._cfg.model,
                        "stream": False,
                        "keep_alive": self._cfg.keep_alive,
                        "messages": [{"role": "user", "content": "hi"}],
                        "options": {
                            "num_ctx": self._cfg.num_ctx,
                            "num_gpu": self._cfg.num_gpu,
                            "num_thread": self._cfg.num_thread,
                            "num_predict": 1,
                        },
                    },
                    timeout=self._cfg.request_timeout_s,
                )
        except ServiceUnavailableError:
            raise
        except Exception as exc:
            raise ServiceUnavailableError(f"Cannot connect to Ollama at {self._base_url}: {exc}") from exc


class LlamaCppLLM(LLMProvider):
    """Optional llama-cpp-python local GGUF provider selectable via config.yaml."""

    def __init__(self, cfg: LLMConfig) -> None:
        self._cfg = cfg
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise ServiceUnavailableError(
                "llama_cpp package is not installed for provider='llama_cpp'"
            ) from exc
        if not cfg.model_path:
            raise ServiceUnavailableError("llm.model_path must be set for llama_cpp provider")
        try:
            self._llm = Llama(
                model_path=cfg.model_path,
                n_ctx=cfg.num_ctx,
                n_threads=cfg.num_thread,
                n_gpu_layers=cfg.num_gpu,
                verbose=False,
            )
        except Exception as exc:
            raise ServiceUnavailableError(f"Failed to load GGUF model: {exc}") from exc

    def generate(
        self,
        prompt: str,
        system: str = "",
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        json_mode: bool = False,
    ) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        kwargs: Dict[str, Any] = {
            "messages": messages,
            "temperature": self._cfg.temperature if temperature is None else temperature,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        out = self._llm.create_chat_completion(**kwargs)
        return out["choices"][0]["message"]["content"].strip()

    def health_check(self) -> None:
        if self._llm is None:
            raise ServiceUnavailableError("llama.cpp model not loaded")


def build_embedding_provider(cfg: EmbeddingsConfig) -> EmbeddingProvider:
    """Factory returning the configured EmbeddingProvider."""
    provider = cfg.provider.lower()
    if provider == "sentence_transformers":
        return SentenceTransformerEmbeddings(cfg)
    if provider == "ollama":
        return OllamaEmbeddings(cfg)
    raise ValueError(f"Unsupported embedding provider: {cfg.provider}")


def build_llm_provider(cfg: LLMConfig) -> LLMProvider:
    """Factory returning the configured LLMProvider."""
    provider = cfg.provider.lower()
    if provider == "ollama":
        return OllamaLLM(cfg)
    if provider == "llama_cpp":
        return LlamaCppLLM(cfg)
    raise ValueError(f"Unsupported LLM provider: {cfg.provider}")
