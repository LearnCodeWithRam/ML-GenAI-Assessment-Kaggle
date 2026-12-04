"""LangGraph StateGraph implementing retrieve -> grade -> recover/refuse -> generate -> verify."""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from src.config import AppConfig
from src.interfaces import LLMProvider
from src.retriever import HybridRetriever, RetrievedChunk


class RAGState(TypedDict):
    """Explicit typed workflow state; every node reads/writes only what it needs."""

    question: str
    search_query: str
    retrieved_chunks: List[Dict[str, Any]]
    all_retrieved_ids: List[str]
    retained_chunks: List[Dict[str, Any]]
    sufficient: bool
    sufficiency_reason: str
    retries: int
    answer: str
    citations: List[Dict[str, str]]
    verified: Optional[bool]
    verification_notes: str
    regen_count: int
    refused: bool
    termination: str
    trace: List[Dict[str, Any]]


def _parse_json_object(raw: str) -> Dict[str, Any]:
    """Extract a JSON object from LLM output, tolerating markdown fences."""
    cleaned = raw.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


def _format_chunks_for_prompt(
    chunks: List[Dict[str, Any]],
    max_total_chars: int,
    per_chunk_chars: Optional[int] = None,
) -> tuple[str, Dict[str, Dict[str, Any]]]:
    """Format chunks with short [P1]..[Pn] aliases and return alias->chunk mapping."""
    parts: List[str] = []
    alias_map: Dict[str, Dict[str, Any]] = {}
    used = 0
    for idx, c in enumerate(chunks, start=1):
        alias = f"P{idx}"
        header = f"[{alias}] doc={c['doc']} | location={c['location']}"
        body = c["text"]
        if per_chunk_chars is not None and len(body) > per_chunk_chars:
            limit = int(per_chunk_chars * 1.5) if c.get("element_type") == "table" else per_chunk_chars
            body = body[:limit] + ("..." if len(body) > limit else "")
        block = f"{header}\n{body}\n"
        if used + len(block) > max_total_chars and parts:
            break
        parts.append(block)
        alias_map[alias] = c
        used += len(block)
    return "\n---\n".join(parts), alias_map


def build_rag_graph(
    cfg: AppConfig,
    retriever: HybridRetriever,
    llm: LLMProvider,
):
    """Compile the LangGraph StateGraph once at startup and return the compiled runnable."""

    wf = cfg.workflow
    r_cfg = cfg.retrieval
    tok_cfg = cfg.llm.max_tokens

    def retrieve_node(state: RAGState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        retries = state.get("retries", 0)
        query = state.get("search_query") or state["question"]

        if retries == 0:
            top_k = r_cfg.top_k
            w_dense = r_cfg.dense_weight
            w_bm25 = r_cfg.bm25_weight
        else:
            top_k = r_cfg.recovery_top_k
            w_dense = r_cfg.recovery_dense_weight
            w_bm25 = r_cfg.recovery_bm25_weight

        hits: List[RetrievedChunk] = retriever.search(
            query=query,
            top_k=top_k,
            dense_weight=w_dense,
            bm25_weight=w_bm25,
        )
        chunk_dicts = [asdict(h) for h in hits]

        seen = list(state.get("all_retrieved_ids", []))
        seen_set = set(seen)
        for h in hits:
            if h.chunk_id not in seen_set:
                seen.append(h.chunk_id)
                seen_set.add(h.chunk_id)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "retrieve",
                "attempt": retries + 1,
                "query": query,
                "count": len(chunk_dicts),
                "elapsed_ms": elapsed_ms,
            }
        )
        return {
            "search_query": query,
            "retrieved_chunks": chunk_dicts,
            "all_retrieved_ids": seen,
            "trace": trace,
        }

    def grade_sufficiency_node(state: RAGState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        candidates = state["retrieved_chunks"]
        if not candidates:
            trace = list(state.get("trace", []))
            trace.append(
                {
                    "node": "grade_sufficiency",
                    "sufficient": False,
                    "retained": 0,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            )
            return {
                "retained_chunks": [],
                "sufficient": False,
                "sufficiency_reason": "Vector store returned zero candidate passages.",
                "trace": trace,
            }

        context_str, alias_map = _format_chunks_for_prompt(
            candidates,
            r_cfg.max_context_chars,
            per_chunk_chars=r_cfg.grade_chunk_preview_chars,
        )
        system = (
            "You evaluate whether retrieved Python documentation passages contain the facts "
            "needed to answer the user's question.\n"
            "- Set sufficient=true and list the matching passage tags (e.g. [\"P1\"]) if one or "
            "more passages state the relevant rule, exceptions, format codes, table entries, "
            "or method behavior.\n"
            "- Set sufficient=false and retained=[] if the passages do NOT cover the specific "
            "module, class, function, or feature asked about (even if they mention a related library).\n"
            'Output ONLY valid JSON: {"reason": "one short sentence", "sufficient": true, "retained": ["P1"]}'
        )
        prompt = (
            f"Question: {state['question']}\n\n"
            f"Candidate passages:\n{context_str}\n\n"
            "Output JSON only."
        )
        raw = llm.generate(
            prompt=prompt,
            system=system,
            max_tokens=tok_cfg.grade,
            json_mode=True,
        )
        parsed = _parse_json_object(raw)

        by_id = {c["chunk_id"]: c for c in candidates}
        raw_ids = parsed.get("retained") or parsed.get("retained_ids") or []
        retained: List[Dict[str, Any]] = []
        seen_cids = set()
        for item in raw_ids:
            key = str(item).strip().strip("[]")
            if key in alias_map:
                c = alias_map[key]
            elif f"P{key}" in alias_map:
                c = alias_map[f"P{key}"]
            elif key in by_id:
                c = by_id[key]
            else:
                continue
            if c["chunk_id"] not in seen_cids:
                retained.append(c)
                seen_cids.add(c["chunk_id"])

        sufficient_flag = bool(parsed.get("sufficient", False)) and len(retained) > 0
        reason = str(parsed.get("reason") or "").strip()
        if not reason:
            reason = (
                "Relevant passages retained."
                if sufficient_flag
                else "Retrieved passages do not directly answer the question."
            )

        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "grade_sufficiency",
                "sufficient": sufficient_flag,
                "retained": len(retained),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        )
        return {
            "retained_chunks": retained,
            "sufficient": sufficient_flag,
            "sufficiency_reason": reason,
            "trace": trace,
        }

    def recover_query_node(state: RAGState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        system = (
            "You rewrite search queries for a Python documentation hybrid retriever. "
            "Extract exact module names, class/method symbols, format directives, or "
            "alternate terminology likely to match the official docs. "
            "Reply with ONLY the rewritten short search query (no quotes, no explanation)."
        )
        prompt = (
            f"Original question: {state['question']}\n"
            f"Previous query: {state['search_query']}\n"
            f"Gap noted: {state['sufficiency_reason']}\n"
            "Rewritten search query:"
        )
        rewritten = llm.generate(
            prompt=prompt,
            system=system,
            max_tokens=tok_cfg.recover,
            json_mode=False,
        )
        rewritten = rewritten.strip().strip('"').strip("'") or state["question"]
        next_retry = state.get("retries", 0) + 1

        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "recover_query",
                "retry": next_retry,
                "rewritten_query": rewritten,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        )
        return {
            "search_query": rewritten,
            "retries": next_retry,
            "trace": trace,
        }

    def refuse_no_context_node(state: RAGState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        retries = state.get("retries", 0)
        termination = "retry_limit" if retries > 0 else "refused_no_context"
        reason = state.get("sufficiency_reason") or "no matching passage found"
        answer = (
            "I cannot answer this question from the local documentation corpus. "
            f"I searched for '{state.get('search_query', state['question'])}' "
            f"(after {retries} recovery attempt(s)), and the retained documentation "
            f"does not cover it ({reason})."
        )
        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "refuse_no_context",
                "termination": termination,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        )
        return {
            "answer": answer,
            "citations": [],
            "verified": None,
            "refused": True,
            "termination": termination,
            "trace": trace,
        }

    def generate_node(state: RAGState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        retained = state["retained_chunks"]
        is_regen = state.get("verified") is False
        regen_count = state.get("regen_count", 0) + (1 if is_regen else 0)

        context_str, alias_map = _format_chunks_for_prompt(retained, r_cfg.max_context_chars)
        system = (
            "You are a precise Python documentation assistant. "
            "Answer the question using ONLY facts explicitly stated in the retained passages. "
            "Do NOT use outside knowledge. Keep the answer concise (1-3 sentences). "
            "Cite supporting passages inline using their exact tag, e.g. [P1] or [P2]."
        )
        regen_hint = ""
        if is_regen and state.get("verification_notes"):
            regen_hint = (
                f"\nPrevious draft failed verification: {state['verification_notes']}. "
                "Remove or fix any unsupported claim and cite exact [P#] tags."
            )
        prompt = (
            f"Question: {state['question']}{regen_hint}\n\n"
            f"Retained passages:\n{context_str}\n\n"
            "Grounded answer with [P#] citations:"
        )
        raw_answer = llm.generate(
            prompt=prompt,
            system=system,
            max_tokens=tok_cfg.generate,
            json_mode=False,
        )

        by_id = {c["chunk_id"]: c for c in retained}
        cited_ids: List[str] = []
        clean_answer = raw_answer.strip()
        for match in re.findall(r"\[([a-zA-Z0-9_.-]+)\]", clean_answer):
            if match in alias_map:
                cid = alias_map[match]["chunk_id"]
                clean_answer = clean_answer.replace(f"[{match}]", f"[{cid}]")
            elif match in by_id:
                cid = match
            else:
                continue
            if cid not in cited_ids:
                cited_ids.append(cid)
        if not cited_ids:
            for cid in by_id:
                if cid in clean_answer and cid not in cited_ids:
                    cited_ids.append(cid)

        citations = [
            {
                "doc": by_id[cid]["doc"],
                "location": by_id[cid]["location"],
                "chunk_id": cid,
            }
            for cid in cited_ids
        ]

        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "generate",
                "regen_count": regen_count,
                "cited_count": len(citations),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        )
        return {
            "answer": clean_answer,
            "citations": citations,
            "regen_count": regen_count,
            "trace": trace,
        }

    def verify_groundedness_node(state: RAGState) -> Dict[str, Any]:
        t0 = time.perf_counter()
        citations = state.get("citations", [])
        if not citations:
            trace = list(state.get("trace", []))
            trace.append(
                {
                    "node": "verify_groundedness",
                    "verified": False,
                    "reason": "no_valid_citations",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            )
            return {
                "verified": False,
                "verification_notes": "Answer did not cite any valid retained chunk_id.",
                "trace": trace,
            }

        cited_set = {c["chunk_id"] for c in citations}
        cited_chunks = [c for c in state["retained_chunks"] if c["chunk_id"] in cited_set]
        context_str, _ = _format_chunks_for_prompt(cited_chunks, r_cfg.verify_max_context_chars)

        system = (
            "You are a strict factual groundedness verifier. "
            "Check whether EVERY factual claim in the candidate answer is supported "
            "by the cited passages. Ignore inline bracketed IDs like [chunk_id]. "
            "Return ONLY valid JSON: "
            '{"reason": "short verification note", "verified": true, "unsupported_claims": []}'
        )
        prompt = (
            f"Question: {state['question']}\n"
            f"Candidate answer: {state['answer']}\n\n"
            f"Cited passages:\n{context_str}\n\n"
            "Output JSON only."
        )
        raw = llm.generate(
            prompt=prompt,
            system=system,
            max_tokens=tok_cfg.verify,
            json_mode=True,
        )
        parsed = _parse_json_object(raw)
        verified_flag = bool(parsed.get("verified", False))
        unsupported = parsed.get("unsupported_claims") or []
        notes = str(parsed.get("reason") or "").strip()
        if unsupported and not notes:
            notes = "; ".join(str(u) for u in unsupported)
        if not verified_flag and not notes:
            notes = "One or more claims could not be verified against cited passages."

        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "verify_groundedness",
                "verified": verified_flag,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        )
        return {
            "verified": verified_flag,
            "verification_notes": notes,
            "trace": trace,
        }

    def finalize_answer_node(state: RAGState) -> Dict[str, Any]:
        trace = list(state.get("trace", []))
        trace.append({"node": "finalize_answer", "termination": "answered", "elapsed_ms": 0.0})
        return {
            "refused": False,
            "termination": "answered",
            "trace": trace,
        }

    def refuse_unverified_node(state: RAGState) -> Dict[str, Any]:
        notes = state.get("verification_notes") or "answer failed groundedness check"
        answer = (
            "I could not verify a fully grounded answer from the cited documentation "
            f"passages after {state.get('regen_count', 0)} regeneration attempt(s). "
            f"Verification failure: {notes}"
        )
        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "refuse_unverified",
                "termination": "refused_unverified",
                "elapsed_ms": 0.0,
            }
        )
        return {
            "answer": answer,
            "citations": [],
            "refused": True,
            "termination": "refused_unverified",
            "trace": trace,
        }

    def route_after_grade(state: RAGState) -> str:
        if state["sufficient"]:
            return "generate"
        if state.get("retries", 0) < wf.max_retries:
            return "recover_query"
        return "refuse_no_context"

    def route_after_verify(state: RAGState) -> str:
        if state.get("verified") is True:
            return "finalize_answer"
        if state.get("regen_count", 0) < wf.max_regen:
            return "generate"
        return "refuse_unverified"

    builder = StateGraph(RAGState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade_sufficiency", grade_sufficiency_node)
    builder.add_node("recover_query", recover_query_node)
    builder.add_node("refuse_no_context", refuse_no_context_node)
    builder.add_node("generate", generate_node)
    builder.add_node("verify_groundedness", verify_groundedness_node)
    builder.add_node("finalize_answer", finalize_answer_node)
    builder.add_node("refuse_unverified", refuse_unverified_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade_sufficiency")
    builder.add_conditional_edges(
        "grade_sufficiency",
        route_after_grade,
        {
            "generate": "generate",
            "recover_query": "recover_query",
            "refuse_no_context": "refuse_no_context",
        },
    )
    builder.add_edge("recover_query", "retrieve")
    builder.add_edge("refuse_no_context", END)
    builder.add_edge("generate", "verify_groundedness")
    builder.add_conditional_edges(
        "verify_groundedness",
        route_after_verify,
        {
            "finalize_answer": "finalize_answer",
            "generate": "generate",
            "refuse_unverified": "refuse_unverified",
        },
    )
    builder.add_edge("finalize_answer", END)
    builder.add_edge("refuse_unverified", END)

    return builder.compile()


def export_graph_diagrams(compiled_graph: Any, cfg: AppConfig) -> None:
    """Export Mermaid source and PNG rendering of the compiled LangGraph."""
    drawable = compiled_graph.get_graph()
    mermaid_src = drawable.draw_mermaid()
    mmd_path = cfg.resolve_path(cfg.workflow.graph_mermaid_path)
    mmd_path.write_text(mermaid_src, encoding="utf-8")

    png_path = cfg.resolve_path(cfg.workflow.graph_png_path)
    try:
        png_bytes = drawable.draw_mermaid_png()
        png_path.write_bytes(png_bytes)
    except Exception:
        # Offline fallback: render clean state-machine diagram locally via matplotlib
        _render_offline_graph_png(png_path)


def _render_offline_graph_png(out_path: Path) -> None:
    """Render an offline PNG diagram of the compiled StateGraph using matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=180)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    nodes = {
        "START": (0.8, 5.2, "#1f2937", "#ffffff", 1.0, 0.52),
        "retrieve": (2.9, 5.2, "#dbeafe", "#1e3a8a", 1.85, 0.56),
        "grade_sufficiency": (5.5, 5.2, "#fef3c7", "#92400e", 2.0, 0.56),
        "recover_query": (2.9, 3.2, "#ede9fe", "#5b21b6", 1.85, 0.56),
        "refuse_no_context": (8.7, 5.2, "#fee2e2", "#991b1b", 2.0, 0.56),
        "generate": (5.5, 3.2, "#dcfce7", "#166534", 1.85, 0.56),
        "verify_groundedness": (5.5, 1.4, "#fef3c7", "#92400e", 2.1, 0.56),
        "finalize_answer": (2.2, 0.5, "#bbf7d0", "#14532d", 1.9, 0.56),
        "refuse_unverified": (8.7, 1.4, "#fee2e2", "#991b1b", 2.0, 0.56),
        "END": (8.7, 0.4, "#1f2937", "#ffffff", 1.0, 0.50),
    }

    boxes: Dict[str, tuple[float, float, float, float]] = {}
    for name, (x, y, bg, fg, w, h) in nodes.items():
        rect = patches.FancyBboxPatch(
            (x - w / 2, y - h / 2),
            w,
            h,
            boxstyle="round,pad=0.05,rounding_size=0.1",
            linewidth=1.4,
            edgecolor=fg if bg != "#1f2937" else "#111827",
            facecolor=bg,
        )
        ax.add_patch(rect)
        ax.text(x, y, name, ha="center", va="center", fontsize=8.5, fontweight="bold", color=fg)
        boxes[name] = (x, y, w, h)

    def _edge_pt(src: str, dst: str) -> tuple[tuple[float, float], tuple[float, float]]:
        x1, y1, w1, h1 = boxes[src]
        x2, y2, w2, h2 = boxes[dst]
        dx, dy = x2 - x1, y2 - y1
        if abs(dx) * h1 > abs(dy) * w1:
            sx = x1 + (w1 / 2 + 0.06) * (1 if dx > 0 else -1)
            sy = y1
        else:
            sx = x1
            sy = y1 + (h1 / 2 + 0.06) * (1 if dy > 0 else -1)
        if abs(dx) * h2 > abs(dy) * w2:
            ex = x2 - (w2 / 2 + 0.06) * (1 if dx > 0 else -1)
            ey = y2
        else:
            ex = x2
            ey = y2 - (h2 / 2 + 0.06) * (1 if dy > 0 else -1)
        return (sx, sy), (ex, ey)

    def arrow(src: str, dst: str, label: str = "", rad: float = 0.0, lpos: tuple[float, float] | None = None) -> None:
        (sx, sy), (ex, ey) = _edge_pt(src, dst)
        ax.annotate(
            "",
            xy=(ex, ey),
            xytext=(sx, sy),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#374151",
                lw=1.4,
                connectionstyle=f"arc3,rad={rad}",
            ),
        )
        if label:
            mx = lpos[0] if lpos else (sx + ex) / 2
            my = lpos[1] if lpos else (sy + ey) / 2 + 0.14
            ax.text(
                mx,
                my,
                label,
                fontsize=7.3,
                color="#111827",
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#e5e7eb", alpha=0.95),
            )

    arrow("START", "retrieve")
    arrow("retrieve", "grade_sufficiency")
    arrow("grade_sufficiency", "recover_query", "insufficient & retries<max", rad=0.18, lpos=(4.05, 4.35))
    arrow("recover_query", "retrieve", "rewrite query", rad=0.18, lpos=(2.25, 4.2))
    arrow("grade_sufficiency", "refuse_no_context", "retries>=max", lpos=(7.1, 5.42))
    arrow("grade_sufficiency", "generate", "sufficient", lpos=(5.5, 4.2))
    arrow("generate", "verify_groundedness")
    arrow("verify_groundedness", "generate", "unverified & regen<max", rad=-0.45, lpos=(3.95, 2.3))
    arrow("verify_groundedness", "finalize_answer", "verified", lpos=(3.7, 1.05))
    arrow("verify_groundedness", "refuse_unverified", "regen>=max", lpos=(7.1, 1.62))
    arrow("refuse_no_context", "END", rad=-0.18)
    arrow("refuse_unverified", "END")
    arrow("finalize_answer", "END", rad=0.04)

    ax.set_title("Compiled LangGraph RAG Workflow (Bounded Retry & Verification)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def initial_state(question: str) -> RAGState:
    """Create a clean initial RAGState for a single question."""
    return {
        "question": question,
        "search_query": question,
        "retrieved_chunks": [],
        "all_retrieved_ids": [],
        "retained_chunks": [],
        "sufficient": False,
        "sufficiency_reason": "",
        "retries": 0,
        "answer": "",
        "citations": [],
        "verified": None,
        "verification_notes": "",
        "regen_count": 0,
        "refused": False,
        "termination": "",
        "trace": [],
    }
