"""Concise human-readable Markdown report for evaluation runs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ragforge.evaluation.metrics import METRIC_NAMES

_METRIC_LABELS = {
    "recall": "Recall@{k}",
    "precision": "Precision@{k}",
    "hit_rate": "Hit Rate@{k}",
    "mrr": "MRR@{k}",
    "ndcg": "NDCG@{k}",
}


def _inline(value: Any, *, limit: int = 200) -> str:
    text = str(value)
    cleaned = "".join(" " if ord(ch) < 32 or ord(ch) == 127 else ch for ch in text)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > limit:
        cleaned = cleaned[: limit - 3] + "..."
    return cleaned.replace("|", "\\|")


def _format_metric(entry: Mapping[str, Any] | None) -> str:
    if not isinstance(entry, Mapping):
        return "n/a"
    mean = entry.get("mean")
    defined = entry.get("defined")
    total = entry.get("total")
    if mean is None:
        return f"n/a ({defined}/{total})" if total else "n/a"
    formatted = f"{float(mean):.4f}"
    if isinstance(total, int) and isinstance(defined, int) and defined != total:
        return f"{formatted} ({defined}/{total})"
    return formatted


def _format_optional_number(value: Any, *, digits: int = 4) -> str:
    if value is None or isinstance(value, bool):
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def _retrieval_section(retrieval: Mapping[str, Any]) -> list[str]:
    lines = [
        "## Retrieval metrics (deterministic)",
        "",
        "Means across queries at each K. Precision@K uses K as the denominator; "
        "duplicate retrieved identifiers are deduplicated by first rank. "
        "`(defined/total)` is shown when some queries have no defined value.",
        "",
    ]
    labels = [_METRIC_LABELS[name].format(k="{k}") for name in METRIC_NAMES]
    header = ["K", *labels]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    aggregate = retrieval.get("aggregate") or {}
    k_values = retrieval.get("k_values") or []
    for k in k_values:
        row_cells = [str(k)]
        per_k = aggregate.get(str(k), {})
        for metric in METRIC_NAMES:
            row_cells.append(_format_metric(per_k.get(metric)))
        lines.append("| " + " | ".join(row_cells) + " |")
    lines.append("")
    label_modes = retrieval.get("label_modes") or {}
    if label_modes:
        mode_text = ", ".join(f"{key}={value}" for key, value in sorted(label_modes.items()))
        lines.append(f"Label modes: {_inline(mode_text, limit=100)}.")
        lines.append("")
    lines.append("Per-query ranked results and metric values are in the machine-readable results.")
    lines.append("")
    return lines


def _generation_section(generation: Mapping[str, Any]) -> list[str]:
    deterministic = generation.get("deterministic") or {}
    lines = [
        "## Generation signals (deterministic)",
        "",
        "These signals are deterministic bookkeeping, not LLM quality judgements.",
        "",
        "| Signal | Value |",
        "| --- | --- |",
        f"| Samples | {deterministic.get('samples', 0)} |",
        f"| Abstained samples | {deterministic.get('abstained_samples', 0)} "
        f"(rate {_format_optional_number(deterministic.get('abstention_rate'))}) |",
        f"| LLM calls | {deterministic.get('llm_calls', 0)} |",
        f"| Samples with invalid citation markers | "
        f"{deterministic.get('samples_with_invalid_citations', 0)} |",
        f"| Invalid citation markers (total) | "
        f"{deterministic.get('invalid_citation_markers', 0)} |",
        f"| Average citations per answered sample | "
        f"{_format_optional_number(deterministic.get('avg_citations_per_answer'))} |",
        f"| Average total latency (ms) | "
        f"{_format_optional_number(deterministic.get('avg_total_latency_ms'), digits=2)} |",
        "",
    ]
    lines.extend(_ragas_subsection(generation.get("ragas")))
    return lines


def _ragas_subsection(ragas: Any) -> list[str]:
    lines = ["### RAGAS metrics (LLM-judged)", ""]
    if not isinstance(ragas, Mapping) or not ragas.get("evaluated"):
        reason = ""
        if isinstance(ragas, Mapping) and ragas.get("reason"):
            reason = f" ({_inline(ragas['reason'], limit=80)})"
        lines.append(f"RAGAS metrics were not evaluated for this run{reason}.")
        lines.append("")
        return lines
    lines.append(
        "Metric kind: **llm_judged**. Scores depend on the evaluator model and are not "
        "directly comparable to deterministic metrics."
    )
    lines.append("")
    provenance = ragas.get("provenance")
    if isinstance(provenance, Mapping):
        bits: list[str] = []
        for key in (
            "adapter",
            "transport",
            "ragas_version",
            "evaluator_llm",
            "evaluator_embeddings",
        ):
            raw = provenance.get(key)
            value = "not recorded" if raw in (None, "") else _inline(raw, limit=64)
            bits.append(f"{key}={value}")
        lines.append("Evaluator provenance: " + ", ".join(bits) + ".")
        lines.append("")
    skipped = ragas.get("skipped_count")
    if isinstance(skipped, int) and not isinstance(skipped, bool) and skipped > 0:
        lines.append(f"Samples skipped for RAGAS (no retrieved contexts): {skipped}.")
        lines.append("")
    scores = ragas.get("scores") or {}
    if not scores:
        lines.append("No RAGAS scores were returned.")
        lines.append("")
        return lines
    lines.append("| Metric | Mean score |")
    lines.append("| --- | --- |")
    for name, value in scores.items():
        lines.append(f"| {_inline(name, limit=64)} | {_format_optional_number(value)} |")
    lines.append("")
    return lines


def render_report_markdown(
    *,
    run_id: str,
    status: str,
    dataset_name: str,
    dataset_version: str,
    config: Mapping[str, Any],
    results: Mapping[str, Any],
) -> str:
    """Render a concise Markdown report from stored config and results."""
    retrieval_cfg = config.get("retrieval") if isinstance(config.get("retrieval"), Mapping) else {}
    chunking_cfg = config.get("chunking") if isinstance(config.get("chunking"), Mapping) else {}
    generation_cfg = (
        config.get("generation") if isinstance(config.get("generation"), Mapping) else {}
    )
    dataset = results.get("dataset") if isinstance(results.get("dataset"), Mapping) else {}
    sample_count = dataset.get("sample_count", "n/a")
    ragas_cfg = config.get("ragas")
    ragas_requested = (
        "yes" if isinstance(ragas_cfg, Mapping) and ragas_cfg.get("requested") else "no"
    )
    lines: list[str] = [
        "# RAGForge Evaluation Report",
        "",
        f"- **Run ID:** {_inline(run_id, limit=64)}",
        f"- **Status:** {_inline(status, limit=32)}",
        f"- **Dataset:** {_inline(dataset_name)} (version {_inline(dataset_version, limit=64)})",
        f"- **Queries:** {_inline(sample_count, limit=16)}",
        f"- **Evaluation type:** {_inline(config.get('evaluation_type', 'n/a'), limit=32)}",
        f"- **Embedding:** {_inline(retrieval_cfg.get('embedding_provider', 'n/a'))} / "
        f"{_inline(retrieval_cfg.get('embedding_model', 'n/a'))} "
        f"(dimension {_inline(retrieval_cfg.get('embedding_dimension', 'n/a'), limit=16)})",
        f"- **Chunking:** {_inline(chunking_cfg.get('strategy', 'n/a'), limit=32)} "
        f"(chunk_size={_inline(chunking_cfg.get('chunk_size', 'n/a'), limit=16)}, "
        f"chunk_overlap={_inline(chunking_cfg.get('chunk_overlap', 'n/a'), limit=16)}, "
        f"tokenizer={_inline(chunking_cfg.get('tokenizer', 'n/a'), limit=32)})",
        f"- **Retrieval:** strategy={_inline(retrieval_cfg.get('strategy', 'n/a'), limit=32)}, "
        f"top_k={_inline(retrieval_cfg.get('top_k', 'n/a'), limit=16)}, "
        f"min_similarity={_inline(retrieval_cfg.get('min_similarity', 'none'), limit=32)}, "
        f"reranker={_inline(retrieval_cfg.get('reranker', 'n/a'), limit=32)}, "
        f"hybrid_candidate_k={_inline(retrieval_cfg.get('hybrid_candidate_k', 'n/a'), limit=16)}, "
        f"rrf_k={_inline(retrieval_cfg.get('rrf_k', 'n/a'), limit=16)}, "
        f"rerank_candidate_k={_inline(retrieval_cfg.get('rerank_candidate_k', 'n/a'), limit=16)}",
        f"- **Generation:** provider={_inline(generation_cfg.get('provider', 'n/a'))}, "
        f"model={_inline(generation_cfg.get('model', 'n/a'))}, "
        f"prompt_version={_inline(generation_cfg.get('prompt_version', 'n/a'), limit=32)}",
        f"- **RAGAS requested:** {ragas_requested}",
        f"- **Total latency (ms):** "
        f"{_format_optional_number(results.get('total_latency_ms'), digits=2)}",
        "",
    ]
    if ragas_requested == "yes" and isinstance(ragas_cfg, Mapping):
        judge_bits: list[str] = []
        for key in (
            "adapter",
            "transport",
            "ragas_version",
            "evaluator_llm",
            "evaluator_embeddings",
        ):
            raw = ragas_cfg.get(key)
            value = "not recorded" if raw in (None, "") else _inline(raw, limit=64)
            judge_bits.append(f"{key}={value}")
        lines.insert(-1, "- **RAGAS judge:** " + ", ".join(judge_bits))

    fake_parts: list[str] = []
    if str(retrieval_cfg.get("embedding_provider", "")).lower() == "fake":
        fake_parts.append("embedding")
    if generation_cfg and str(generation_cfg.get("provider", "")).lower() == "fake":
        fake_parts.append("generation")
    if fake_parts:
        lines.extend(
            [
                f"> Note: this run used the deterministic fake {' and '.join(fake_parts)} "
                "provider(s). Results are a repeatable pipeline smoke baseline, not a claim "
                "about semantic retrieval or answer quality.",
                "",
            ]
        )

    retrieval = results.get("retrieval")
    if isinstance(retrieval, Mapping):
        lines.extend(_retrieval_section(retrieval))
    generation = results.get("generation")
    if isinstance(generation, Mapping):
        lines.extend(_generation_section(generation))

    lines.extend(
        [
            "## Notes",
            "",
            "- Deterministic metrics are computed locally from labels and are reproducible for "
            "the recorded configuration.",
            "- LLM-judged RAGAS metrics (when present) are separated from deterministic signals. "
            "The run config records adapter/transport/package version and best-effort evaluator "
            "identity; verify evaluator requirements against the installed RAGAS version.",
            "- Do not claim quality improvements without comparable runs using the same dataset "
            "and configuration.",
            "",
        ]
    )
    return "\n".join(lines)
