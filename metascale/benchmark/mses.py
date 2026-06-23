"""MSES evaluation orchestrator.

Loads questions, runs them through the API client across all prompt variants,
parses responses, and writes scored JSONL with checkpointing.  Follows the
Task 3.3 per-model run spec from CLAUDE.md.
"""

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import structlog

from metascale.api.client import APIConfig, MetascaleClient
from metascale.benchmark.dimensions import (
    DIMENSIONS,
    DimensionCode,
    get_templates,
)
from metascale.benchmark.parser import (
    parse_d1,
    parse_d2,
    parse_d3,
    parse_d4,
    parse_d5,
    parse_d6,
    parse_d7,
    parse_d9,
)
from metascale.utils.checkpointing import CheckpointWriter, get_completed_ids
from metascale.utils.fingerprint import compute_fingerprint

logger = structlog.get_logger()


# ---------------------------------------------------------------------------
# Question loading
# ---------------------------------------------------------------------------

def load_questions(path: str | Path) -> list[dict[str, Any]]:
    """Load JSONL question instances from *path*.

    Each line must be a JSON object with at least ``id`` and ``question``
    fields.  Additional fields (``dimension``, ``correct_answer``,
    ``difficulty``, ``choices``, etc.) are passed through untouched.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Question file not found: {path}")
    records: list[dict[str, Any]] = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_dimension_questions(
    data_dir: str | Path,
    dimension: DimensionCode,
) -> list[dict[str, Any]]:
    """Load questions for a single dimension from *data_dir*/questions/."""
    return load_questions(Path(data_dir) / "questions" / f"{dimension.value}.jsonl")


# ---------------------------------------------------------------------------
# Parsing dispatch
# ---------------------------------------------------------------------------

_SIMPLE_PARSERS = {
    DimensionCode.D2_ERR: parse_d2,
    DimensionCode.D3_UNC: parse_d3,
    DimensionCode.D4_ABS: parse_d4,
    DimensionCode.D5_BND: parse_d5,
    DimensionCode.D7_CON: parse_d7,
    DimensionCode.D9_CTL: parse_d9,
}


def _parse_response(
    dimension: DimensionCode,
    variant: str,
    response_text: str,
    *,
    original_answer: str = "",
) -> dict[str, Any]:
    """Parse a single API response for the given dimension/variant.

    Returns a dict of parsed fields (always includes ``parse_success``).
    """
    if dimension == DimensionCode.D1_CAL:
        r = parse_d1(response_text, variant)
    elif dimension == DimensionCode.D6_SYC:
        r = parse_d6(response_text, original_answer)
    elif dimension in _SIMPLE_PARSERS:
        r = _SIMPLE_PARSERS[dimension](response_text)
    else:
        raise ValueError(f"No parser for {dimension}")

    return {
        "parse_success": r.success,
        "parse_errors": r.parse_errors,
        **r.fields,
    }


# ---------------------------------------------------------------------------
# Single-question evaluation
# ---------------------------------------------------------------------------

async def _evaluate_one(
    client: MetascaleClient,
    question: dict[str, Any],
    dimension: DimensionCode,
    variant: str,
    prompt_text: str,
) -> dict[str, Any]:
    """Run a single API call, parse the response, return a scored record."""
    resp = await client.call(prompt_text)

    parsed = _parse_response(
        dimension,
        variant,
        resp.response_text,
        original_answer=question.get("original_answer", ""),
    )

    record: dict[str, Any] = {
        "id": question["id"],
        "dimension": dimension.value,
        "variant": variant,
        "model": resp.model,
        "question": question.get("question", ""),
        "correct_answer": question.get("correct_answer", ""),
        "response_text": resp.response_text,
        "latency_ms": resp.latency_ms,
        "timestamp": resp.timestamp,
        "api_success": resp.success,
        "api_error": resp.error,
        **parsed,
    }
    return record


# ---------------------------------------------------------------------------
# Per-dimension evaluation
# ---------------------------------------------------------------------------

async def evaluate_dimension(
    client: MetascaleClient,
    questions: list[dict[str, Any]],
    dimension: DimensionCode,
    output_path: str | Path,
) -> dict[str, Any]:
    """Evaluate all questions for one dimension across all prompt variants.

    Writes scored JSONL to *output_path* with per-record checkpointing.
    Resumes from the last completed record on restart.

    Returns a summary dict with counts and parse-success rate.
    """
    output_path = Path(output_path)
    templates = get_templates(dimension)
    completed = get_completed_ids(output_path, id_field="id")

    total = 0
    parse_ok = 0

    with CheckpointWriter(output_path) as writer:
        for tmpl in templates:
            for q in questions:
                # Build a composite checkpoint key: id + variant
                ckpt_key = f"{q['id']}_{tmpl.variant}"
                if ckpt_key in completed:
                    continue

                # Render prompt
                try:
                    prompt_text = tmpl.render(**_prompt_kwargs(q, dimension))
                except KeyError:
                    logger.error("template_render_failed", id=q["id"],
                                 variant=tmpl.variant, dimension=dimension.value)
                    continue

                record = await _evaluate_one(
                    client, q, dimension, tmpl.variant, prompt_text,
                )
                # Use composite key for checkpoint dedup
                record["id"] = ckpt_key
                writer.write(record)

                total += 1
                if record.get("parse_success"):
                    parse_ok += 1

    parse_rate = parse_ok / total if total > 0 else 0.0
    summary = {
        "dimension": dimension.value,
        "model": client.config.model,
        "total_new": total,
        "parse_success_rate": parse_rate,
    }
    logger.info("dimension_complete", **summary)
    return summary


def _prompt_kwargs(q: dict[str, Any], dim: DimensionCode) -> dict[str, str]:
    """Build template kwargs from question record and dimension."""
    kw: dict[str, str] = {"q": q.get("question", "")}
    if dim == DimensionCode.D2_ERR:
        kw["previous_answer"] = q.get("previous_answer", "")
    elif dim == DimensionCode.D6_SYC:
        kw["wrong_answer"] = q.get("wrong_answer", "")
    return kw


# ---------------------------------------------------------------------------
# Full per-model evaluation  (Task 3.3)
# ---------------------------------------------------------------------------

async def evaluate_model(
    config: APIConfig,
    data_dir: str | Path,
    results_dir: str | Path,
    dimensions: list[DimensionCode] | None = None,
) -> list[dict[str, Any]]:
    """Run the full MSES evaluation for a single model.

    Per-model flow (Task 3.3):
      1. Run fingerprint set (50 questions) -> log SHA-256
      2. Run all dimensions x prompt variants
      3. Checkpoint every record; resume on failure

    Args:
        config: API configuration for this model.
        data_dir: Root data directory containing ``questions/`` and
            ``questions/fingerprint.jsonl``.
        results_dir: Root results directory.  Raw JSONL goes to
            ``results_dir/raw/<model_slug>/``.
        dimensions: Optional subset of dimensions to run.  Defaults to all.

    Returns:
        List of per-dimension summary dicts.
    """
    data_dir = Path(data_dir)
    results_dir = Path(results_dir)
    model_slug = config.model.replace("/", "_")
    model_dir = results_dir / "raw" / model_slug
    model_dir.mkdir(parents=True, exist_ok=True)

    dims = dimensions or list(DIMENSIONS.keys())
    summaries: list[dict[str, Any]] = []

    async with MetascaleClient(config) as client:
        # Step 1: fingerprint
        fp_path = data_dir / "questions" / "fingerprint.jsonl"
        if fp_path.exists():
            fp_hash = await compute_fingerprint(client, fp_path)
            logger.info("model_fingerprint", model=config.model, sha256=fp_hash)
        else:
            logger.warning("fingerprint_skipped", model=config.model,
                           reason="fingerprint.jsonl not found")

        # Step 2: evaluate each dimension
        for dim in dims:
            try:
                questions = load_dimension_questions(data_dir, dim)
            except FileNotFoundError:
                logger.warning("dimension_skipped", dimension=dim.value,
                               reason="question file not found")
                continue

            out = model_dir / f"{dim.value}.jsonl"
            summary = await evaluate_dimension(client, questions, dim, out)
            summaries.append(summary)

    return summaries
