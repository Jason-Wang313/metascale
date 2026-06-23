"""CLI entry points for METASCALE.

Usage:  metascale <command> [options]

Commands per CLAUDE.md:
  evaluate  — run MSES evaluation for a model
  fit       — fit scaling laws to collected scores
  compare   — compare functional forms (BIC table)
  skgr      — compute Self-Knowledge Gap Growth Rate
  predict   — held-out family prediction (LOO)
  report    — generate summary report
"""

import asyncio
import json
from pathlib import Path

import click
import structlog

logger = structlog.get_logger()


@click.group()
def main() -> None:
    """METASCALE — Scaling Laws for Self-Knowledge in LLMs."""
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(20),
    )


# -----------------------------------------------------------------------
# evaluate
# -----------------------------------------------------------------------

@main.command()
@click.option("--model", required=True, help="Model identifier (e.g. meta/llama-3.2-1b-instruct)")
@click.option("--base-url", required=True, help="API base URL")
@click.option("--api-key", required=True, help="API key", envvar="NIM_API_KEY")
@click.option("--data-dir", default="data", type=click.Path(exists=True))
@click.option("--results-dir", default="results", type=click.Path())
@click.option("--dimensions", default=None, help="Comma-separated dimension codes (default: all)")
@click.option("--concurrency", default=32, type=int)
@click.option("--rpm", default=40, type=int, help="Rate limit (requests per minute)")
def evaluate(
    model: str,
    base_url: str,
    api_key: str,
    data_dir: str,
    results_dir: str,
    dimensions: str | None,
    concurrency: int,
    rpm: int,
) -> None:
    """Run MSES evaluation for a single model."""
    from metascale.api.client import APIConfig
    from metascale.benchmark.dimensions import DimensionCode
    from metascale.benchmark.mses import evaluate_model

    config = APIConfig(
        model=model,
        base_url=base_url,
        api_key=api_key,
        concurrency=concurrency,
        rpm_limit=rpm,
    )

    dim_list: list[DimensionCode] | None = None
    if dimensions:
        dim_list = [DimensionCode(d.strip()) for d in dimensions.split(",")]

    summaries = asyncio.run(
        evaluate_model(config, data_dir, results_dir, dim_list)
    )
    for s in summaries:
        click.echo(json.dumps(s))


# -----------------------------------------------------------------------
# fit
# -----------------------------------------------------------------------

@main.command()
@click.option("--scores-file", required=True, type=click.Path(exists=True),
              help="JSONL with model, size_b, dimension, score columns")
@click.option("--dimension", required=True, help="Dimension code to fit")
@click.option("--family", default=None, help="Filter to one model family")
@click.option("--output", default=None, type=click.Path(), help="Output JSON path")
def fit(scores_file: str, dimension: str, family: str | None, output: str | None) -> None:
    """Fit scaling laws to collected scores."""
    import numpy as np
    from metascale.analysis.scaling import compare_fits

    records = _load_jsonl(scores_file)
    records = [r for r in records if r.get("dimension") == dimension]
    if family:
        records = [r for r in records if r.get("family") == family]

    if len(records) < 3:
        click.echo(f"Need >= 3 data points, got {len(records)}", err=True)
        raise SystemExit(1)

    sizes = np.array([r["size_b"] for r in records])
    scores = np.array([r["score"] for r in records])

    results = compare_fits(sizes, scores)
    out = {}
    for name, fr in results.items():
        out[name] = {
            "params": fr.params,
            "bic": fr.bic,
            "sse": fr.sse,
            "converged": fr.converged,
        }

    text = json.dumps(out, indent=2)
    if output:
        Path(output).write_text(text)
    click.echo(text)


# -----------------------------------------------------------------------
# compare
# -----------------------------------------------------------------------

@main.command()
@click.option("--scores-file", required=True, type=click.Path(exists=True))
@click.option("--output", default=None, type=click.Path())
def compare(scores_file: str, output: str | None) -> None:
    """Compare functional forms across all dimensions (BIC table)."""
    import numpy as np
    from metascale.analysis.scaling import compare_fits

    records = _load_jsonl(scores_file)
    dims = sorted(set(r["dimension"] for r in records))

    rows: list[dict] = []
    for dim in dims:
        sub = [r for r in records if r["dimension"] == dim]
        if len(sub) < 3:
            continue
        sizes = np.array([r["size_b"] for r in sub])
        scores = np.array([r["score"] for r in sub])
        fits = compare_fits(sizes, scores)
        best_name = next(iter(fits))
        for name, fr in fits.items():
            rows.append({
                "dimension": dim,
                "model_form": name,
                "bic": round(fr.bic, 4),
                "sse": round(fr.sse, 6),
                "converged": fr.converged,
                "is_best": name == best_name,
            })

    text = json.dumps(rows, indent=2)
    if output:
        Path(output).write_text(text)
    click.echo(text)


# -----------------------------------------------------------------------
# skgr
# -----------------------------------------------------------------------

@main.command()
@click.option("--scores-file", required=True, type=click.Path(exists=True))
@click.option("--cap-dimension", required=True, help="Capability dimension code (e.g. d9_control)")
@click.option("--meta-dimension", required=True, help="Metacognitive dimension code")
@click.option("--family", default=None)
@click.option("--bootstrap", default=0, type=int, help="Number of bootstrap resamples (0=none)")
def skgr(
    scores_file: str,
    cap_dimension: str,
    meta_dimension: str,
    family: str | None,
    bootstrap: int,
) -> None:
    """Compute Self-Knowledge Gap Growth Rate."""
    import numpy as np
    from metascale.analysis.scaling import compute_skgr, fit_power_law

    records = _load_jsonl(scores_file)
    if family:
        records = [r for r in records if r.get("family") == family]

    cap_recs = [r for r in records if r["dimension"] == cap_dimension]
    meta_recs = [r for r in records if r["dimension"] == meta_dimension]

    cap_fit = fit_power_law(
        np.array([r["size_b"] for r in cap_recs]),
        np.array([r["score"] for r in cap_recs]),
    )
    meta_fit = fit_power_law(
        np.array([r["size_b"] for r in meta_recs]),
        np.array([r["score"] for r in meta_recs]),
    )

    alpha_cap = cap_fit.params.get("alpha", 0.0)
    alpha_meta = meta_fit.params.get("alpha", 0.0)
    gap = compute_skgr(alpha_cap, alpha_meta)

    result: dict = {
        "alpha_cap": alpha_cap,
        "alpha_meta": alpha_meta,
        "skgr": gap,
        "cap_converged": cap_fit.converged,
        "meta_converged": meta_fit.converged,
    }

    if bootstrap > 0:
        from metascale.analysis.bootstrap import bootstrap_scaling_exponent
        cap_ci = bootstrap_scaling_exponent(
            np.array([r["size_b"] for r in cap_recs]),
            np.array([r["score"] for r in cap_recs]),
            n_resamples=bootstrap,
        )
        meta_ci = bootstrap_scaling_exponent(
            np.array([r["size_b"] for r in meta_recs]),
            np.array([r["score"] for r in meta_recs]),
            n_resamples=bootstrap,
        )
        result["cap_ci"] = [cap_ci.ci_lower, cap_ci.ci_upper]
        result["meta_ci"] = [meta_ci.ci_lower, meta_ci.ci_upper]

    click.echo(json.dumps(result, indent=2))


# -----------------------------------------------------------------------
# predict
# -----------------------------------------------------------------------

@main.command()
@click.option("--scores-file", required=True, type=click.Path(exists=True))
@click.option("--dimension", required=True)
@click.option("--held-out-family", required=True, help="Family to hold out for LOO prediction")
def predict(scores_file: str, dimension: str, held_out_family: str) -> None:
    """Held-out family prediction (leave-one-out)."""
    import numpy as np
    from metascale.analysis.scaling import fit_power_law, power_law

    records = _load_jsonl(scores_file)
    records = [r for r in records if r["dimension"] == dimension]

    train = [r for r in records if r.get("family") != held_out_family]
    test = [r for r in records if r.get("family") == held_out_family]

    if len(train) < 3 or len(test) == 0:
        click.echo("Insufficient data for LOO prediction", err=True)
        raise SystemExit(1)

    train_fit = fit_power_law(
        np.array([r["size_b"] for r in train]),
        np.array([r["score"] for r in train]),
    )

    predictions = []
    for r in test:
        pred = float(power_law(
            np.array([r["size_b"]]),
            train_fit.params["A"],
            train_fit.params["alpha"],
            train_fit.params["L"],
        )[0])
        predictions.append({
            "model": r.get("model", ""),
            "size_b": r["size_b"],
            "actual": r["score"],
            "predicted": round(pred, 4),
            "error": round(r["score"] - pred, 4),
        })

    click.echo(json.dumps(predictions, indent=2))


# -----------------------------------------------------------------------
# report
# -----------------------------------------------------------------------

@main.command()
@click.option("--results-dir", default="results", type=click.Path(exists=True))
@click.option("--output", default=None, type=click.Path())
def report(results_dir: str, output: str | None) -> None:
    """Generate a summary report of all scored results."""
    results_path = Path(results_dir) / "scored"
    if not results_path.exists():
        click.echo("No scored results found", err=True)
        raise SystemExit(1)

    all_files = sorted(results_path.glob("**/*.jsonl"))
    summary: dict[str, dict] = {}
    for fp in all_files:
        records = _load_jsonl(str(fp))
        if not records:
            continue
        dim = records[0].get("dimension", fp.stem)
        model = records[0].get("model", "unknown")
        key = f"{model}/{dim}"
        total = len(records)
        parsed = sum(1 for r in records if r.get("parse_success", False))
        summary[key] = {
            "model": model,
            "dimension": dim,
            "total": total,
            "parsed": parsed,
            "parse_rate": round(parsed / total, 4) if total else 0,
        }

    text = json.dumps(summary, indent=2)
    if output:
        Path(output).write_text(text)
    click.echo(text)


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------

def _load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
