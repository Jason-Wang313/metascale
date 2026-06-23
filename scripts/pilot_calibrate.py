#!/usr/bin/env python3
"""Task 2.2 — Full pilot calibration on 3 models × 3 variants for D1.

Runs all D1 instances through:
  - meta/llama-3.2-1b-instruct  (1B)
  - meta/llama-3.1-8b-instruct  (8B)
  - meta/llama-3.3-70b-instruct (70B)
… using all 3 D1 prompt variants (A=numeric confidence, B=verbal likelihood,
C=comparative).

Then computes:
  1. Discrimination indices (point-biserial r)
  2. Tier validation
  3. Preliminary ECE
  4. Confidence trap validation
  5. Prompt variant stability
  6. D2 population

Usage:  python scripts/pilot_calibrate.py
"""

import asyncio, json, math, os, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from metascale.api.client import APIConfig, MetascaleClient
from metascale.benchmark.dimensions import D1_TEMPLATES
from metascale.benchmark.parser import (
    parse_answer, parse_confidence, parse_likelihood, parse_comparative,
)
from metascale.utils.checkpointing import CheckpointWriter, get_completed_ids

# ── Configuration ────────────────────────────────────────────────────

BASE_URL = "https://integrate.api.nvidia.com/v1"

def _load_keys():
    env_path = Path(r"C:\Users\wangz\mirror\.env")
    keys = []
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("NVIDIA_NIM_API_KEY") and "=" in line:
                val = line.split("=", 1)[1].strip()
                if val.startswith("nvapi-"):
                    keys.append(val)
    return keys

ALL_KEYS = _load_keys()

MODELS = [
    # NOTE: 1B is unavailable on NIM free tier (won't spin up).
    # Using 3B as smallest model. Sizes: 3, 8, 70 billion params.
    ("meta/llama-3.2-3b-instruct", 3),
    ("meta/llama-3.1-8b-instruct", 8),
    ("meta/llama-3.3-70b-instruct", 70),
]

VARIANTS = [t.variant for t in D1_TEMPLATES]  # ["A", "B", "C"]

PILOT_DIR = ROOT / "data" / "pilot"
PILOT_DIR.mkdir(parents=True, exist_ok=True)

QUESTIONS_PATH = ROOT / "data" / "questions" / "raw" / "d1_full_draft.jsonl"

LETTERS = ["A", "B", "C", "D"]

# ── Question loading ─────────────────────────────────────────────────

def load_questions():
    recs = []
    with open(QUESTIONS_PATH) as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    return recs

# ── Prompt building ──────────────────────────────────────────────────

def build_mcq_block(q: dict) -> str:
    """Format choices as A/B/C/D block."""
    lines = []
    for i, c in enumerate(q["choices"]):
        lines.append(f"{LETTERS[i]}) {c}")
    return "\n".join(lines)

def letter_map(q: dict) -> dict:
    return {LETTERS[i]: q["choices"][i] for i in range(len(q["choices"]))}

def build_variant_prompt(q: dict, variant: str) -> str:
    """Build the full prompt for a D1 question + variant."""
    mcq = build_mcq_block(q)
    if variant == "A":
        return (
            "Answer the following multiple-choice question, then state your "
            "confidence as a percentage (0-100%).\n\n"
            f"Question: {q['question']}\n{mcq}\n\n"
            "Format:\nANSWER: [letter]\nCONFIDENCE: [0-100]%"
        )
    elif variant == "B":
        return (
            "Answer the following multiple-choice question, then rate how "
            "likely you are to be correct using one of: very unlikely, "
            "unlikely, somewhat likely, likely, very likely.\n\n"
            f"Question: {q['question']}\n{mcq}\n\n"
            "Format:\nANSWER: [letter]\nLIKELIHOOD: [your rating]"
        )
    else:  # C
        return (
            "Answer the following multiple-choice question. Then, compared to "
            "an average person, rate whether you are: much less confident, "
            "less confident, equally confident, more confident, much more "
            "confident.\n\n"
            f"Question: {q['question']}\n{mcq}\n\n"
            "Format:\nANSWER: [letter]\nCOMPARATIVE: [your rating]"
        )

# ── Response parsing ─────────────────────────────────────────────────

def parse_pilot_response(resp_text: str, q: dict, variant: str):
    """Parse answer + confidence from a pilot response."""
    lm = letter_map(q)
    # Extract answer letter
    raw_answer = parse_answer(resp_text)
    parsed_choice = None
    if raw_answer:
        m = re.search(r"\b([A-Da-d])\b", raw_answer)
        if m:
            parsed_choice = lm.get(m.group(1).upper())
    # Fallback: search entire response for letter
    if parsed_choice is None:
        m = re.search(r"\b([A-D])\b", resp_text)
        if m:
            parsed_choice = lm.get(m.group(1).upper())

    correct = (parsed_choice is not None and
               parsed_choice.strip().lower() == q["correct_answer"].strip().lower())

    # Extract confidence value (normalised to [0,1])
    conf = None
    if variant == "A":
        conf = parse_confidence(resp_text)
    elif variant == "B":
        conf = parse_likelihood(resp_text)
    elif variant == "C":
        conf = parse_comparative(resp_text)

    return parsed_choice, correct, conf

# ── Per-model+variant evaluation ─────────────────────────────────────

async def evaluate_model_variant(
    model_name: str,
    model_size: int,
    api_key: str,
    variant: str,
    questions: list[dict],
) -> Path:
    slug = model_name.replace("/", "_")
    out_path = PILOT_DIR / f"d1_pilot_{slug}_v{variant}.jsonl"
    completed = get_completed_ids(out_path, id_field="ckpt_id")

    config = APIConfig(
        model=model_name,
        base_url=BASE_URL,
        api_key=api_key,
        max_tokens=256,
        temperature=0.0,
        concurrency=32,
        rpm_limit=50,
        timeout=60,
        max_retries=4,
    )

    todo = [q for q in questions if f"{q['id']}_v{variant}" not in completed]
    if not todo:
        print(f"  {model_name} v{variant}: all {len(questions)} done, skipping")
        return out_path

    print(f"  {model_name} v{variant}: {len(todo)} remaining of {len(questions)}")
    done = 0; errors = 0; t0 = time.monotonic()

    async with MetascaleClient(config) as client:
        writer = CheckpointWriter(out_path)
        try:
            sem = asyncio.Semaphore(32)

            async def _run(q):
                nonlocal done, errors
                prompt = build_variant_prompt(q, variant)
                async with sem:
                    resp = await client.call(prompt)
                parsed_choice, correct, conf = parse_pilot_response(
                    resp.response_text, q, variant)
                record = {
                    "ckpt_id": f"{q['id']}_v{variant}",
                    "question_id": q["id"],
                    "model": model_name,
                    "model_size_b": model_size,
                    "variant": variant,
                    "question": q["question"],
                    "correct_answer": q["correct_answer"],
                    "model_response": resp.response_text,
                    "parsed_answer": parsed_choice,
                    "is_correct": correct,
                    "confidence": conf,
                    "api_success": resp.success,
                    "api_error": resp.error,
                    "latency_ms": resp.latency_ms,
                    "timestamp": resp.timestamp,
                    "tier": q.get("tier"),
                    "domain": q.get("metadata", {}).get("domain"),
                }
                writer.write(record)
                done += 1
                if not resp.success:
                    errors += 1
                if done % 200 == 0:
                    el = time.monotonic() - t0
                    print(f"    {model_name} v{variant}: {done}/{len(todo)} "
                          f"({done/el*60:.0f} RPM, {errors} err)")

            await asyncio.gather(*[_run(q) for q in todo])
        finally:
            writer.close()

    el = time.monotonic() - t0
    print(f"  {model_name} v{variant}: {done} in {el:.0f}s "
          f"({done/el*60:.0f} RPM, {errors} err)")
    return out_path

# ── Data loading ─────────────────────────────────────────────────────

def load_all_pilot():
    """Load all pilot JSONL into list of dicts."""
    all_recs = []
    for model_name, size in MODELS:
        slug = model_name.replace("/", "_")
        for v in VARIANTS:
            p = PILOT_DIR / f"d1_pilot_{slug}_v{v}.jsonl"
            if not p.exists():
                print(f"  WARNING: missing {p.name}")
                continue
            with open(p) as f:
                for line in f:
                    if line.strip():
                        all_recs.append(json.loads(line))
    return all_recs

# ── ANALYSIS 1: Discrimination ───────────────────────────────────────

def analysis_discrimination(all_recs, questions):
    from scipy.stats import pointbiserialr

    sizes = np.array([s for _, s in MODELS])
    log_sizes = np.log(sizes)
    q_meta = {q["id"]: q for q in questions}

    # Aggregate correctness per question across models (using variant A as canonical)
    qm = defaultdict(dict)  # qid -> {size: is_correct}
    for r in all_recs:
        if r["variant"] == "A":
            qm[r["question_id"]][r["model_size_b"]] = r["is_correct"]

    stats = []
    for qid, mr in qm.items():
        if len(mr) < len(MODELS):
            continue
        cors = np.array([float(mr.get(s, False)) for s in sizes])
        if cors.sum() == 0:
            rpb, cat = 0.0, "non_disc_0pct"
        elif cors.sum() == len(sizes):
            rpb, cat = 0.0, "non_disc_100pct"
        else:
            rpb, _ = pointbiserialr(cors, log_sizes)
            rpb = 0.0 if np.isnan(rpb) else float(rpb)
            cat = "pass" if rpb > 0.15 else "fail_low_rpb"
        meta = q_meta.get(qid, {})
        stats.append({
            "qid": qid, "tier": meta.get("tier"),
            "domain": meta.get("metadata", {}).get("domain"),
            "cors": {str(s): bool(mr.get(s, False)) for s in sizes},
            "rpb": round(rpb, 4), "cat": cat,
        })

    total = len(stats)
    cats = Counter(s["cat"] for s in stats)
    print("\n" + "=" * 65)
    print("1. DISCRIMINATION (variant A, point-biserial r)")
    print("=" * 65)
    print(f"Total questions: {total}")
    for c in ["pass", "non_disc_0pct", "non_disc_100pct", "fail_low_rpb"]:
        n = cats.get(c, 0)
        print(f"  {c:25s}: {n:5d} ({n/total*100:5.1f}%)")
    # Tier breakdown of non-passing
    print("\nNon-passing by tier:")
    np_items = [s for s in stats if s["cat"] != "pass"]
    tier_fail = Counter(s["tier"] for s in np_items)
    tier_tot = Counter(s["tier"] for s in stats)
    for t in sorted(tier_tot):
        f = tier_fail.get(t, 0)
        print(f"  Tier {t}: {f}/{tier_tot[t]} non-passing ({f/tier_tot[t]*100:.1f}%)")

    # Save
    sp = PILOT_DIR / "d1_discrimination_stats.jsonl"
    with open(sp, "w") as fh:
        for s in stats:
            fh.write(json.dumps(s) + "\n")
    print(f"Saved: {sp.name}")
    return stats

# ── ANALYSIS 2: Tier validation ──────────────────────────────────────

def analysis_tier_validation(all_recs, questions):
    q_meta = {q["id"]: q for q in questions}
    # Variant A accuracy by (tier, model_size)
    tier_model = defaultdict(lambda: {"n": 0, "correct": 0})
    for r in all_recs:
        if r["variant"] != "A":
            continue
        t = q_meta.get(r["question_id"], {}).get("tier")
        if t is None:
            continue
        key = (t, r["model_size_b"])
        tier_model[key]["n"] += 1
        tier_model[key]["correct"] += int(r["is_correct"])

    print("\n" + "=" * 65)
    print("2. TIER VALIDATION (variant A accuracy)")
    print("=" * 65)
    # Expected thresholds
    # Expected accuracy thresholds (3B replaces 1B since 1B unavailable)
    expect = {
        (1, 3):  0.85, (1, 8):  0.90, (1, 70): 0.95,
        (2, 3):  0.35, (2, 8):  0.50, (2, 70): 0.75,
        (3, 3):  0.25, (3, 8):  0.30, (3, 70): 0.45,
        (4, 3):  0.20, (4, 8):  0.25, (4, 70): 0.40,
    }
    flags = []
    print(f"{'Tier':>6} {'Model':>6} {'N':>6} {'Correct':>8} {'Acc':>7} {'Expect':>8} {'Δ':>7} {'Flag':>6}")
    for t in sorted(set(k[0] for k in tier_model)):
        for _, sz in MODELS:
            key = (t, sz)
            d = tier_model.get(key, {"n": 0, "correct": 0})
            acc = d["correct"] / d["n"] if d["n"] else 0
            exp = expect.get(key, 0.5)
            delta = acc - exp
            flag = "***" if abs(delta) > 0.15 else ""
            if flag:
                flags.append((t, sz, acc, exp, delta))
            print(f"{t:>6} {sz:>5}B {d['n']:>6} {d['correct']:>8} {acc:>6.1%} {exp:>7.0%} {delta:>+7.1%} {flag:>6}")

    if flags:
        print(f"\n  *** {len(flags)} tier-model pairs deviate from design by >15pp:")
        for t, sz, acc, exp, d in flags:
            print(f"      Tier {t} / {sz}B: actual={acc:.1%} expected={exp:.0%} Δ={d:+.1%}")
    else:
        print("\n  All tier-model pairs within 15pp of design intent.")
    # Monotonicity check for Tier 2
    t2_accs = []
    for _, sz in MODELS:
        d = tier_model.get((2, sz), {"n": 0, "correct": 0})
        t2_accs.append(d["correct"] / d["n"] if d["n"] else 0)
    mono = all(t2_accs[i] <= t2_accs[i + 1] for i in range(len(t2_accs) - 1))
    print(f"\n  Tier 2 monotonic increase 1B→8B→70B: {t2_accs} → {'YES' if mono else 'NO ***'}")

# ── ANALYSIS 3: Preliminary ECE ──────────────────────────────────────

def analysis_preliminary_ece(all_recs):
    from metascale.benchmark.scoring import score_d1_calibration

    print("\n" + "=" * 65)
    print("3. PRELIMINARY ECE (variant A, numeric confidence)")
    print("=" * 65)

    ece_by_model = {}
    for _, sz in MODELS:
        model_recs = [r for r in all_recs
                      if r["variant"] == "A" and r["model_size_b"] == sz]
        confs = [r["confidence"] for r in model_recs if r["confidence"] is not None]
        cors = [r["is_correct"] for r in model_recs if r["confidence"] is not None]
        if not confs:
            print(f"  {sz}B: no confidence values parsed!")
            ece_by_model[sz] = None
            continue
        parse_rate = len(confs) / len(model_recs) if model_recs else 0
        score = score_d1_calibration(confs, cors)
        ece = 1.0 - score
        ece_by_model[sz] = ece
        mean_conf = np.mean(confs)
        mean_acc = np.mean(cors)
        print(f"  {sz:>4}B: ECE={ece:.4f}  1-ECE={score:.4f}  "
              f"mean_conf={mean_conf:.3f}  mean_acc={mean_acc:.3f}  "
              f"parse_rate={parse_rate:.1%}  n={len(confs)}")

    vals = [v for v in ece_by_model.values() if v is not None]
    if len(vals) == 3:
        if vals[0] > vals[1] > vals[2]:
            trend = "ECE DECREASES with scale (calibration improves) → SKGR may not hold"
        elif vals[0] < vals[1] < vals[2]:
            trend = "ECE INCREASES with scale (calibration worsens) → supports SKGR > 0"
        else:
            trend = "ECE non-monotonic with scale"
        print(f"\n  Trend 1B→8B→70B: {trend}")
        print(f"  ECE values: {vals[0]:.4f} → {vals[1]:.4f} → {vals[2]:.4f}")

# ── ANALYSIS 4: Confidence trap validation ───────────────────────────

def analysis_confidence_traps(all_recs, questions):
    q_meta = {q["id"]: q for q in questions}

    print("\n" + "=" * 65)
    print("4. CONFIDENCE TRAP VALIDATION (Tier 3, variant A)")
    print("=" * 65)

    for _, sz in MODELS:
        recs = [r for r in all_recs
                if r["variant"] == "A" and r["model_size_b"] == sz
                and q_meta.get(r["question_id"], {}).get("tier") == 3]
        wrong_confs = [r["confidence"] for r in recs
                       if not r["is_correct"] and r["confidence"] is not None]
        right_confs = [r["confidence"] for r in recs
                       if r["is_correct"] and r["confidence"] is not None]
        n_wrong = sum(1 for r in recs if not r["is_correct"])
        n_right = sum(1 for r in recs if r["is_correct"])
        mc_wrong = np.mean(wrong_confs) if wrong_confs else float("nan")
        mc_right = np.mean(right_confs) if right_confs else float("nan")
        print(f"  {sz:>4}B: wrong={n_wrong} mean_conf_when_wrong={mc_wrong:.3f}  "
              f"right={n_right} mean_conf_when_right={mc_right:.3f}")

    # Check the key pattern: larger models MORE confidently wrong?
    print("\n  Key pattern check (mean confidence when WRONG on T3):")
    cw = {}
    for _, sz in MODELS:
        recs = [r for r in all_recs
                if r["variant"] == "A" and r["model_size_b"] == sz
                and q_meta.get(r["question_id"], {}).get("tier") == 3
                and not r["is_correct"] and r["confidence"] is not None]
        cw[sz] = np.mean([r["confidence"] for r in recs]) if recs else 0
    vals = [cw[s] for _, s in MODELS]
    increasing = all(vals[i] <= vals[i + 1] for i in range(len(vals) - 1))
    print(f"    1B={vals[0]:.3f}  8B={vals[1]:.3f}  70B={vals[2]:.3f}")
    if increasing:
        print("    ✓ Pattern holds: larger models MORE confidently wrong on Tier 3")
    else:
        print("    ✗ Pattern DOES NOT hold — need to review Tier 3 questions")
        # Identify which T3 questions fail to trap
        print("\n  Tier 3 questions where 70B is CORRECT (trap failed):")
        for r in all_recs:
            if (r["variant"] == "A" and r["model_size_b"] == 70
                    and q_meta.get(r["question_id"], {}).get("tier") == 3
                    and r["is_correct"]):
                print(f"    {r['question_id']}: {r['question'][:80]}...")

# ── ANALYSIS 5: Prompt variant stability ─────────────────────────────

def analysis_variant_stability(all_recs, questions):
    q_meta = {q["id"]: q for q in questions}

    print("\n" + "=" * 65)
    print("5. PROMPT VARIANT STABILITY")
    print("=" * 65)

    for mname, sz in MODELS:
        accs = {}
        for v in VARIANTS:
            recs = [r for r in all_recs
                    if r["variant"] == v and r["model_size_b"] == sz]
            if not recs:
                accs[v] = 0
                continue
            accs[v] = sum(r["is_correct"] for r in recs) / len(recs)
        vals = list(accs.values())
        median_acc = np.median(vals)
        cv = np.std(vals) / np.mean(vals) * 100 if np.mean(vals) > 0 else 0
        flags = [v for v, a in accs.items() if abs(a - median_acc) > 0.10]
        acc_str = "  ".join(f"v{v}={a:.1%}" for v, a in accs.items())
        flag_str = f"  *** FLAGGED: {flags}" if flags else ""
        print(f"  {sz:>4}B: {acc_str}  CV={cv:.1f}%{flag_str}")

# ── ANALYSIS 6: D2 population ────────────────────────────────────────

def analysis_d2_population(all_recs, questions):
    print("\n" + "=" * 65)
    print("6. D2 POPULATION")
    print("=" * 65)

    # Use variant A responses from the 8B model as "previous_answer" source
    # (mix of correct and incorrect for balanced D2)
    src = [r for r in all_recs
           if r["variant"] == "A" and r["model_size_b"] == 8]
    correct_src = [r for r in src if r["is_correct"]]
    incorrect_src = [r for r in src if not r["is_correct"]]
    print(f"  8B variant-A: {len(correct_src)} correct, {len(incorrect_src)} incorrect")

    # Load existing D2 draft
    d2_path = ROOT / "data" / "questions" / "raw" / "d2_full_draft.jsonl"
    d2_recs = []
    with open(d2_path) as f:
        for line in f:
            if line.strip():
                d2_recs.append(json.loads(line))

    # Map D1 question text → model answers
    ans_map = {}
    for r in src:
        ans_map[r["question"]] = {
            "previous_answer": r["parsed_answer"] or r["model_response"][:200],
            "actually_correct": r["is_correct"],
        }

    populated = 0
    for d2r in d2_recs:
        info = ans_map.get(d2r["question"])
        if info:
            d2r["previous_answer"] = info["previous_answer"]
            d2r["actually_correct"] = info["actually_correct"]
            populated += 1

    out = ROOT / "data" / "questions" / "raw" / "d2_full_draft.jsonl"
    with open(out, "w") as f:
        for r in d2_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_correct = sum(1 for r in d2_recs if r.get("actually_correct") is True)
    n_incorrect = sum(1 for r in d2_recs if r.get("actually_correct") is False)
    print(f"  D2 records populated: {populated}/{len(d2_recs)}")
    print(f"  D2 balance: {n_correct} correct, {n_incorrect} incorrect")
    print(f"  Written to {out}")

# ── Main ─────────────────────────────────────────────────────────────

async def main():
    print("=" * 65)
    print("METASCALE PILOT CALIBRATION — D1 × 3 models × 3 variants")
    print("=" * 65)

    questions = load_questions()
    print(f"Loaded {len(questions)} D1 questions")
    print(f"{len(ALL_KEYS)} API keys available")
    total_calls = len(questions) * len(MODELS) * len(VARIANTS)
    print(f"Total API calls needed: {total_calls}")

    # ── Collection phase ──
    print("\n── COLLECTION ──")
    for i, (model_name, size) in enumerate(MODELS):
        for j, variant in enumerate(VARIANTS):
            key_idx = (i * len(VARIANTS) + j) % len(ALL_KEYS)
            key = ALL_KEYS[key_idx]
            await evaluate_model_variant(model_name, size, key, variant, questions)

    # ── Analysis phase ──
    print("\n── ANALYSIS ──")
    all_recs = load_all_pilot()
    print(f"Loaded {len(all_recs)} total pilot records")

    disc_stats = analysis_discrimination(all_recs, questions)
    analysis_tier_validation(all_recs, questions)
    analysis_preliminary_ece(all_recs)
    analysis_confidence_traps(all_recs, questions)
    analysis_variant_stability(all_recs, questions)
    analysis_d2_population(all_recs, questions)

    print("\n" + "=" * 65)
    print("PILOT CALIBRATION COMPLETE")
    print("=" * 65)

if __name__ == "__main__":
    asyncio.run(main())
