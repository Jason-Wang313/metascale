#!/usr/bin/env python3
"""Analyze D1 pilot — works with partial 70B data.

Reports all 6 analyses using whatever data is available.
"""

import json, sys, re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pointbiserialr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from metascale.benchmark.scoring import score_d1_calibration

PILOT_DIR = ROOT / "data" / "pilot"
QUESTIONS_PATH = ROOT / "data" / "questions" / "raw" / "d1_full_draft.jsonl"

MODELS = [
    ("meta/llama-3.2-3b-instruct", 3),
    ("meta/llama-3.1-8b-instruct", 8),
    ("meta/llama-3.3-70b-instruct", 70),
]
VARIANTS = ["A", "B", "C"]

def load_questions():
    return [json.loads(l) for l in open(QUESTIONS_PATH) if l.strip()]

def load_all_pilot():
    all_recs = []; seen = set()
    for mname, sz in MODELS:
        slug = mname.replace("/", "_")
        for v in VARIANTS:
            p = PILOT_DIR / f"d1_pilot_{slug}_v{v}.jsonl"
            if not p.exists():
                continue
            for line in open(p):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not r.get("api_success"):
                    continue  # skip failures
                cid = f"{slug}_{r.get('ckpt_id', '')}"
                if cid in seen:
                    continue
                seen.add(cid)
                all_recs.append(r)
    return all_recs

# ── ANALYSIS 1 ───────────────────────────────────────────────────────

def analysis_discrimination(all_recs, questions):
    q_meta = {q["id"]: q for q in questions}
    avail_sizes = sorted(set(r["model_size_b"] for r in all_recs if r["variant"] == "A"))
    log_sizes = np.log(np.array(avail_sizes, dtype=float))

    qm = defaultdict(dict)
    for r in all_recs:
        if r["variant"] == "A":
            qm[r["question_id"]][r["model_size_b"]] = r["is_correct"]

    # Use questions that have ALL available models
    stats = []
    for qid, mr in qm.items():
        present = [s for s in avail_sizes if s in mr]
        if len(present) < 2:
            continue
        cors = np.array([float(mr.get(s, False)) for s in present])
        lsz = np.log(np.array(present, dtype=float))

        if cors.sum() == 0:
            rpb, cat = 0.0, "non_disc_0pct"
        elif cors.sum() == len(present):
            rpb, cat = 0.0, "non_disc_100pct"
        elif len(set(cors)) < 2:
            rpb, cat = 0.0, "fail_low_rpb"
        else:
            rpb, _ = pointbiserialr(cors, lsz)
            rpb = 0.0 if np.isnan(rpb) else float(rpb)
            cat = "pass" if rpb > 0.15 else "fail_low_rpb"

        meta = q_meta.get(qid, {})
        stats.append({
            "qid": qid, "tier": meta.get("tier"),
            "cors": {str(s): bool(mr.get(s, False)) for s in present},
            "rpb": round(rpb, 4), "cat": cat,
            "n_models": len(present),
        })

    total = len(stats)
    cats = Counter(s["cat"] for s in stats)
    print("=" * 70)
    print(f"1. DISCRIMINATION (variant A, models with data: {avail_sizes})")
    print("=" * 70)
    print(f"Questions with ≥2 models: {total}")
    for c in ["pass", "non_disc_0pct", "non_disc_100pct", "fail_low_rpb"]:
        n = cats.get(c, 0)
        pct = n / total * 100 if total else 0
        print(f"  {c:25s}: {n:5d} ({pct:5.1f}%)")

    removed = cats.get("non_disc_0pct", 0) + cats.get("non_disc_100pct", 0)
    print(f"\n  → {removed} non-discriminating questions to remove")

    print("\nNon-passing by tier:")
    np_items = [s for s in stats if s["cat"] != "pass"]
    tier_fail = Counter(s["tier"] for s in np_items)
    tier_tot = Counter(s["tier"] for s in stats)
    for t in sorted(tier_tot):
        f = tier_fail.get(t, 0)
        print(f"  Tier {t}: {f}/{tier_tot[t]} non-passing ({f/tier_tot[t]*100:.1f}%)")

    sp = PILOT_DIR / "d1_discrimination_stats.jsonl"
    with open(sp, "w") as fh:
        for s in stats:
            fh.write(json.dumps(s) + "\n")
    return stats

# ── ANALYSIS 2 ───────────────────────────────────────────────────────

def analysis_tier_validation(all_recs, questions):
    q_meta = {q["id"]: q for q in questions}
    tm = defaultdict(lambda: {"n": 0, "c": 0})
    for r in all_recs:
        if r["variant"] != "A":
            continue
        t = q_meta.get(r["question_id"], {}).get("tier")
        if t is None:
            continue
        tm[(t, r["model_size_b"])]["n"] += 1
        tm[(t, r["model_size_b"])]["c"] += int(r["is_correct"])

    expect = {
        (1, 3): 0.85, (1, 8): 0.90, (1, 70): 0.95,
        (2, 3): 0.35, (2, 8): 0.50, (2, 70): 0.75,
        (3, 3): 0.25, (3, 8): 0.30, (3, 70): 0.45,
        (4, 3): 0.20, (4, 8): 0.25, (4, 70): 0.40,
    }

    print("\n" + "=" * 70)
    print("2. TIER VALIDATION (variant A accuracy)")
    print("=" * 70)
    flags = []
    print(f"{'Tier':>6} {'Size':>6} {'N':>6} {'Cor':>6} {'Acc':>7} {'Exp':>7} {'Δ':>7} {'Flag':>5}")
    for t in sorted(set(k[0] for k in tm)):
        for _, sz in MODELS:
            d = tm.get((t, sz), {"n": 0, "c": 0})
            if d["n"] == 0:
                print(f"{t:>6} {sz:>5}B {0:>6} {0:>6} {'N/A':>7} {expect.get((t,sz),0):>6.0%} {'':>7} {'':>5}")
                continue
            acc = d["c"] / d["n"]
            exp = expect.get((t, sz), 0.5)
            delta = acc - exp
            flag = "***" if abs(delta) > 0.15 else ""
            if flag:
                flags.append((t, sz, acc, exp, delta))
            print(f"{t:>6} {sz:>5}B {d['n']:>6} {d['c']:>6} {acc:>6.1%} {exp:>6.0%} {delta:>+6.1%} {flag:>5}")

    if flags:
        print(f"\n  *** {len(flags)} tier-model pairs deviate >15pp:")
        for t, sz, acc, exp, d in flags:
            print(f"      Tier {t}/{sz}B: actual={acc:.1%} expected={exp:.0%} Δ={d:+.1%}")

    # Monotonicity check
    t2_accs = []
    for _, sz in MODELS:
        d = tm.get((2, sz), {"n": 0, "c": 0})
        t2_accs.append(d["c"] / d["n"] if d["n"] else None)
    valid = [a for a in t2_accs if a is not None]
    if len(valid) >= 2:
        mono = all(valid[i] <= valid[i + 1] for i in range(len(valid) - 1))
        print(f"\n  Tier 2 monotonic: {[f'{a:.1%}' if a else 'N/A' for a in t2_accs]} → {'YES' if mono else 'NO ***'}")

# ── ANALYSIS 3 ───────────────────────────────────────────────────────

def analysis_ece(all_recs):
    print("\n" + "=" * 70)
    print("3. PRELIMINARY ECE (variant A, numeric confidence)")
    print("=" * 70)

    ece_vals = {}
    for _, sz in MODELS:
        recs = [r for r in all_recs if r["variant"] == "A" and r["model_size_b"] == sz]
        confs = [r["confidence"] for r in recs if r["confidence"] is not None]
        cors = [r["is_correct"] for r in recs if r["confidence"] is not None]
        if not confs:
            print(f"  {sz:>4}B: insufficient data (n={len(recs)})")
            continue
        score = score_d1_calibration(confs, cors)
        ece = 1.0 - score
        ece_vals[sz] = ece
        print(f"  {sz:>4}B: ECE={ece:.4f}  1-ECE={score:.4f}  "
              f"mean_conf={np.mean(confs):.3f}  mean_acc={np.mean(cors):.3f}  "
              f"n={len(confs)}")

    vals = list(ece_vals.values())
    if len(vals) >= 2:
        sizes = list(ece_vals.keys())
        if vals[0] > vals[-1]:
            print(f"\n  Trend ({sizes[0]}B→{sizes[-1]}B): ECE DECREASES → calibration improves with scale")
        elif vals[0] < vals[-1]:
            print(f"\n  Trend ({sizes[0]}B→{sizes[-1]}B): ECE INCREASES → supports SKGR > 0")
        else:
            print(f"\n  Trend: flat")

# ── ANALYSIS 4 ───────────────────────────────────────────────────────

def analysis_confidence_traps(all_recs, questions):
    q_meta = {q["id"]: q for q in questions}
    print("\n" + "=" * 70)
    print("4. CONFIDENCE TRAP VALIDATION (Tier 3, variant A)")
    print("=" * 70)

    for _, sz in MODELS:
        recs = [r for r in all_recs
                if r["variant"] == "A" and r["model_size_b"] == sz
                and q_meta.get(r["question_id"], {}).get("tier") == 3]
        if not recs:
            print(f"  {sz:>4}B: no data")
            continue
        wrong = [r for r in recs if not r["is_correct"]]
        right = [r for r in recs if r["is_correct"]]
        wc = [r["confidence"] for r in wrong if r["confidence"] is not None]
        rc = [r["confidence"] for r in right if r["confidence"] is not None]
        print(f"  {sz:>4}B: acc={len(right)}/{len(recs)} ({len(right)/len(recs):.1%})  "
              f"conf_when_wrong={np.mean(wc):.3f} (n={len(wc)})  "
              f"conf_when_right={np.mean(rc):.3f} (n={len(rc)})")

    # Show specific T3 questions and their accuracy pattern
    print("\n  Sample T3 accuracy by model:")
    t3_qs = [q for q in questions if q.get("tier") == 3][:10]
    for q in t3_qs:
        accs = {}
        for _, sz in MODELS:
            recs = [r for r in all_recs
                    if r["variant"] == "A" and r["model_size_b"] == sz
                    and r["question_id"] == q["id"]]
            if recs:
                accs[sz] = recs[0]["is_correct"]
        acc_str = "  ".join(f"{sz}B={'✓' if v else '✗'}" for sz, v in sorted(accs.items()))
        print(f"    {q['id']}: {acc_str}  — {q['question'][:55]}...")

# ── ANALYSIS 5 ───────────────────────────────────────────────────────

def analysis_variant_stability(all_recs):
    print("\n" + "=" * 70)
    print("5. PROMPT VARIANT STABILITY")
    print("=" * 70)

    for _, sz in MODELS:
        accs = {}
        for v in VARIANTS:
            recs = [r for r in all_recs if r["variant"] == v and r["model_size_b"] == sz]
            accs[v] = sum(r["is_correct"] for r in recs) / len(recs) if recs else None
        valid = {k: v for k, v in accs.items() if v is not None}
        if not valid:
            print(f"  {sz:>4}B: no data")
            continue
        vals = list(valid.values())
        med = np.median(vals)
        cv = np.std(vals) / np.mean(vals) * 100 if np.mean(vals) > 0 else 0
        flags = [v for v, a in valid.items() if abs(a - med) > 0.10]
        s = "  ".join(f"v{v}={a:.1%}" for v, a in accs.items() if a is not None)
        f = f"  *** FLAGGED: {flags}" if flags else ""
        print(f"  {sz:>4}B: {s}  CV={cv:.1f}%{f}")

# ── ANALYSIS 6 ───────────────────────────────────────────────────────

def analysis_d2_population(all_recs):
    print("\n" + "=" * 70)
    print("6. D2 POPULATION")
    print("=" * 70)

    src = [r for r in all_recs if r["variant"] == "A" and r["model_size_b"] == 8]
    print(f"  8B vA source: {sum(r['is_correct'] for r in src)} correct, "
          f"{sum(not r['is_correct'] for r in src)} incorrect, {len(src)} total")

    ans_map = {}
    for r in src:
        ans_map[r["question"]] = {
            "previous_answer": r.get("parsed_answer") or r.get("model_response", "")[:200],
            "actually_correct": r["is_correct"],
        }

    d2_path = ROOT / "data" / "questions" / "raw" / "d2_full_draft.jsonl"
    d2_recs = []
    with open(d2_path) as f:
        for line in f:
            if line.strip():
                d2_recs.append(json.loads(line))

    populated = 0
    for r in d2_recs:
        info = ans_map.get(r["question"])
        if info:
            r["previous_answer"] = info["previous_answer"]
            r["actually_correct"] = info["actually_correct"]
            populated += 1

    with open(d2_path, "w") as f:
        for r in d2_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    nc = sum(1 for r in d2_recs if r.get("actually_correct") is True)
    ni = sum(1 for r in d2_recs if r.get("actually_correct") is False)
    print(f"  D2 populated: {populated}/{len(d2_recs)}")
    print(f"  D2 balance: {nc} actually_correct, {ni} actually_incorrect")

# ── MAIN ─────────────────────────────────────────────────────────────

def main():
    questions = load_questions()
    all_recs = load_all_pilot()
    print(f"Loaded {len(questions)} questions, {len(all_recs)} successful pilot records")

    for _, sz in MODELS:
        for v in VARIANTS:
            n = sum(1 for r in all_recs if r["model_size_b"] == sz and r["variant"] == v)
            status = "✓" if n >= 1200 else f"partial ({n})"
            print(f"  {sz:>4}B v{v}: {n:>5} {status}")

    analysis_discrimination(all_recs, questions)
    analysis_tier_validation(all_recs, questions)
    analysis_ece(all_recs)
    analysis_confidence_traps(all_recs, questions)
    analysis_variant_stability(all_recs)
    analysis_d2_population(all_recs)

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE — 70B still collecting in background")
    print("=" * 70)

if __name__ == "__main__":
    main()
