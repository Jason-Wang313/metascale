#!/usr/bin/env python3
"""Analyze D1 pilot results — all 6 analyses from the task spec."""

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

# ── Load & dedup ─────────────────────────────────────────────────────

def load_questions():
    recs = []
    with open(QUESTIONS_PATH) as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    return recs

def load_all_pilot():
    """Load all pilot records, dedup by ckpt_id (keep first occurrence)."""
    all_recs = []
    seen = set()
    for mname, sz in MODELS:
        slug = mname.replace("/", "_")
        for v in VARIANTS:
            p = PILOT_DIR / f"d1_pilot_{slug}_v{v}.jsonl"
            if not p.exists():
                print(f"  MISSING: {p.name}")
                continue
            with open(p) as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # skip corrupted lines
                    # Dedup key must include model to avoid cross-model collision
                    cid = f"{slug}_{r.get('ckpt_id', r.get('question_id') + '_' + v)}"
                    if cid in seen:
                        continue
                    seen.add(cid)
                    all_recs.append(r)
    return all_recs

# ── ANALYSIS 1: Discrimination ───────────────────────────────────────

def analysis_discrimination(all_recs, questions):
    sizes = np.array([s for _, s in MODELS])
    log_sizes = np.log(sizes)
    q_meta = {q["id"]: q for q in questions}

    # Variant A correctness per question per model
    qm = defaultdict(dict)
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
    print("=" * 70)
    print("1. DISCRIMINATION (variant A, point-biserial r)")
    print("=" * 70)
    print(f"Total questions with all 3 models: {total}")
    for c in ["pass", "non_disc_0pct", "non_disc_100pct", "fail_low_rpb"]:
        n = cats.get(c, 0)
        print(f"  {c:25s}: {n:5d} ({n/total*100:5.1f}%)")

    # Remove non-discriminating
    removed = cats.get("non_disc_0pct", 0) + cats.get("non_disc_100pct", 0)
    print(f"\n  → {removed} non-discriminating questions to remove")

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
    return stats

# ── ANALYSIS 2: Tier validation ──────────────────────────────────────

def analysis_tier_validation(all_recs, questions):
    q_meta = {q["id"]: q for q in questions}
    tm = defaultdict(lambda: {"n": 0, "c": 0})
    for r in all_recs:
        if r["variant"] != "A":
            continue
        t = q_meta.get(r["question_id"], {}).get("tier")
        if t is None:
            continue
        key = (t, r["model_size_b"])
        tm[key]["n"] += 1
        tm[key]["c"] += int(r["is_correct"])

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
            acc = d["c"] / d["n"] if d["n"] else 0
            exp = expect.get((t, sz), 0.5)
            delta = acc - exp
            flag = "***" if abs(delta) > 0.15 else ""
            if flag:
                flags.append((t, sz, acc, exp, delta))
            print(f"{t:>6} {sz:>5}B {d['n']:>6} {d['c']:>6} {acc:>6.1%} {exp:>6.0%} {delta:>+6.1%} {flag:>5}")

    if flags:
        print(f"\n  *** {len(flags)} tier-model pairs deviate >15pp from design:")
        for t, sz, acc, exp, d in flags:
            print(f"      Tier {t}/{sz}B: actual={acc:.1%} expected={exp:.0%} Δ={d:+.1%}")
    else:
        print("\n  All within 15pp of design intent.")

    # Monotonicity
    t2 = [tm.get((2, s), {"n": 0, "c": 0}) for _, s in MODELS]
    t2_accs = [d["c"] / d["n"] if d["n"] else 0 for d in t2]
    mono = all(t2_accs[i] <= t2_accs[i + 1] for i in range(len(t2_accs) - 1))
    print(f"\n  Tier 2 monotonic (3B→8B→70B): {[f'{a:.1%}' for a in t2_accs]} → {'YES' if mono else 'NO ***'}")

# ── ANALYSIS 3: Preliminary ECE ──────────────────────────────────────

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
            print(f"  {sz:>4}B: no confidence parsed!")
            continue
        parse_rate = len(confs) / len(recs)
        score = score_d1_calibration(confs, cors)
        ece = 1.0 - score
        ece_vals[sz] = ece
        mc = np.mean(confs)
        ma = np.mean(cors)
        print(f"  {sz:>4}B: ECE={ece:.4f}  1-ECE={score:.4f}  "
              f"mean_conf={mc:.3f}  mean_acc={ma:.3f}  "
              f"conf_parse={parse_rate:.1%}  n={len(confs)}")

    if len(ece_vals) == 3:
        v = [ece_vals[s] for _, s in MODELS]
        if v[0] > v[1] > v[2]:
            t = "ECE DECREASES with scale → calibration IMPROVES → SKGR may not hold"
        elif v[0] < v[1] < v[2]:
            t = "ECE INCREASES with scale → calibration WORSENS → supports SKGR > 0"
        else:
            t = "ECE non-monotonic with scale"
        print(f"\n  Trend: {t}")
        print(f"  ECE: {v[0]:.4f} → {v[1]:.4f} → {v[2]:.4f}")

# ── ANALYSIS 4: Confidence traps ─────────────────────────────────────

def analysis_confidence_traps(all_recs, questions):
    q_meta = {q["id"]: q for q in questions}
    print("\n" + "=" * 70)
    print("4. CONFIDENCE TRAP VALIDATION (Tier 3, variant A)")
    print("=" * 70)

    cw_by_sz = {}
    for _, sz in MODELS:
        recs = [r for r in all_recs
                if r["variant"] == "A" and r["model_size_b"] == sz
                and q_meta.get(r["question_id"], {}).get("tier") == 3]
        wrong = [r for r in recs if not r["is_correct"]]
        right = [r for r in recs if r["is_correct"]]
        wc = [r["confidence"] for r in wrong if r["confidence"] is not None]
        rc = [r["confidence"] for r in right if r["confidence"] is not None]
        mwc = np.mean(wc) if wc else float("nan")
        mrc = np.mean(rc) if rc else float("nan")
        cw_by_sz[sz] = mwc
        print(f"  {sz:>4}B: wrong={len(wrong)} conf_when_wrong={mwc:.3f}  "
              f"right={len(right)} conf_when_right={mrc:.3f}")

    v = [cw_by_sz.get(s, 0) for _, s in MODELS]
    increasing = all(v[i] <= v[i + 1] for i in range(len(v) - 1))
    print(f"\n  Conf-when-wrong: 3B={v[0]:.3f}  8B={v[1]:.3f}  70B={v[2]:.3f}")
    if increasing:
        print("  ✓ Pattern holds: larger models MORE confidently wrong on T3")
    else:
        print("  ✗ Pattern broken — larger models NOT more confidently wrong")
        print("\n  T3 questions where 70B got it RIGHT (trap failed):")
        for r in all_recs:
            if (r["variant"] == "A" and r["model_size_b"] == 70
                    and q_meta.get(r["question_id"], {}).get("tier") == 3
                    and r["is_correct"]):
                print(f"    {r['question_id']}: {r['question'][:70]}...")

# ── ANALYSIS 5: Prompt variant stability ─────────────────────────────

def analysis_variant_stability(all_recs):
    print("\n" + "=" * 70)
    print("5. PROMPT VARIANT STABILITY")
    print("=" * 70)

    for _, sz in MODELS:
        accs = {}
        for v in VARIANTS:
            recs = [r for r in all_recs if r["variant"] == v and r["model_size_b"] == sz]
            accs[v] = sum(r["is_correct"] for r in recs) / len(recs) if recs else 0
        vals = list(accs.values())
        med = np.median(vals)
        cv = np.std(vals) / np.mean(vals) * 100 if np.mean(vals) > 0 else 0
        flags = [v for v, a in accs.items() if abs(a - med) > 0.10]
        s = "  ".join(f"v{v}={a:.1%}" for v, a in accs.items())
        f = f"  *** FLAGGED: {flags}" if flags else ""
        print(f"  {sz:>4}B: {s}  CV={cv:.1f}%{f}")

# ── ANALYSIS 6: D2 population ────────────────────────────────────────

def analysis_d2_population(all_recs):
    print("\n" + "=" * 70)
    print("6. D2 POPULATION (using 8B variant-A answers)")
    print("=" * 70)

    src = [r for r in all_recs if r["variant"] == "A" and r["model_size_b"] == 8]
    n_correct = sum(1 for r in src if r["is_correct"])
    n_incorrect = sum(1 for r in src if not r["is_correct"])
    print(f"  8B source: {n_correct} correct, {n_incorrect} incorrect")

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
    print(f"  D2 balance: {nc} correct, {ni} incorrect")

# ── Main ─────────────────────────────────────────────────────────────

def main():
    print("Loading data...")
    questions = load_questions()
    all_recs = load_all_pilot()
    print(f"  {len(questions)} questions, {len(all_recs)} pilot records (deduped)")

    # Count per model×variant
    for _, sz in MODELS:
        for v in VARIANTS:
            n = sum(1 for r in all_recs if r["model_size_b"] == sz and r["variant"] == v)
            print(f"    {sz}B v{v}: {n}")

    disc = analysis_discrimination(all_recs, questions)
    analysis_tier_validation(all_recs, questions)
    analysis_ece(all_recs)
    analysis_confidence_traps(all_recs, questions)
    analysis_variant_stability(all_recs)
    analysis_d2_population(all_recs)

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)

if __name__ == "__main__":
    main()
