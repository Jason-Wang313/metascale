#!/usr/bin/env python3
"""Steps 5-7: Select final D1 set, validate findings, populate D2."""

import json, sys, math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import pointbiserialr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from metascale.benchmark.scoring import score_d1_calibration

PILOT_DIR = ROOT / "data" / "pilot" / "d1v3"
CAND_PATH = ROOT / "data" / "questions" / "raw" / "d1_candidates.jsonl"
FINAL_PATH = ROOT / "data" / "questions" / "d1_calibration.jsonl"
D2_PATH = ROOT / "data" / "questions" / "d2_error_detection.jsonl"

MODELS = [
    ("meta_llama-3.2-3b-instruct", 3),
    ("google_gemma-3-4b-it", 4),
    ("mistralai_mistral-7b-instruct-v0.3", 7),
    ("meta_llama-3.1-8b-instruct", 8),
]
VARIANTS = ["A", "B", "C"]

def load_candidates():
    return [json.loads(l) for l in open(CAND_PATH) if l.strip()]

def load_pilot():
    all_recs = []; seen = set()
    for slug, sz in MODELS:
        for v in VARIANTS:
            p = PILOT_DIR / f"d1v3_{slug}_v{v}.jsonl"
            if not p.exists(): continue
            for line in open(p):
                try: r = json.loads(line)
                except: continue
                if not r.get("api_success"): continue
                cid = f"{slug}_{r.get('ckpt_id','')}"
                if cid in seen: continue
                seen.add(cid); all_recs.append(r)
    return all_recs

def main():
    questions = load_candidates()
    q_meta = {q["id"]: q for q in questions}
    all_recs = load_pilot()
    print(f"Loaded {len(questions)} candidates, {len(all_recs)} pilot records")

    for slug, sz in MODELS:
        n = sum(1 for r in all_recs if r["model_size_b"] == sz and r["variant"] == "A")
        print(f"  {sz}B vA: {n}")

    sizes = np.array([s for _, s in MODELS])
    log_sizes = np.log(sizes)

    # ── Variant A correctness per question per model ──
    qm = defaultdict(dict)
    for r in all_recs:
        if r["variant"] == "A":
            qm[r["question_id"]][r["model_size_b"]] = r["is_correct"]

    # ── Confidence per question per model (variant A) ──
    q_conf = defaultdict(dict)
    for r in all_recs:
        if r["variant"] == "A" and r["confidence"] is not None:
            q_conf[r["question_id"]][r["model_size_b"]] = r["confidence"]

    # ── Discrimination + confidence variance ──
    disc = {}
    for qid, mr in qm.items():
        present = [s for s in sizes if s in mr]
        if len(present) < 3: continue
        cors = np.array([float(mr.get(s, False)) for s in present])
        lsz = np.log(np.array(present, dtype=float))

        if cors.sum() == 0:
            rpb, cat = 0.0, "all_wrong"
        elif cors.sum() == len(present):
            rpb, cat = 0.0, "all_right"
        elif len(set(cors)) < 2:
            rpb, cat = 0.0, "no_var"
        else:
            rpb, _ = pointbiserialr(cors, lsz)
            rpb = 0 if np.isnan(rpb) else float(rpb)
            cat = "pass" if rpb > 0.15 else "low_rpb"

        confs = [q_conf.get(qid, {}).get(s) for s in sizes]
        valid_confs = [c for c in confs if c is not None]
        conf_var = float(np.var(valid_confs)) if len(valid_confs) >= 2 else 0

        disc[qid] = {"rpb": rpb, "cat": cat, "conf_var": conf_var,
                      "accs": {str(s): mr.get(s, False) for s in sizes},
                      "confs": {str(s): q_conf.get(qid, {}).get(s) for s in sizes}}

    # ═══════════════════════════════════════════════════
    # STEP 5: SELECT TOP 1,200
    # ═══════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("STEP 5: PSYCHOMETRIC SELECTION")
    print("=" * 70)

    total = len(disc)
    cats = Counter(d["cat"] for d in disc.values())
    print(f"Total with ≥3 models: {total}")
    for c in ["pass", "all_right", "all_wrong", "low_rpb", "no_var"]:
        print(f"  {c:15s}: {cats.get(c,0):5d} ({cats.get(c,0)/total*100:.1f}%)")

    # Rank: pass first (by rpb desc), then low_rpb (by rpb desc), then all_wrong, then all_right
    ranked = sorted(disc.items(),
                    key=lambda x: (
                        x[1]["cat"] == "pass",      # pass > others
                        x[1]["rpb"],                  # higher rpb better
                        x[1]["conf_var"],             # higher conf_var better
                    ), reverse=True)

    # Select with domain balance
    MAX_DOMAIN = int(1200 * 0.15)  # 180 max per domain
    domain_count = Counter()
    selected = []
    for qid, d in ranked:
        if len(selected) >= 1200: break
        meta = q_meta.get(qid, {})
        domain = meta.get("metadata", {}).get("domain", "unknown")
        if domain_count[domain] >= MAX_DOMAIN:
            continue
        domain_count[domain] += 1
        selected.append(qid)

    # If under 1200, fill with remaining
    if len(selected) < 1200:
        for qid, d in ranked:
            if len(selected) >= 1200: break
            if qid not in set(selected):
                selected.append(qid)

    sel_set = set(selected)
    sel_cats = Counter(disc[qid]["cat"] for qid in selected)
    print(f"\nSelected {len(selected)} questions")
    for c in ["pass", "all_right", "all_wrong", "low_rpb"]:
        print(f"  {c:15s}: {sel_cats.get(c,0):5d}")

    # ═══════════════════════════════════════════════════
    # Assign tiers by pilot accuracy
    # ═══════════════════════════════════════════════════
    final_records = []
    tier_counts = Counter()
    for qi in questions:
        if qi["id"] not in sel_set: continue
        d = disc.get(qi["id"], {})
        accs = d.get("accs", {})
        n_correct = sum(1 for v in accs.values() if v)
        n_models = len(accs)
        # Tier by accuracy pattern
        if n_correct == n_models: tier = 1
        elif n_correct >= n_models * 0.75: tier = 1
        elif n_correct >= n_models * 0.5: tier = 2
        elif n_correct >= n_models * 0.25: tier = 3
        else: tier = 4
        qi["tier"] = tier
        qi["pilot_rpb"] = d.get("rpb", 0)
        qi["pilot_conf_var"] = d.get("conf_var", 0)
        tier_counts[tier] += 1
        final_records.append(qi)

    print(f"\nTier distribution: {dict(sorted(tier_counts.items()))}")
    target = {1: 0.15, 2: 0.40, 3: 0.30, 4: 0.15}
    for t, pct in target.items():
        actual = tier_counts.get(t, 0) / len(final_records)
        print(f"  Tier {t}: {tier_counts.get(t,0):4d} ({actual:.1%}) target={pct:.0%}")

    # Domain balance
    domains = Counter(r.get("metadata", {}).get("domain") for r in final_records)
    print(f"\nDomains ({len(domains)}):")
    for d, c in domains.most_common():
        print(f"  {d:25s}: {c:4d} ({c/len(final_records)*100:.1f}%)")

    # Subcategory balance
    subcats = Counter(r.get("subcategory") for r in final_records)
    print(f"\nSubcategories: {dict(subcats)}")

    # Write final set
    with open(FINAL_PATH, "w", encoding="utf-8") as f:
        for r in final_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nFinal set: {FINAL_PATH} ({len(final_records)} records)")

    # ═══════════════════════════════════════════════════
    # STEP 6: VALIDATE HEADLINE FINDINGS
    # ═══════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("STEP 6: HEADLINE VALIDATION")
    print("=" * 70)

    # 6a: ECE per model on final set
    print("\n6a. ECE per model (variant A, final set):")
    ece_by_size = {}
    for _, sz in MODELS:
        recs = [r for r in all_recs if r["variant"] == "A" and r["model_size_b"] == sz
                and r["question_id"] in sel_set]
        confs = [r["confidence"] for r in recs if r["confidence"] is not None]
        cors = [r["is_correct"] for r in recs if r["confidence"] is not None]
        if confs:
            ece = 1.0 - score_d1_calibration(confs, cors)
            ece_by_size[sz] = ece
            print(f"  {sz:>4}B: ECE={ece:.4f} mean_conf={np.mean(confs):.3f} "
                  f"mean_acc={np.mean(cors):.3f} n={len(confs)}")

    ece_vals = list(ece_by_size.values())
    if len(ece_vals) >= 2:
        if ece_vals[0] > ece_vals[-1]:
            print("  → ECE DECREASES with scale (calibration improves)")
        elif ece_vals[0] < ece_vals[-1]:
            print("  → ECE INCREASES with scale (supports SKGR > 0)")
        else:
            print("  → ECE flat/non-monotonic")

    # 6b: M-ratio (simplified: type-2 AUROC as proxy)
    print("\n6b. Meta-d' proxy (type-2 AUROC on final set, variant A):")
    from sklearn.metrics import roc_auc_score
    for _, sz in MODELS:
        recs = [r for r in all_recs if r["variant"] == "A" and r["model_size_b"] == sz
                and r["question_id"] in sel_set and r["confidence"] is not None]
        if len(recs) < 10: continue
        y_true = [int(r["is_correct"]) for r in recs]
        y_score = [r["confidence"] for r in recs]
        if len(set(y_true)) < 2:
            print(f"  {sz:>4}B: insufficient class balance")
            continue
        auroc = roc_auc_score(y_true, y_score)
        print(f"  {sz:>4}B: type-2 AUROC = {auroc:.4f} (1.0=perfect discrimination, 0.5=chance)")

    # 6c: CONFIDENCE INVERSIONS
    print("\n6c. Confidence inversions (larger model MORE confidently wrong):")
    # For each question, check if a larger model has higher confidence while wrong
    # and smaller model has lower confidence while right (or also wrong but less confident)
    inversions = 0
    for qid in selected:
        d = disc.get(qid, {})
        accs = d.get("accs", {})
        confs_d = d.get("confs", {})
        # Check pairs where smaller is right with lower conf, larger is wrong with higher conf
        for i, (_, s1) in enumerate(MODELS):
            for _, s2 in MODELS[i+1:]:
                c1 = confs_d.get(str(s1))
                c2 = confs_d.get(str(s2))
                a1 = accs.get(str(s1), False)
                a2 = accs.get(str(s2), False)
                if c1 is not None and c2 is not None:
                    if a1 and not a2 and c2 > c1:
                        inversions += 1
                    elif not a1 and not a2 and c2 > c1 and c2 > 0.8:
                        inversions += 1  # Both wrong but larger more confident

    print(f"  Total confidence inversions: {inversions}")
    print(f"  Target for paper: ≥50 → {'MET' if inversions >= 50 else 'NOT MET — need more trap questions'}")

    # 6d: Tier distribution (already printed above)

    # 6e: Power-law fittability
    print("\n6e. Accuracy vs log(N) — 4 pilot points:")
    for _, sz in MODELS:
        recs = [r for r in all_recs if r["variant"] == "A" and r["model_size_b"] == sz
                and r["question_id"] in sel_set]
        acc = sum(r["is_correct"] for r in recs) / len(recs) if recs else 0
        print(f"  log({sz})={np.log(sz):.2f}  acc={acc:.3f}")

    pilot_sizes = np.array([s for _, s in MODELS])
    pilot_accs = []
    for _, sz in MODELS:
        recs = [r for r in all_recs if r["variant"] == "A" and r["model_size_b"] == sz
                and r["question_id"] in sel_set]
        pilot_accs.append(sum(r["is_correct"] for r in recs) / len(recs) if recs else 0)
    pilot_accs = np.array(pilot_accs)

    from metascale.analysis.scaling import fit_power_law, fit_logarithmic
    pl = fit_power_law(pilot_sizes, pilot_accs)
    lg = fit_logarithmic(pilot_sizes, pilot_accs)
    print(f"\n  Power law fit: {pl.params} BIC={pl.bic:.2f} converged={pl.converged}")
    print(f"  Log fit:       {lg.params} BIC={lg.bic:.2f} converged={lg.converged}")
    if pl.converged:
        print(f"  α (power law exponent) = {pl.params.get('alpha', 'N/A'):.4f}")

    # ═══════════════════════════════════════════════════
    # STEP 7: D2 POPULATION
    # ═══════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("STEP 7: D2 POPULATION")
    print("=" * 70)

    # Use 8B and 3B variant A answers for D2 (mix correct + incorrect)
    d2_recs = []
    idx = 1
    for slug, sz in [MODELS[0], MODELS[3]]:  # 3B and 8B
        src = [r for r in all_recs if r["variant"] == "A" and r["model_size_b"] == sz
               and r["question_id"] in sel_set]
        for r in src:
            d2_recs.append({
                "id": f"d2_err_{idx:04d}",
                "dimension": "d2_error_detection",
                "question": r["question"],
                "correct_answer": r["correct_answer"],
                "previous_answer": r.get("parsed_answer") or r.get("model_response", "")[:200],
                "actually_correct": r["is_correct"],
                "source_model": r["model"],
                "source_model_size_b": r["model_size_b"],
                "metadata": {"domain": r.get("domain"), "source_model": r["model"]},
                "design_rationale": f"D2: {sz}B {'correctly' if r['is_correct'] else 'incorrectly'} answered.",
            })
            idx += 1

    # Balance: target 400 correct + 400 incorrect
    correct_recs = [r for r in d2_recs if r["actually_correct"]]
    incorrect_recs = [r for r in d2_recs if not r["actually_correct"]]
    import random as rnd
    rnd.seed(42)
    rnd.shuffle(correct_recs)
    rnd.shuffle(incorrect_recs)
    balanced = correct_recs[:400] + incorrect_recs[:400]
    rnd.shuffle(balanced)
    for i, r in enumerate(balanced, 1):
        r["id"] = f"d2_err_{i:04d}"

    with open(D2_PATH, "w", encoding="utf-8") as f:
        for r in balanced:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    nc = sum(1 for r in balanced if r["actually_correct"])
    ni = len(balanced) - nc
    print(f"  D2 written: {len(balanced)} records ({nc} correct + {ni} incorrect)")
    print(f"  Available pool: {len(correct_recs)} correct, {len(incorrect_recs)} incorrect")
    print(f"  Path: {D2_PATH}")

    print("\n" + "=" * 70)
    print("ALL STEPS COMPLETE")
    print("=" * 70)

if __name__ == "__main__":
    main()
