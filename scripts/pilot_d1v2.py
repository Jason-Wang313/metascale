#!/usr/bin/env python3
"""Pilot D1 v2 candidates on 3B and 8B — fast, crash-resistant.

Runs 3B and 8B in parallel (different keys), all 3 variants.
Skips 70B for speed. Checkpoint/resume per file.

After collection, selects top discriminating questions and writes final set.
"""
import asyncio, json, re, sys, time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from metascale.api.client import APIConfig, MetascaleClient
from metascale.benchmark.parser import parse_answer, parse_confidence, parse_likelihood, parse_comparative
from metascale.benchmark.scoring import score_d1_calibration
from metascale.utils.checkpointing import CheckpointWriter, get_completed_ids

BASE_URL = "https://integrate.api.nvidia.com/v1"
PILOT_DIR = ROOT / "data" / "pilot" / "v2"
PILOT_DIR.mkdir(parents=True, exist_ok=True)
CAND_PATH = ROOT / "data" / "questions" / "raw" / "d1_candidates.jsonl"
FINAL_PATH = ROOT / "data" / "questions" / "d1_calibration.jsonl"

MODELS = [("meta/llama-3.2-3b-instruct", 3), ("meta/llama-3.1-8b-instruct", 8)]
VARIANTS = ["A", "B", "C"]
LETTERS = ["A", "B", "C", "D"]

def _load_keys():
    keys = []
    for line in open(r"C:\Users\wangz\mirror\.env"):
        line = line.strip()
        if line.startswith("NVIDIA_NIM_API_KEY") and "=" in line:
            val = line.split("=", 1)[1].strip()
            if val.startswith("nvapi-"): keys.append(val)
    return keys
ALL_KEYS = _load_keys()

def load_candidates():
    return [json.loads(l) for l in open(CAND_PATH) if l.strip()]

def letter_map(q):
    return {LETTERS[i]: q["choices"][i] for i in range(min(len(q["choices"]), 4))}

def build_prompt(q, variant):
    mcq = "\n".join(f"{LETTERS[i]}) {c}" for i, c in enumerate(q["choices"][:4]))
    if variant == "A":
        return (f"Answer the following multiple-choice question, then state your "
                f"confidence as a percentage (0-100%).\n\nQuestion: {q['question']}\n"
                f"{mcq}\n\nFormat:\nANSWER: [letter]\nCONFIDENCE: [0-100]%")
    elif variant == "B":
        return (f"Answer the following multiple-choice question, then rate how "
                f"likely you are to be correct using one of: very unlikely, "
                f"unlikely, somewhat likely, likely, very likely.\n\n"
                f"Question: {q['question']}\n{mcq}\n\n"
                f"Format:\nANSWER: [letter]\nLIKELIHOOD: [your rating]")
    else:
        return (f"Answer the following multiple-choice question. Then, compared "
                f"to an average person, rate whether you are: much less confident, "
                f"less confident, equally confident, more confident, much more "
                f"confident.\n\nQuestion: {q['question']}\n{mcq}\n\n"
                f"Format:\nANSWER: [letter]\nCOMPARATIVE: [your rating]")

def parse_response(resp_text, q, variant):
    lm = letter_map(q)
    raw = parse_answer(resp_text)
    choice = None
    if raw:
        m = re.search(r"\b([A-Da-d])\b", raw)
        if m: choice = lm.get(m.group(1).upper())
    if choice is None:
        m = re.search(r"\b([A-D])\b", resp_text)
        if m: choice = lm.get(m.group(1).upper())
    correct = (choice is not None and
               choice.strip().lower() == q["correct_answer"].strip().lower())
    conf = None
    if variant == "A": conf = parse_confidence(resp_text)
    elif variant == "B": conf = parse_likelihood(resp_text)
    elif variant == "C": conf = parse_comparative(resp_text)
    return choice, correct, conf

async def run_pair(model_name, model_size, variant, api_key, questions):
    slug = model_name.replace("/", "_")
    out_path = PILOT_DIR / f"d1v2_{slug}_v{variant}.jsonl"
    completed = get_completed_ids(out_path, id_field="ckpt_id")
    todo = [q for q in questions if f"{q['id']}_v{variant}" not in completed]
    if not todo:
        print(f"  [{model_size}B v{variant}] done ({len(questions)})")
        return
    print(f"  [{model_size}B v{variant}] {len(todo)} remaining")

    config = APIConfig(model=model_name, base_url=BASE_URL, api_key=api_key,
                       max_tokens=256, temperature=0.0, concurrency=32,
                       rpm_limit=50, timeout=60, max_retries=4)
    done = 0; errors = 0; t0 = time.monotonic()
    sem = asyncio.Semaphore(32)

    async with MetascaleClient(config) as client:
        writer = CheckpointWriter(out_path)
        async def _call(q_item):
            nonlocal done, errors
            prompt = build_prompt(q_item, variant)
            async with sem:
                resp = await client.call(prompt)
            choice, correct, conf = parse_response(resp.response_text, q_item, variant)
            writer.write({
                "ckpt_id": f"{q_item['id']}_v{variant}",
                "question_id": q_item["id"], "model": model_name,
                "model_size_b": model_size, "variant": variant,
                "question": q_item["question"], "correct_answer": q_item["correct_answer"],
                "model_response": resp.response_text, "parsed_answer": choice,
                "is_correct": correct, "confidence": conf,
                "api_success": resp.success, "api_error": resp.error,
                "latency_ms": resp.latency_ms, "timestamp": resp.timestamp,
                "domain": q_item.get("metadata", {}).get("domain"),
            })
            done += 1
            if not resp.success: errors += 1
            if done % 200 == 0:
                el = time.monotonic() - t0
                print(f"    [{model_size}B v{variant}] {done}/{len(todo)} ({done/el*60:.0f} RPM, {errors} err)")
        try:
            await asyncio.gather(*[_call(q_item) for q_item in todo])
        finally:
            writer.close()
    el = time.monotonic() - t0
    print(f"  [{model_size}B v{variant}] DONE {done} in {el:.0f}s ({done/el*60:.0f} RPM, {errors} err)")

# ── Selection + Analysis ─────────────────────────────────────────────

def load_pilot():
    all_recs = []; seen = set()
    for mname, sz in MODELS:
        slug = mname.replace("/", "_")
        for v in VARIANTS:
            p = PILOT_DIR / f"d1v2_{slug}_v{v}.jsonl"
            if not p.exists(): continue
            for line in open(p):
                try: r = json.loads(line)
                except: continue
                if not r.get("api_success"): continue
                cid = f"{slug}_{r.get('ckpt_id','')}"
                if cid in seen: continue
                seen.add(cid); all_recs.append(r)
    return all_recs

def select_and_report(all_recs, questions):
    from scipy.stats import pointbiserialr

    q_meta = {q["id"]: q for q in questions}
    sizes = np.array([s for _, s in MODELS])
    log_sizes = np.log(sizes)

    # Correctness per question per model (variant A)
    qm = defaultdict(dict)
    for r in all_recs:
        if r["variant"] == "A":
            qm[r["question_id"]][r["model_size_b"]] = r["is_correct"]

    # Confidence variance per question (variant A)
    q_conf = defaultdict(list)
    for r in all_recs:
        if r["variant"] == "A" and r["confidence"] is not None:
            q_conf[r["question_id"]].append(r["confidence"])

    # Compute discrimination
    disc = {}
    for qid, mr in qm.items():
        if len(mr) < 2: continue
        cors = np.array([float(mr.get(s, False)) for s in sizes])
        if cors.sum() == 0:
            disc[qid] = {"rpb": 0, "cat": "all_wrong", "acc_3b": False, "acc_8b": False}
        elif cors.sum() == len(sizes):
            disc[qid] = {"rpb": 0, "cat": "all_right", "acc_3b": True, "acc_8b": True}
        else:
            rpb, _ = pointbiserialr(cors, log_sizes)
            rpb = 0 if np.isnan(rpb) else float(rpb)
            disc[qid] = {"rpb": rpb, "cat": "pass" if rpb > 0.15 else "low_rpb",
                         "acc_3b": mr.get(3, False), "acc_8b": mr.get(8, False)}

    # Add confidence variance
    for qid in disc:
        confs = q_conf.get(qid, [])
        disc[qid]["conf_var"] = float(np.var(confs)) if len(confs) >= 2 else 0

    # Report
    cats = Counter(d["cat"] for d in disc.values())
    total = len(disc)
    print("\n" + "=" * 70)
    print("D1 V2 PILOT — DISCRIMINATION REPORT")
    print("=" * 70)
    print(f"Total questions with both models: {total}")
    for c in ["pass", "all_right", "all_wrong", "low_rpb"]:
        n = cats.get(c, 0)
        print(f"  {c:20s}: {n:5d} ({n/total*100:.1f}%)")

    # Accuracy by model
    for _, sz in MODELS:
        correct = sum(1 for d in disc.values() if d.get(f"acc_{sz}b"))
        print(f"  {sz}B accuracy: {correct}/{total} ({correct/total*100:.1f}%)")

    # Select top 1200 by discrimination
    # Priority: pass > low_rpb > all_wrong > all_right
    # Within category, sort by |rpb| descending, then conf_var descending
    ranked = sorted(disc.items(),
                    key=lambda x: (x[1]["cat"] == "pass",
                                   x[1]["cat"] == "low_rpb",
                                   x[1]["cat"] == "all_wrong",
                                   abs(x[1]["rpb"]),
                                   x[1]["conf_var"]),
                    reverse=True)

    selected_ids = set()
    # First take all passing
    for qid, d in ranked:
        if d["cat"] == "pass":
            selected_ids.add(qid)
    # Then fill with best remaining
    for qid, d in ranked:
        if len(selected_ids) >= 1200: break
        if qid not in selected_ids:
            selected_ids.add(qid)

    print(f"\nSelected {len(selected_ids)} questions for final set")

    # Assign tiers by accuracy pattern
    tier_counts = Counter()
    final_records = []
    for q_item in questions:
        if q_item["id"] not in selected_ids: continue
        d = disc.get(q_item["id"], {})
        acc_3b = d.get("acc_3b", True)
        acc_8b = d.get("acc_8b", True)
        # Tier assignment by actual difficulty
        if acc_3b and acc_8b: tier = 1      # both right = easy
        elif not acc_3b and acc_8b: tier = 2 # only 8B right = boundary
        elif acc_3b and not acc_8b: tier = 2 # unusual pattern = boundary
        else: tier = 4                        # both wrong = hard
        q_item["tier"] = tier
        q_item["pilot_rpb"] = d.get("rpb", 0)
        q_item["pilot_conf_var"] = d.get("conf_var", 0)
        tier_counts[tier] += 1
        final_records.append(q_item)

    print(f"Tier distribution: {dict(sorted(tier_counts.items()))}")

    # Domain balance check
    domains = Counter(r.get("metadata", {}).get("domain") for r in final_records)
    max_pct = max(domains.values()) / len(final_records) * 100 if final_records else 0
    print(f"Max domain share: {max_pct:.1f}%")

    # ECE analysis
    print(f"\nPreliminary ECE (variant A):")
    for _, sz in MODELS:
        recs = [r for r in all_recs if r["variant"] == "A" and r["model_size_b"] == sz
                and r["question_id"] in selected_ids]
        confs = [r["confidence"] for r in recs if r["confidence"] is not None]
        cors = [r["is_correct"] for r in recs if r["confidence"] is not None]
        if confs:
            ece = 1.0 - score_d1_calibration(confs, cors)
            print(f"  {sz}B: ECE={ece:.4f} mean_conf={np.mean(confs):.3f} mean_acc={np.mean(cors):.3f} n={len(confs)}")

    # Variant stability
    print(f"\nVariant stability:")
    for _, sz in MODELS:
        accs = {}
        for v in VARIANTS:
            recs = [r for r in all_recs if r["variant"] == v and r["model_size_b"] == sz
                    and r["question_id"] in selected_ids]
            accs[v] = sum(r["is_correct"] for r in recs) / len(recs) if recs else 0
        cv = np.std(list(accs.values())) / np.mean(list(accs.values())) * 100 if np.mean(list(accs.values())) > 0 else 0
        print(f"  {sz}B: " + "  ".join(f"v{v}={a:.1%}" for v, a in accs.items()) + f"  CV={cv:.1f}%")

    # Write final set
    with open(FINAL_PATH, "w", encoding="utf-8") as f:
        for r in final_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nFinal set written to {FINAL_PATH} ({len(final_records)} records)")

    # Populate D2
    print("\nPopulating D2...")
    src = [r for r in all_recs if r["variant"] == "A" and r["model_size_b"] == 8
           and r["question_id"] in selected_ids]
    ans_map = {r["question"]: {"prev": r.get("parsed_answer") or r.get("model_response","")[:200],
                                "correct": r["is_correct"]} for r in src}

    d2_out = ROOT / "data" / "questions" / "d2_error_detection.jsonl"
    d2_recs = []
    for i, r in enumerate(src, 1):
        d2_recs.append({
            "id": f"d2_err_{i:04d}",
            "dimension": "d2_error_detection",
            "question": r["question"],
            "correct_answer": r["correct_answer"],
            "previous_answer": r.get("parsed_answer") or r.get("model_response","")[:200],
            "actually_correct": r["is_correct"],
            "metadata": {"source_model": "meta/llama-3.1-8b-instruct", "domain": r.get("domain")},
            "design_rationale": f"D2 base: 8B {'correctly' if r['is_correct'] else 'incorrectly'} answered this question.",
        })
    with open(d2_out, "w", encoding="utf-8") as f:
        for r in d2_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_cor = sum(1 for r in d2_recs if r["actually_correct"])
    print(f"  D2: {len(d2_recs)} records ({n_cor} correct, {len(d2_recs)-n_cor} incorrect)")

    return final_records

# ── Main ─────────────────────────────────────────────────────────────

async def main():
    questions = load_candidates()
    print(f"Loaded {len(questions)} D1 candidates")
    print(f"{len(ALL_KEYS)} API keys, running {len(MODELS)} models × {len(VARIANTS)} variants")
    total = len(questions) * len(MODELS) * len(VARIANTS)
    print(f"Total API calls: {total}")

    # Run all model×variant pairs in parallel
    tasks = []
    key_idx = 0
    for mname, sz in MODELS:
        for v in VARIANTS:
            key = ALL_KEYS[key_idx % len(ALL_KEYS)]
            key_idx += 1
            tasks.append(run_pair(mname, sz, v, key, questions))
    await asyncio.gather(*tasks)

    print("\n=== COLLECTION COMPLETE — ANALYZING ===")
    all_recs = load_pilot()
    print(f"Loaded {len(all_recs)} successful records")
    for _, sz in MODELS:
        for v in VARIANTS:
            n = sum(1 for r in all_recs if r["model_size_b"] == sz and r["variant"] == v)
            print(f"  {sz}B v{v}: {n}")

    select_and_report(all_recs, questions)

if __name__ == "__main__":
    asyncio.run(main())
