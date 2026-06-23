#!/usr/bin/env python3
"""Parallel pilot calibration — runs ALL 9 model×variant pairs concurrently.

Each pair gets its own API key (from the 18 available) for maximum throughput.
Checkpoint/resume is handled per file — safe to kill and restart at any time.

Usage:  python scripts/pilot_parallel.py
"""

import asyncio, json, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from metascale.api.client import APIConfig, MetascaleClient
from metascale.benchmark.parser import (
    parse_answer, parse_confidence, parse_likelihood, parse_comparative,
)
from metascale.utils.checkpointing import CheckpointWriter, get_completed_ids

# ── Config ───────────────────────────────────────────────────────────

BASE_URL = "https://integrate.api.nvidia.com/v1"

def _load_keys():
    keys = []
    for line in open(r"C:\Users\wangz\mirror\.env"):
        line = line.strip()
        if line.startswith("NVIDIA_NIM_API_KEY") and "=" in line:
            val = line.split("=", 1)[1].strip()
            if val.startswith("nvapi-"):
                keys.append(val)
    return keys

ALL_KEYS = _load_keys()

MODELS = [
    ("meta/llama-3.2-3b-instruct", 3),
    ("meta/llama-3.1-8b-instruct", 8),
    ("meta/llama-3.3-70b-instruct", 70),
]
VARIANTS = ["A", "B", "C"]
LETTERS = ["A", "B", "C", "D"]

PILOT_DIR = ROOT / "data" / "pilot"
PILOT_DIR.mkdir(parents=True, exist_ok=True)
QUESTIONS_PATH = ROOT / "data" / "questions" / "raw" / "d1_full_draft.jsonl"

# ── Helpers ──────────────────────────────────────────────────────────

def load_questions():
    recs = []
    with open(QUESTIONS_PATH) as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    return recs

def letter_map(q):
    return {LETTERS[i]: q["choices"][i] for i in range(len(q["choices"]))}

def build_prompt(q, variant):
    mcq = "\n".join(f"{LETTERS[i]}) {c}" for i, c in enumerate(q["choices"]))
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
        if m:
            choice = lm.get(m.group(1).upper())
    if choice is None:
        m = re.search(r"\b([A-D])\b", resp_text)
        if m:
            choice = lm.get(m.group(1).upper())
    correct = (choice is not None and
               choice.strip().lower() == q["correct_answer"].strip().lower())
    conf = None
    if variant == "A":
        conf = parse_confidence(resp_text)
    elif variant == "B":
        conf = parse_likelihood(resp_text)
    elif variant == "C":
        conf = parse_comparative(resp_text)
    return choice, correct, conf

# ── Single model×variant worker ──────────────────────────────────────

async def run_pair(model_name, model_size, variant, api_key, questions):
    slug = model_name.replace("/", "_")
    out_path = PILOT_DIR / f"d1_pilot_{slug}_v{variant}.jsonl"
    completed = get_completed_ids(out_path, id_field="ckpt_id")

    todo = [q for q in questions if f"{q['id']}_v{variant}" not in completed]
    if not todo:
        print(f"  [{model_size}B v{variant}] all done ({len(questions)} records)")
        return

    print(f"  [{model_size}B v{variant}] {len(todo)} remaining, key=...{api_key[-8:]}")

    config = APIConfig(
        model=model_name, base_url=BASE_URL, api_key=api_key,
        max_tokens=256, temperature=0.0,
        concurrency=32, rpm_limit=50, timeout=120, max_retries=4,
    )

    done = 0; errors = 0; t0 = time.monotonic()
    sem = asyncio.Semaphore(32)

    async with MetascaleClient(config) as client:
        writer = CheckpointWriter(out_path)

        async def _call(q):
            nonlocal done, errors
            prompt = build_prompt(q, variant)
            async with sem:
                resp = await client.call(prompt)
            choice, correct, conf = parse_response(resp.response_text, q, variant)
            record = {
                "ckpt_id": f"{q['id']}_v{variant}",
                "question_id": q["id"],
                "model": model_name,
                "model_size_b": model_size,
                "variant": variant,
                "question": q["question"],
                "correct_answer": q["correct_answer"],
                "model_response": resp.response_text,
                "parsed_answer": choice,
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
                print(f"    [{model_size}B v{variant}] {done}/{len(todo)} "
                      f"({done/el*60:.0f} RPM, {errors} err)")

        try:
            await asyncio.gather(*[_call(q) for q in todo])
        finally:
            writer.close()

    el = time.monotonic() - t0
    print(f"  [{model_size}B v{variant}] DONE — {done} in {el:.0f}s "
          f"({done/el*60:.0f} RPM, {errors} err)")

# ── Main ─────────────────────────────────────────────────────────────

async def main():
    questions = load_questions()
    print(f"Loaded {len(questions)} questions, {len(ALL_KEYS)} API keys")
    print(f"Launching {len(MODELS) * len(VARIANTS)} parallel workers...\n")

    tasks = []
    key_idx = 0
    for model_name, size in MODELS:
        for variant in VARIANTS:
            key = ALL_KEYS[key_idx % len(ALL_KEYS)]
            key_idx += 1
            tasks.append(run_pair(model_name, size, variant, key, questions))

    await asyncio.gather(*tasks)
    print("\n=== ALL PAIRS COMPLETE ===")

    # Quick summary
    total = 0
    for model_name, size in MODELS:
        slug = model_name.replace("/", "_")
        for v in VARIANTS:
            p = PILOT_DIR / f"d1_pilot_{slug}_v{v}.jsonl"
            if p.exists():
                n = sum(1 for _ in open(p))
                total += n
                print(f"  {p.name}: {n}")
    print(f"  TOTAL: {total} records")

if __name__ == "__main__":
    asyncio.run(main())
