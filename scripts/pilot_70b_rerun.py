#!/usr/bin/env python3
"""Rerun 70B pilot with conservative rate limiting.

Clears failed records from checkpoint files and reruns with:
- concurrency=4 (not 32)
- rpm_limit=10 (NIM free tier is ~10 RPM for 70B models)
- max_retries=8 with longer backoff
- Uses 3 different API keys for the 3 variants running in parallel
"""

import asyncio, json, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from metascale.api.client import APIConfig, MetascaleClient
from metascale.benchmark.parser import parse_answer, parse_confidence, parse_likelihood, parse_comparative
from metascale.utils.checkpointing import CheckpointWriter

PILOT_DIR = ROOT / "data" / "pilot"
QUESTIONS_PATH = ROOT / "data" / "questions" / "raw" / "d1_full_draft.jsonl"
BASE_URL = "https://integrate.api.nvidia.com/v1"
LETTERS = ["A", "B", "C", "D"]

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
    if variant == "A": conf = parse_confidence(resp_text)
    elif variant == "B": conf = parse_likelihood(resp_text)
    elif variant == "C": conf = parse_comparative(resp_text)
    return choice, correct, conf

def clean_checkpoint(path):
    """Remove failed records from checkpoint, keep only successes."""
    if not path.exists():
        return set()
    good = []
    good_ids = set()
    for line in open(path):
        try:
            r = json.loads(line)
            if r.get("api_success"):
                if r["ckpt_id"] not in good_ids:
                    good.append(line.strip())
                    good_ids.add(r["ckpt_id"])
        except:
            pass
    with open(path, "w") as f:
        for line in good:
            f.write(line + "\n")
    print(f"  Cleaned {path.name}: kept {len(good_ids)} successful records")
    return good_ids

async def run_variant(variant, api_key, questions):
    path = PILOT_DIR / f"d1_pilot_meta_llama-3.3-70b-instruct_v{variant}.jsonl"
    completed = clean_checkpoint(path)
    todo = [q for q in questions if f"{q['id']}_v{variant}" not in completed]

    if not todo:
        print(f"  [70B v{variant}] all done")
        return

    print(f"  [70B v{variant}] {len(todo)} remaining, key=...{api_key[-8:]}")

    config = APIConfig(
        model="meta/llama-3.3-70b-instruct",
        base_url=BASE_URL,
        api_key=api_key,
        max_tokens=256, temperature=0.0,
        concurrency=4,      # Very conservative
        rpm_limit=12,        # NIM 70B free tier is ~10-15 RPM
        timeout=120,
        max_retries=8,       # More retries
    )

    done = 0; errors = 0; t0 = time.monotonic()
    sem = asyncio.Semaphore(4)

    async with MetascaleClient(config) as client:
        writer = CheckpointWriter(path)

        async def _call(q):
            nonlocal done, errors
            prompt = build_prompt(q, variant)
            async with sem:
                resp = await client.call(prompt)
            choice, correct, conf = parse_response(resp.response_text, q, variant)
            record = {
                "ckpt_id": f"{q['id']}_v{variant}",
                "question_id": q["id"],
                "model": "meta/llama-3.3-70b-instruct",
                "model_size_b": 70,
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
            if done % 50 == 0:
                el = time.monotonic() - t0
                print(f"    [70B v{variant}] {done}/{len(todo)} "
                      f"({done/el*60:.1f} RPM, {errors} err, "
                      f"{done-errors} ok)")

        try:
            await asyncio.gather(*[_call(q) for q in todo])
        finally:
            writer.close()

    el = time.monotonic() - t0
    print(f"  [70B v{variant}] DONE — {done} in {el:.0f}s "
          f"({done/el*60:.1f} RPM, {errors} err)")

async def main():
    questions = load_questions()
    print(f"70B rerun: {len(questions)} questions, {len(ALL_KEYS)} keys")

    # Run 3 variants in parallel with different keys
    await asyncio.gather(
        run_variant("A", ALL_KEYS[6], questions),
        run_variant("B", ALL_KEYS[7], questions),
        run_variant("C", ALL_KEYS[8], questions),
    )
    print("\n70B rerun complete.")

if __name__ == "__main__":
    asyncio.run(main())
