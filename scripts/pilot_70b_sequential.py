#!/usr/bin/env python3
"""Ultra-conservative 70B pilot runner — one call at a time, crash-resistant.

Runs ONE variant at a time, ONE API call at a time, with generous backoff.
Safe to kill and restart — checkpoints every record.

Usage:  python scripts/pilot_70b_sequential.py [A|B|C]
        python scripts/pilot_70b_sequential.py        # runs all 3 sequentially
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
    return [json.loads(l) for l in open(QUESTIONS_PATH) if l.strip()]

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

def get_completed(path):
    """Get successful ckpt_ids from file."""
    done = set()
    if not path.exists():
        return done
    for line in open(path):
        try:
            r = json.loads(line)
            if r.get("api_success"):
                done.add(r["ckpt_id"])
        except:
            pass
    return done

def clean_file(path):
    """Remove failed records, keep only successes."""
    if not path.exists():
        return
    good = []
    seen = set()
    for line in open(path):
        try:
            r = json.loads(line)
            if r.get("api_success") and r["ckpt_id"] not in seen:
                good.append(line.strip())
                seen.add(r["ckpt_id"])
        except:
            pass
    with open(path, "w") as f:
        for line in good:
            f.write(line + "\n")
    print(f"  Cleaned {path.name}: {len(good)} good records")

async def run_variant(variant, questions):
    path = PILOT_DIR / f"d1_pilot_meta_llama-3.3-70b-instruct_v{variant}.jsonl"
    clean_file(path)
    completed = get_completed(path)
    todo = [q for q in questions if f"{q['id']}_v{variant}" not in completed]

    if not todo:
        print(f"[70B v{variant}] All 1200 done!")
        return

    print(f"[70B v{variant}] {len(todo)} remaining of {len(questions)}")

    # Rotate keys on each call to spread load
    key_idx = 0

    config = APIConfig(
        model="meta/llama-3.3-70b-instruct",
        base_url=BASE_URL,
        api_key=ALL_KEYS[0],  # Will be overridden per-call
        max_tokens=256, temperature=0.0,
        concurrency=1,       # ONE at a time
        rpm_limit=8,         # Very conservative
        timeout=120,
        max_retries=10,      # Lots of retries
    )

    done = 0; t0 = time.monotonic()
    writer = CheckpointWriter(path)

    try:
        async with MetascaleClient(config) as client:
            for q in todo:
                # Rotate API key
                client._client.api_key = ALL_KEYS[key_idx % len(ALL_KEYS)]
                key_idx += 1

                prompt = build_prompt(q, variant)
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

                if done % 25 == 0:
                    el = time.monotonic() - t0
                    ok = done - sum(1 for _ in [] if not resp.success)
                    print(f"  [70B v{variant}] {done}/{len(todo)} "
                          f"({done/el*60:.1f} RPM) "
                          f"ok={resp.success} lat={resp.latency_ms:.0f}ms")

                # If rate limited, add extra delay
                if not resp.success and resp.error and "429" in resp.error:
                    await asyncio.sleep(10)

    finally:
        writer.close()

    el = time.monotonic() - t0
    print(f"[70B v{variant}] DONE — {done} in {el:.0f}s ({done/el*60:.1f} RPM)")

async def main():
    questions = load_questions()
    variants = sys.argv[1:] if len(sys.argv) > 1 else ["A", "B", "C"]
    print(f"70B sequential runner: {len(questions)} questions, variants={variants}")

    for v in variants:
        await run_variant(v, questions)

    print("\nAll requested variants complete.")

if __name__ == "__main__":
    asyncio.run(main())
