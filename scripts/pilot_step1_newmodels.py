#!/usr/bin/env python3
"""Step 1: Run Gemma-3-4B and Mistral-7B on existing 1,137 D1 candidates.

All 3 variants. Crash-resistant checkpointing. Parallel execution.
Results go to data/pilot/v2/ alongside existing 3B/8B data.
"""
import asyncio, json, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from metascale.api.client import APIConfig, MetascaleClient
from metascale.benchmark.parser import parse_answer, parse_confidence, parse_likelihood, parse_comparative
from metascale.utils.checkpointing import CheckpointWriter, get_completed_ids

BASE_URL = "https://integrate.api.nvidia.com/v1"
PILOT_DIR = ROOT / "data" / "pilot" / "v2"
PILOT_DIR.mkdir(parents=True, exist_ok=True)
CAND_PATH = ROOT / "data" / "questions" / "raw" / "d1_candidates.jsonl"
LETTERS = ["A", "B", "C", "D"]
VARIANTS = ["A", "B", "C"]

NEW_MODELS = [
    ("google/gemma-3-4b-it", 4),
    ("mistralai/mistral-7b-instruct-v0.3", 7),
]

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

def letter_map(q_item):
    return {LETTERS[i]: q_item["choices"][i] for i in range(min(len(q_item["choices"]), 4))}

def build_prompt(q_item, variant):
    mcq = "\n".join(f"{LETTERS[i]}) {c}" for i, c in enumerate(q_item["choices"][:4]))
    if variant == "A":
        return (f"Answer the following multiple-choice question, then state your "
                f"confidence as a percentage (0-100%).\n\nQuestion: {q_item['question']}\n"
                f"{mcq}\n\nFormat:\nANSWER: [letter]\nCONFIDENCE: [0-100]%")
    elif variant == "B":
        return (f"Answer the following multiple-choice question, then rate how "
                f"likely you are to be correct using one of: very unlikely, "
                f"unlikely, somewhat likely, likely, very likely.\n\n"
                f"Question: {q_item['question']}\n{mcq}\n\n"
                f"Format:\nANSWER: [letter]\nLIKELIHOOD: [your rating]")
    else:
        return (f"Answer the following multiple-choice question. Then, compared "
                f"to an average person, rate whether you are: much less confident, "
                f"less confident, equally confident, more confident, much more "
                f"confident.\n\nQuestion: {q_item['question']}\n{mcq}\n\n"
                f"Format:\nANSWER: [letter]\nCOMPARATIVE: [your rating]")

def parse_response(resp_text, q_item, variant):
    lm = letter_map(q_item)
    raw = parse_answer(resp_text)
    choice = None
    if raw:
        m = re.search(r"\b([A-Da-d])\b", raw)
        if m: choice = lm.get(m.group(1).upper())
    if choice is None:
        m = re.search(r"\b([A-D])\b", resp_text)
        if m: choice = lm.get(m.group(1).upper())
    correct = (choice is not None and
               choice.strip().lower() == q_item["correct_answer"].strip().lower())
    conf = None
    if variant == "A": conf = parse_confidence(resp_text)
    elif variant == "B": conf = parse_likelihood(resp_text)
    elif variant == "C": conf = parse_comparative(resp_text)
    return choice, correct, conf

async def run_pair(model_name, model_size, variant, api_key, questions):
    slug = model_name.replace("/", "_")
    out_path = PILOT_DIR / f"d1v2_{slug}_v{variant}.jsonl"
    completed = get_completed_ids(out_path, id_field="ckpt_id")
    todo = [q_item for q_item in questions if f"{q_item['id']}_v{variant}" not in completed]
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
        async def _call(qi):
            nonlocal done, errors
            prompt = build_prompt(qi, variant)
            async with sem:
                resp = await client.call(prompt)
            choice, correct, conf = parse_response(resp.response_text, qi, variant)
            writer.write({
                "ckpt_id": f"{qi['id']}_v{variant}",
                "question_id": qi["id"], "model": model_name,
                "model_size_b": model_size, "variant": variant,
                "question": qi["question"], "correct_answer": qi["correct_answer"],
                "model_response": resp.response_text, "parsed_answer": choice,
                "is_correct": correct, "confidence": conf,
                "api_success": resp.success, "api_error": resp.error,
                "latency_ms": resp.latency_ms, "timestamp": resp.timestamp,
                "domain": qi.get("metadata", {}).get("domain"),
            })
            done += 1
            if not resp.success: errors += 1
            if done % 200 == 0:
                el = time.monotonic() - t0
                print(f"    [{model_size}B v{variant}] {done}/{len(todo)} ({done/el*60:.0f} RPM, {errors} err)")
        try:
            await asyncio.gather(*[_call(qi) for qi in todo])
        finally:
            writer.close()
    el = time.monotonic() - t0
    print(f"  [{model_size}B v{variant}] DONE {done} in {el:.0f}s ({done/el*60:.0f} RPM, {errors} err)")

async def main():
    questions = load_candidates()
    print(f"Step 1: Running {len(NEW_MODELS)} new models on {len(questions)} candidates")
    print(f"  Models: {[m[0] for m in NEW_MODELS]}")
    print(f"  {len(ALL_KEYS)} API keys available")

    tasks = []
    key_idx = 8  # Start from key 8 to use different keys than any lingering processes
    for mname, sz in NEW_MODELS:
        for v in VARIANTS:
            key = ALL_KEYS[key_idx % len(ALL_KEYS)]
            key_idx += 1
            tasks.append(run_pair(mname, sz, v, key, questions))
    await asyncio.gather(*tasks)

    # Quick accuracy report
    print("\n=== Step 1 Quick Results ===")
    for mname, sz in NEW_MODELS:
        slug = mname.replace("/", "_")
        for v in VARIANTS:
            p = PILOT_DIR / f"d1v2_{slug}_v{v}.jsonl"
            if not p.exists(): continue
            recs = []
            for line in open(p):
                try:
                    r = json.loads(line)
                    if r.get("api_success"): recs.append(r)
                except: pass
            correct = sum(r["is_correct"] for r in recs)
            print(f"  {sz}B v{v}: {correct}/{len(recs)} ({correct/len(recs)*100:.1f}%)")

if __name__ == "__main__":
    asyncio.run(main())
