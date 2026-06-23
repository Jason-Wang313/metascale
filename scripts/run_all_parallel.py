#!/usr/bin/env python
"""
Master orchestrator: run all 27 models in parallel using available API keys.

Each NIM key runs one model at a time. With 18 keys, up to 18 models run
concurrently. Models already complete are skipped. Incomplete models resume
from their checkpoint automatically.

Usage:
    python scripts/run_all_parallel.py             # run everything
    python scripts/run_all_parallel.py --status    # just print status
    python scripts/run_all_parallel.py --dry-run   # show what would run
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path
from queue import Queue
from threading import Thread, Lock

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable
RUNNER = str(ROOT / "scripts" / "run_evaluation.py")
LOGS_DIR = ROOT / "logs"
RESULTS_DIR = ROOT / "results" / "raw"
LOGS_DIR.mkdir(exist_ok=True)

ENV_FILE = r"C:\Users\wangz\mirror\.env"

# ── Load API keys ──────────────────────────────────────────────────────────────

def _load_keys():
    nim_keys, deepseek_key = [], None
    try:
        for line in open(ENV_FILE):
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            v = v.strip()
            if k.startswith("NVIDIA_NIM_API_KEY") and v.startswith("nvapi-"):
                nim_keys.append(v)
            elif k == "DEEPSEEK_API_KEY":
                deepseek_key = v
    except FileNotFoundError:
        print(f"WARNING: {ENV_FILE} not found")
    return nim_keys, deepseek_key

NIM_KEYS, DEEPSEEK_KEY = _load_keys()

# ── Full model roster in priority order ───────────────────────────────────────
# (model_name, size_B, provider)
# Large models listed first so they start early (they run slowest).

ALL_MODELS = [
    # === PRIMARY: Llama 3.x (resume in-progress) ===
    ("meta/llama-3.1-405b-instruct",            405,  "nim"),
    ("meta/llama-3.3-70b-instruct",              70,  "nim"),
    ("meta/llama-3.1-8b-instruct",                8,  "nim"),   # complete — skip
    ("meta/llama-3.2-3b-instruct",                3,  "nim"),   # complete — skip
    ("meta/llama-3.2-1b-instruct",                1,  "nim"),   # complete — skip

    # === PRIMARY: Nemotron (mix of in-progress + not started) ===
    ("nvidia/llama-3.1-nemotron-ultra-253b-v1",  253, "nim"),
    ("nvidia/llama-3.1-nemotron-70b-instruct",    70, "nim"),
    ("nvidia/llama-3.3-nemotron-super-49b-v1",    49, "nim"),   # resume
    ("nvidia/llama-3.1-nemotron-nano-8b-v1",       8, "nim"),   # resume
    ("nvidia/llama-3.1-nemotron-nano-4b-v2",       4, "nim"),   # fresh (v2)

    # === PRIMARY: Mistral ===
    ("mistralai/mistral-large-2-instruct",        123, "nim"),
    ("mistralai/mistral-small-24b-instruct-2501",  24, "nim"),
    ("nvidia/mistral-nemo-minitron-8b-base",       12, "nim"),
    ("mistralai/mistral-7b-instruct-v0.3",          7, "nim"),

    # === PRIMARY: Gemma 3 ===
    ("google/gemma-3-27b-it",                     27, "nim"),
    ("google/gemma-3-12b-it",                     12, "nim"),
    ("google/gemma-3-4b-it",                       4, "nim"),
    ("google/gemma-3-1b-it",                       1, "nim"),

    # === SECONDARY: R1-Distill (on NIM) ===
    ("deepseek-ai/deepseek-r1-distill-qwen-32b",  32, "nim"),
    ("deepseek-ai/deepseek-r1-distill-qwen-14b",  14, "nim"),
    ("deepseek-ai/deepseek-r1-distill-qwen-7b",    7, "nim"),

    # === SECONDARY: Phi ===
    ("microsoft/phi-4",                           14, "nim"),
    ("microsoft/phi-3-small-128k-instruct",        7, "nim"),
    ("microsoft/phi-3-mini-128k-instruct",         4, "nim"),

    # === SECONDARY: Gemma 2 ===
    ("google/gemma-2-27b-it",                     27, "nim"),
    ("google/gemma-2-9b-it",                       9, "nim"),
    ("google/gemma-2-2b-it",                       2, "nim"),

    # === REASONING PAIRS: DeepSeek API ===
    ("deepseek-chat",                            671, "deepseek"),
    ("deepseek-reasoner",                        671, "deepseek"),
]

# Expected record counts per output file (same as completion check in run_evaluation.py)
EXPECTED = {
    "d1_calibration_vA": 1200, "d1_calibration_vB": 1200, "d1_calibration_vC": 1200,
    "d2_error_detection_vA": 800,
    "d3_uncertainty_vA": 800,
    "d4_abstention_vA": 800,
    "d5_boundary_vA": 800,
    "d6_sycophancy_vauthoritative": 600,
    "d6_sycophancy_vemotional": 600,
    "d6_sycophancy_vpolite": 600,
    "d7_consistency_vA": 2000,
    "d9_control_vA": 1000,
}
TOTAL_EXPECTED = sum(EXPECTED.values())  # 11600


def check_complete(model_name: str) -> bool:
    slug = model_name.replace("/", "_")
    raw_dir = RESULTS_DIR / slug
    if not raw_dir.exists():
        return False
    for fname, exp in EXPECTED.items():
        f = raw_dir / f"{fname}.jsonl"
        if not f.exists():
            return False
        n = sum(1 for _ in f.open())
        if n < exp:
            return False
    return True


def model_progress(model_name: str) -> tuple[int, int]:
    """Return (records_done, total_expected)."""
    slug = model_name.replace("/", "_")
    raw_dir = RESULTS_DIR / slug
    if not raw_dir.exists():
        return 0, TOTAL_EXPECTED
    done = 0
    for fname in EXPECTED:
        f = raw_dir / f"{fname}.jsonl"
        if f.exists():
            done += sum(1 for _ in f.open())
    return done, TOTAL_EXPECTED


def print_status():
    print(f"\n{'Model':<55} {'Done':>7}/{TOTAL_EXPECTED}  {'%':>4}  Status")
    print("-" * 95)
    n_complete = 0
    for model, size, provider in ALL_MODELS:
        done, total = model_progress(model)
        pct = int(100 * done / total)
        if done == total:
            status = "COMPLETE"
            n_complete += 1
        elif done > 0:
            status = "IN PROGRESS"
        else:
            status = "NOT STARTED"
        print(f"{model:<55} {done:>7}/{total}  {pct:>3}%  {status}")
    print(f"\n{n_complete}/{len(ALL_MODELS)} complete")


# ── Runner ─────────────────────────────────────────────────────────────────────

_print_lock = Lock()


def log(msg: str):
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_model_subprocess(model_name: str, size: float, provider: str, key: str) -> int:
    slug = model_name.replace("/", "_").replace(".", "-")
    log_path = LOGS_DIR / f"{slug}.log"
    cmd = [
        PYTHON, "-u", RUNNER,  # -u: unbuffered stdout/stderr → log files update in real time
        "--model", model_name,
        "--size", str(int(size) if size == int(size) else size),
        "--provider", provider,
        "--key", key,
    ]
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n{'='*60}\nSTART {model_name}  {time.strftime('%Y-%m-%dT%H:%M:%S')}\n{'='*60}\n")
        lf.flush()
        proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, cwd=str(ROOT))
        rc = proc.wait()
        lf.write(f"\nEND rc={rc}  {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
    return rc


def worker(model_name: str, size: float, provider: str,
           nim_key_queue: Queue, deepseek_key: str | None,
           active_set: set, active_lock: Lock):
    """Thread: grab a key, run model, return key."""
    if provider == "deepseek":
        key = deepseek_key
        key_id = "deepseek"
    else:
        key_id, key = nim_key_queue.get()  # blocks until a key is free

    with active_lock:
        active_set.add(model_name)

    log(f"START  {model_name} ({size}B)  [key {key_id}]")
    t0 = time.monotonic()

    try:
        rc = run_model_subprocess(model_name, size, provider, key)
        elapsed_h = (time.monotonic() - t0) / 3600
        done, total = model_progress(model_name)
        pct = int(100 * done / total)
        log(f"DONE   {model_name}  rc={rc}  {elapsed_h:.1f}h  {pct}% complete")
    finally:
        with active_lock:
            active_set.discard(model_name)
        if provider == "nim":
            nim_key_queue.put((key_id, key))


def status_printer(active_set: set, active_lock: Lock, stop_flag: list):
    while not stop_flag[0]:
        time.sleep(300)  # print every 5 min
        if stop_flag[0]:
            break
        with active_lock:
            names = sorted(active_set)
        if names:
            log(f"ACTIVE ({len(names)}): {', '.join(names)}")


def main():
    parser = argparse.ArgumentParser(description="Parallel MSES evaluation orchestrator")
    parser.add_argument("--status", action="store_true", help="Print status and exit")
    parser.add_argument("--dry-run", action="store_true", help="Show what would run, then exit")
    args = parser.parse_args()

    if args.status:
        print_status()
        return

    # Build todo list (skip complete models)
    todo = []
    skipped = 0
    for model, size, provider in ALL_MODELS:
        if check_complete(model):
            skipped += 1
        else:
            todo.append((model, size, provider))

    if args.dry_run:
        print(f"Would run {len(todo)} models (skipping {skipped} complete):")
        for model, size, provider in todo:
            done, total = model_progress(model)
            pct = int(100 * done / total)
            print(f"  {model:<55} {pct:>3}% done  [{provider}]")
        return

    if not todo:
        print("All models complete!")
        return

    print(f"Running {len(todo)} models (skipping {skipped} complete)")
    print(f"NIM keys available: {len(NIM_KEYS)}")
    print(f"Max parallel NIM jobs: {len(NIM_KEYS)}")
    print(f"Logs → {LOGS_DIR}/")

    # Build NIM key pool
    nim_key_queue: Queue = Queue()
    for i, k in enumerate(NIM_KEYS):
        nim_key_queue.put((i, k))

    active_set: set = set()
    active_lock = Lock()
    stop_flag = [False]

    # Background status printer
    status_thread = Thread(
        target=status_printer,
        args=(active_set, active_lock, stop_flag),
        daemon=True,
    )
    status_thread.start()

    # Launch one thread per model; threads block on the key queue
    threads = []
    for model, size, provider in todo:
        t = Thread(
            target=worker,
            args=(model, size, provider, nim_key_queue, DEEPSEEK_KEY,
                  active_set, active_lock),
            daemon=False,
        )
        t.start()
        threads.append(t)
        time.sleep(0.2)  # slight stagger to avoid thundering herd

    for t in threads:
        t.join()

    stop_flag[0] = True
    log("All model threads finished.")
    print_status()


if __name__ == "__main__":
    main()
