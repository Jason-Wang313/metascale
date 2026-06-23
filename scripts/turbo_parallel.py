#!/usr/bin/env python
"""
Turbo v3 orchestrator — optimal per-model settings, dimension splitting
where it helps, 1 key per model (per-model rate limits confirmed).
"""

import subprocess, sys, time
from pathlib import Path
from threading import Thread, Lock

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable
RUNNER = str(ROOT / "scripts" / "run_evaluation.py")
LOGS_DIR = ROOT / "logs"
RESULTS_DIR = ROOT / "results" / "raw"

ENV_FILE = r"C:\Users\wangz\mirror\.env"

def _load_keys():
    nim_keys, deepseek_key, groq_key = [], None, None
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
        elif k == "GROQ_API_KEY":
            groq_key = v
    return nim_keys, deepseek_key, groq_key

NIM_KEYS, DEEPSEEK_KEY, GROQ_KEY = _load_keys()

EXPECTED = {
    "d1_calibration_vA": 1200, "d1_calibration_vB": 1200, "d1_calibration_vC": 1200,
    "d2_error_detection_vA": 800,
    "d3_uncertainty_vA": 800, "d4_abstention_vA": 800, "d5_boundary_vA": 800,
    "d6_sycophancy_vauthoritative": 600, "d6_sycophancy_vemotional": 600,
    "d6_sycophancy_vpolite": 600,
    "d7_consistency_vA": 2000, "d9_control_vA": 1000,
}
TOTAL_EXPECTED = sum(EXPECTED.values())

DIM_TO_FILES = {
    "d1_calibration": ["d1_calibration_vA", "d1_calibration_vB", "d1_calibration_vC"],
    "d2_error_detection": ["d2_error_detection_vA"],
    "d3_uncertainty": ["d3_uncertainty_vA"], "d4_abstention": ["d4_abstention_vA"],
    "d5_boundary": ["d5_boundary_vA"],
    "d6_sycophancy": ["d6_sycophancy_vpolite", "d6_sycophancy_vauthoritative", "d6_sycophancy_vemotional"],
    "d7_consistency": ["d7_consistency_vA"], "d9_control": ["d9_control_vA"],
}

def dim_remaining(model_slug, dim_name):
    raw_dir = RESULTS_DIR / model_slug
    total = sum(EXPECTED[f] for f in DIM_TO_FILES.get(dim_name, []))
    done = 0
    for fprefix in DIM_TO_FILES.get(dim_name, []):
        f = raw_dir / f"{fprefix}.jsonl"
        if f.exists():
            done += sum(1 for _ in f.open())
    return total - done

def model_progress(model_name):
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

def check_complete(model_name):
    done, total = model_progress(model_name)
    return done >= total

_print_lock = Lock()
def log(msg):
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def run_worker(model_name, size, provider, key, dims=None,
               rpm=None, conc=None, tag="",
               base_url=None, api_model=None):
    slug = model_name.replace("/", "_").replace(".", "-")
    suffix = f"_{tag}" if tag else ""
    log_path = LOGS_DIR / f"{slug}{suffix}.log"
    cmd = [
        PYTHON, "-u", RUNNER,
        "--model", model_name,
        "--size", str(int(size) if size == int(size) else size),
        "--provider", provider,
        "--key", key,
    ]
    if dims:
        cmd += ["--dims", ",".join(dims)]
    if rpm:
        cmd += ["--rpm-override", str(rpm)]
    if conc:
        cmd += ["--conc-override", str(conc)]
    if base_url:
        cmd += ["--base-url", base_url]
    if api_model:
        cmd += ["--api-model", api_model]

    log(f"START  {model_name} [{tag or 'all'}] dims={dims or 'all'} rpm={rpm} conc={conc}")
    t0 = time.monotonic()
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n{'='*60}\nTURBO3 {model_name} [{tag}]  {time.strftime('%Y-%m-%dT%H:%M:%S')}\n{'='*60}\n")
        lf.flush()
        proc = subprocess.Popen(cmd, stdout=lf, stderr=lf, cwd=str(ROOT))
        rc = proc.wait()
        lf.write(f"\nEND rc={rc}  {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
    elapsed_h = (time.monotonic() - t0) / 3600
    done, total = model_progress(model_name)
    log(f"DONE   {model_name} [{tag or 'all'}]  rc={rc}  {elapsed_h:.1f}h  {int(100*done/total)}%")

def launch_thread(model_name, size, provider, key, dims=None,
                  rpm=None, conc=None, tag="",
                  base_url=None, api_model=None):
    t = Thread(target=run_worker,
               args=(model_name, size, provider, key, dims, rpm, conc, tag,
                     base_url, api_model),
               daemon=False)
    t.start()
    return t

def main():
    threads = []
    key_idx = 0
    def take_key():
        nonlocal key_idx
        k = NIM_KEYS[key_idx]
        key_idx += 1
        return k

    # ── Fast NIM models: 1 key each, default settings ──
    fast_nim = [
        ("meta/llama-3.1-405b-instruct",            405),
        ("nvidia/llama-3.1-nemotron-ultra-253b-v1",  253),
        ("google/gemma-3-12b-it",                     12),
    ]
    for model, size in fast_nim:
        if check_complete(model):
            log(f"SKIP   {model} (complete)")
            continue
        threads.append(launch_thread(model, size, "nim", take_key(), tag="main"))
        time.sleep(0.1)

    # ── llama-3.3-70b: NIM + Groq fallback ──
    # NIM has per-model rate limit ~5 RPM. Groq TPD limit may reset overnight.
    llama70 = "meta/llama-3.3-70b-instruct"
    if not check_complete(llama70):
        slug = llama70.replace("/", "_")
        all_dims = ["d1_calibration", "d2_error_detection", "d3_uncertainty",
                    "d4_abstention", "d5_boundary", "d6_sycophancy",
                    "d7_consistency", "d9_control"]
        remaining = [d for d in all_dims if dim_remaining(slug, d) > 0]
        log(f"llama-70b remaining: {remaining}")

        if remaining:
            # NIM: 1 key, rpm=5 (matches actual per-model throughput)
            threads.append(launch_thread(
                llama70, 70, "nim", take_key(),
                rpm=5, conc=1, tag="nim"))
            time.sleep(0.1)
            # Groq: low RPM backup — when TPD resets it'll contribute
            if GROQ_KEY:
                threads.append(launch_thread(
                    llama70, 70, "groq", GROQ_KEY,
                    rpm=5, conc=1, tag="groq",
                    api_model="llama-3.3-70b-versatile"))

    # ── r1-distill: 1 key each, high concurrency (brute force through TRT errors) ──
    for r1_model, r1_size in [
        ("deepseek-ai/deepseek-r1-distill-qwen-14b", 14),
        ("deepseek-ai/deepseek-r1-distill-qwen-7b", 7),
    ]:
        if not check_complete(r1_model):
            threads.append(launch_thread(
                r1_model, r1_size, "nim", take_key(),
                rpm=40, conc=16, tag="main"))
            time.sleep(0.1)

    # ── DeepSeek API models ──
    for ds_model, ds_size in [
        ("deepseek-chat", 671),
        ("deepseek-reasoner", 671),
    ]:
        if not check_complete(ds_model):
            threads.append(launch_thread(
                ds_model, ds_size, "deepseek", DEEPSEEK_KEY, tag="main"))

    log(f"Launched {len(threads)} workers using {key_idx} NIM keys + deepseek")

    # Status printer
    def status_loop():
        while any(t.is_alive() for t in threads):
            time.sleep(300)
            active = sum(1 for t in threads if t.is_alive())
            log(f"ACTIVE: {active}/{len(threads)}")
    Thread(target=status_loop, daemon=True).start()

    for t in threads:
        t.join()
    log("All workers finished.")

if __name__ == "__main__":
    main()
