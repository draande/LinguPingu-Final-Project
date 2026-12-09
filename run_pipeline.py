"""Run the pipeline stages 01 -> 09 in order (one script per circle in Figure 1).

  .venv/bin/python run_pipeline.py --size trial            # tiny end-to-end code check
  .venv/bin/python run_pipeline.py --size laptop           # laptop-sized real run
  .venv/bin/python run_pipeline.py --size laptop --from 5  # resume at stage 5
  .venv/bin/python run_pipeline.py --only 7                # one stage

Progress while it runs:
  - every line a stage prints is echoed here with a clock time and a "stage k/N" tag
  - a heartbeat line appears if a stage is quiet for --heartbeat seconds
  - everything is also appended to logs/pipeline.log
  - logs/status.json always holds the current stage, so another terminal can check on it
Each stage is a normal script and can also be run alone. Stages run as separate processes.
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "logs"
STAGES = {
    1: "01_prepare_data.py", 2: "02_full_cache_run.py", 3: "03_loo_labels.py", 4: "04_train_sup.py",
    5: "05_train_loo.py", 6: "06_check_scorers.py", 7: "07_main_sweep.py", 8: "08_profile_cost.py", 9: "09_analyze.py",
}
WHAT = {
    1: "HotpotQA -> splits", 2: "Qwen full vs no context", 3: "LOO answer key (slowest)", 4: "train SUP scorer",
    5: "train LOO scorer", 6: "check scorers", 7: "main sweep, all methods", 8: "time and cache size", 9: "tables and plots",
}
SIZES = {
    "trial": {1: ["--n-train", "300", "--n-dev", "60", "--n-test", "30"], 2: ["--n", "20"],
              3: ["--n-train", "40", "--n-dev", "15"], 4: ["--epochs", "3"], 5: ["--epochs", "8"],
              6: [], 7: ["--n-test", "30", "--budgets", "0.1", "0.3", "0.5"], 8: ["--n", "8"], 9: []},
    "laptop": {1: ["--n-train", "1000", "--n-dev", "200", "--n-test", "150"], 2: ["--n", "20"],
               3: ["--n-train", "60", "--n-dev", "15"], 4: ["--epochs", "3"], 5: ["--epochs", "8"],
               6: [], 7: ["--n-test", "150", "--budgets", "0.1", "0.2", "0.3", "0.5"], 8: ["--n", "8"], 9: []},
    "fit": {1: ["--n-train", "1000", "--n-dev", "200", "--n-test", "150"], 2: ["--n", "20"],
            3: ["--n-train", "20", "--n-dev", "6"], 4: ["--epochs", "3"], 5: ["--epochs", "8"],
            6: [], 7: ["--n-test", "60", "--budgets", "0.1", "0.3", "0.5"], 8: ["--n", "5"], 9: []},
    "full": {1: ["--n-train", "20000", "--n-dev", "1500", "--n-test", "1000"], 2: ["--n", "200"],
             3: ["--n-train", "3000", "--n-dev", "300"], 4: ["--epochs", "5"], 5: ["--epochs", "10"],
             6: [], 7: ["--n-test", "1000", "--budgets", "0.1", "0.2", "0.3", "0.5"], 8: ["--n", "100"], 9: []},
}
GEN_STAGES = {1, 2, 3, 7, 8}       # stages that load the generator or its tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--size", choices=SIZES, default="trial")
ap.add_argument("--from", dest="start", type=int, default=1)
ap.add_argument("--only", type=int)
ap.add_argument("--generator", help="override the frozen generator, e.g. Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--heartbeat", type=int, default=60, help="seconds of silence before a 'still running' line")
args = ap.parse_args()

LOGS.mkdir(exist_ok=True)


def fmt(sec):
    sec = int(sec)
    return f"{sec // 3600}h{sec % 3600 // 60:02d}m{sec % 60:02d}s" if sec >= 3600 else f"{sec // 60}m{sec % 60:02d}s"


def say(msg):
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with (LOGS / "pipeline.log").open("a") as f:
        f.write(line + "\n")


def set_status(**kw):
    (LOGS / "status.json").write_text(json.dumps(kw, indent=1))


def pump(stream, q):
    for line in stream:
        q.put(line)
    q.put(None)


todo = [args.only] if args.only else [s for s in STAGES if s >= args.start]
t_run = time.time()
say(f"##### run started: size={args.size} stages={todo} dtype={os.environ.get('LINGUPINGU_DTYPE', 'float32')}")
for k, s in enumerate(todo, 1):
    cmd = [sys.executable, str(ROOT / "scripts" / STAGES[s]), *SIZES[args.size][s]]
    if args.generator and s in GEN_STAGES:
        cmd += ["--generator", args.generator]
    say(f"=== stage {s} ({k}/{len(todo)}): {STAGES[s]}  [{WHAT[s]}]   total elapsed {fmt(time.time() - t_run)}")
    set_status(state="running", stage=s, script=STAGES[s], step=f"{k}/{len(todo)}",
               stage_started=datetime.now().isoformat(timespec="seconds"), run_elapsed=fmt(time.time() - t_run))
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=ROOT / "scripts", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            bufsize=1, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    q = queue.Queue()
    threading.Thread(target=pump, args=(proc.stdout, q), daemon=True).start()
    while True:
        try:
            line = q.get(timeout=args.heartbeat)
        except queue.Empty:
            say(f"    ... stage {s} still running ({fmt(time.time() - t0)} in), no output for {args.heartbeat}s")
            continue
        if line is None:
            break
        if line.strip():
            say(f"    [{s}/{len(STAGES)}] {line.rstrip()[:300]}")
    if proc.wait() != 0:
        set_status(state="failed", stage=s, script=STAGES[s], run_elapsed=fmt(time.time() - t_run))
        say(f"!!! stage {s} FAILED after {fmt(time.time() - t0)}. Fix it, then resume with: run_pipeline.py --size {args.size} --from {s}")
        sys.exit(1)
    say(f"--- stage {s} done in {fmt(time.time() - t0)}   ({k}/{len(todo)} stages finished, total {fmt(time.time() - t_run)})")
set_status(state="done", run_elapsed=fmt(time.time() - t_run))
say(f"##### ALL DONE in {fmt(time.time() - t_run)}. Results are in results/ (start with results/summary.md)")
