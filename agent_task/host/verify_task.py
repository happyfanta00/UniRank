#!/usr/bin/env python3
"""Measure the baseline of the graph-optimization task in the sandbox (host side).

    python3 agent_task/host/verify_task.py [--gpu 1] [--cpus G1] [--repeats 3]

Runs the unmodified graph_opt.py through the official evaluation in a non-interactive sandbox
with the run's GPU / CPU allocation: `--repeats` times on the dev samples (the agent's view)
and once on the hidden samples. Writes $UNIRANK_AGENT_ROOT/baseline.json, which new_run.py
uses for the baseline value, the run-to-run noise and the runtime quoted in the prompt.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import exec_host  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--cpus", default="G1", choices=list(common.CPU_SLOTS))
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    cpus = common.CPU_SLOTS[a.cpus]
    task_dir = common.VERIFY_ROOT / time.strftime("%Y%m%d_%H%M%S") / "task"
    snap = exec_host.baseline_snapshot()
    results = []
    for i in range(a.repeats):
        r = exec_host.run_exec(task_dir, snapshot=snap, name=f"dev_{i + 1}", eval_split="dev",
                               gpu=a.gpu, cpus=cpus)
        print(f"dev run {i + 1}: success={r['success']} metric={r['metric']} wall={r['wall_s']} s", flush=True)
        results.append(r)
    hidden = exec_host.run_exec(task_dir, snapshot=snap, name="hidden_1", eval_split="hidden",
                                gpu=a.gpu, cpus=cpus)
    print(f"hidden run: success={hidden['success']} metric={hidden['metric']} wall={hidden['wall_s']} s", flush=True)
    if not all(r["success"] for r in results + [hidden]):
        for r in results + [hidden]:
            if not r["success"]:
                print(json.dumps({k: r[k] for k in ("name", "sandbox_output_tail", "val_info")}, indent=1)[-3000:])
        raise SystemExit("baseline evaluation failed")
    vals = [r["metric"] for r in results]
    med = statistics.median(vals)
    info = results[0]["val_info"]
    baseline = {
        "measured": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": a.gpu, "cpu_slot": a.cpus,
        "dev_runs": vals, "baseline_val": med,
        "baseline_noise_pct": round((max(vals) - min(vals)) / med * 100, 2),
        "val_seconds": round(max(r["exec"]["duration_s"] for r in results), 1),
        "hidden_val": hidden["metric"],
        "latency_ms_batch_4096": info["latency_ms_batch_4096"],
        "other_batch_sizes": info["other_batch_sizes"],
        "auc_reference_dev": info["auc_reference"], "max_auc_drop_dev": info["max_auc_drop"],
        "compile_seconds": info["compile_seconds"], "graph_nodes": info["graph_nodes"],
        "triton_kernels": info["triton_kernels"], "verify_dir": str(task_dir.parent),
    }
    common.BASELINE_JSON.write_text(json.dumps(baseline, indent=1))
    print(json.dumps(baseline, indent=1))


if __name__ == "__main__":
    main()
