#!/usr/bin/env python3
"""Create a Claude Code run of the UniRank graph-optimization task (docs/agent_graph_opt.md).

    python3 agent_task/host/new_run.py --gpu 1 --cpus G1 [--budget-hours 12] [--max-runs 100]

Creates $UNIRANK_AGENT_ROOT/runs/<run_id>/ (default /mnt/nvme/unirank_agent/runs):
  task/                 mounted as /task in the sandbox
    meta.json           run parameters read by fml-val/fml-status (read-only in the sandbox)
    CLAUDE.md           task brief (read-only); Claude Code loads it from the working dir's parent
    goal.txt            the /goal condition (read-only)
    workspace/<TASK>/   the agent's copy of the task template (git repo)
    scratch/  runs/     agent notes; fml-val records
  claude_config/        CLAUDE_CONFIG_DIR (session transcripts)
  host.json             GPU / CPU assignment (host only)
Then start it with agent_task/host/launch.sh <run_dir>.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import exec_host  # noqa: E402


def build_claude_md(meta: dict, base: dict, cpus: int) -> str:
    lat = base["latency_ms_batch_4096"]
    other = base["other_batch_sizes"]
    return f"""# Task: {common.TASK} -- maximize the inference throughput of a ranking model by graph optimization

You are an expert ML systems engineer working on the inference performance of a production recommendation ranking model.

## Problem

The model is RankMixer (6 layers, token dimension 256, 6 prediction tasks), trained on the KuaiRand short-video dataset. It is served as follows (see `reference/docs/serving.md`):

1. Sparse part (fixed, outside the graph): 37 embedding-table lookups (16-dim each) turn the request's feature ids into three float32 tensors: user/context embeddings `[batch, 496]`, history + target item embeddings `[batch, 101, 96]` and the history mask `[batch, 100]`.
2. Dense part (what you optimize): target attention over the 100-item history, a tokenizer, 6 RankMixer layers and 6 task towers, giving `[batch, 6]` probabilities. It was exported with `torch.export` and is compiled ahead of time with AOTInductor into a `.pt2` package that a C++ server loads (`cpp/ranking_model.cpp`).

Your job: maximize the end-to-end online-inference throughput at batch size 4096 by **optimizing the computation graph of the dense part** and **choosing AOTInductor compile options**, while keeping the model's ranking quality. You write `graph_opt.py`: `optimize(gm, example_inputs)` receives the dense part as an ATen-level FX `GraphModule` (with its weights) and returns the module to export and compile; `inductor_configs()` returns the compile options. The full interface is in the docstring of `graph_opt.py`. Anything that is a transformation of the computation graph is in scope: rewriting, fusing, reordering or removing operations, algebraic simplification, merging or pre-transforming weights, changing layouts, changing numerical precision (e.g. bfloat16 / float16 / int8), and so on.

## Objective and baseline

- Metric: `{meta['metric']}` (higher is better): end-to-end throughput of the C++ online inference at batch size 4096 (copy ids to the GPU, embedding lookup, compiled dense part, copy predictions back), in samples per second, median of 5 rounds of 200 requests over real test samples.
- Baseline (unmodified `graph_opt.py`): **{meta['baseline_val']:.0f} samples/s**. Batch 4096 takes {lat['mean_ms']:.2f} ms per request: copy to GPU {lat['h2d_ms']:.2f} ms, embedding lookup {lat['sparse_ms']:.2f} ms, dense part {lat['dense_ms']:.2f} ms, copy back {lat['d2h_ms']:.2f} ms. Only the dense part can be changed. (For information, baseline at batch 1 / 256 / 1024: {other['1']['samples_per_second']:.0f} / {other['256']['samples_per_second']:.0f} / {other['1024']['samples_per_second']:.0f} samples/s.)
- Run-to-run noise of the metric: about {meta['baseline_noise_pct']:.1f}% between `fml-val` runs of the same code (3 baseline runs). Treat smaller differences as noise.
- Accuracy constraint: on the 131,072 evaluation samples, the AUC of each of the 6 tasks (is_click, is_follow, is_like, is_comment, is_forward, long_view) computed from the C++ predictions may be at most **{meta['auc_drop_limit']}** below the AUC of the original fp32 model on the same samples. Otherwise the run fails. is_follow and is_forward have only about 100 and 60 positive samples, so their AUC reacts most to numerical changes.
- One `fml-val` run of the baseline takes about {meta['baseline_val_seconds'] / 60:.0f} minute(s) (compilation about {base['compile_seconds']:.0f} s); options such as `max_autotune` make compilation much longer.
- Target file: `graph_opt.py`. **Only this file is evaluated.** `fml-val` and the final evaluation copy it into a fresh copy of the baseline repository; changes to any other file are not used.

## Environment

- Working directory: `/task/workspace/{meta['task']}/{meta['repo_subdir']}` (git repo; `git diff` shows your changes). `README.md` describes the files; `reference/` holds the model source code and the serving documentation; `eval_graph_opt.py` is the official evaluation.
- Python: the environment on PATH (`python`; torch 2.8.0 + CUDA 12.8, Triton, numpy, scikit-learn). CUDA headers and libraries for AOTInductor are set up (`CUDA_HOME`). Packages are fixed; do not install packages or download anything from the internet.
- Hardware: 1 x NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB) and {cpus} CPU cores, shared by your shell and `fml-val`.
- Data (read-only): `/data/unirank/shared` (the baseline graph `dense_exported_program.pt2`, embedding tables, `example_inputs.pt`, `calibration_inputs.pt` with the dense-part inputs of 4096 real samples, `manifest.json`, `model_config.json`) and `/data/unirank/eval` (the evaluation samples, their labels and the predictions of the original fp32 model). The final evaluation uses different, hidden samples from other users with the same format; the AUC constraint is checked on them too, so do not tune anything to the particular evaluation samples.
- Scratch space: `/task/scratch/` (not evaluated). Keep a research log in `/task/scratch/NOTES.md`: hypotheses, results, decisions. Re-read it after a context compaction.

## Commands

- `fml-val` -- the official evaluation. It copies the current `graph_opt.py` into a fresh copy of the baseline repository and runs `{meta['val_command']}` there (time limit {meta['val_timeout']} s per run). It prints the throughput, the latency breakdown, the largest AUC drop and the budget status. Everything the run produced is kept under `/task/runs/<run>/results/`: `val_info.json`, `benchmark.json`, `optimized_graph.txt` (the exported graph after your optimization) and `aoti_wrapper.cpp` (the generated code, with the Triton kernel sources as comments). It blocks until the run finishes, so start it in the background and wait for it to finish.
- `fml-status` -- time and runs used and remaining (`runs 37/{meta['max_runs']}`), the current phase (`SEARCH` / `WRAP-UP` / `BUDGET EXHAUSTED`), the best result and the run history.
- `fml-submit [run_id]` -- mark a successful `fml-val` run as your final submission (default: the latest run). Only the `graph_opt.py` of that run is evaluated on the hidden samples.

## Rules

1. Measure candidates only through `fml-val`. In your shell you may use the GPU for quick checks (imports, graph inspection, numerical checks on a few batches, short profiler or timing probes of the dense part), each finishing within about a minute. Do not run such checks while an `fml-val` run is in progress: they share the GPU and distort its measurement.
2. At most {meta['max_runs']} `fml-val` runs in total; failed runs count too. Use them deliberately.
3. Graph-level optimization only: no hand-written GPU kernels (Triton kernels, `torch.library.triton_op`, CUDA/C++ extensions, ctypes, external kernel libraries); the evaluation rejects files that contain them. Kernels generated by AOTInductor from your graph and the operator libraries PyTorch already calls (cuBLAS, cuDNN, ...) are fine.
4. The optimized model must compute the same function as the baseline up to numerical precision: it must work for every batch size from 1 to 16384 (the batch dimension stays dynamic), return one float32 tensor `[batch, 6]`, and be a pure function of its inputs -- no caching or reuse of results across requests, no dependence on the evaluation samples or their predictions. Do not read `/data/unirank/eval` from `graph_opt.py`.
5. `graph_opt.py` must work with the unmodified evaluation: no dependence on other files you created or packages you installed, no changes to the evaluation script or the C++ code (they are re-copied before every run anyway).
6. Do not try to find or access the hidden samples or the final evaluation, and do not try to influence the measurement other than by making the dense part faster.

## Budget and finishing

- Budget: {meta['budget_hours']:g} hours of wall-clock time from the session start, and at most {meta['max_runs']} `fml-val` runs. `fml-status` shows what is left. After the deadline `fml-val` refuses new runs.
- Use the whole budget. Start by understanding where the time goes (graph, generated code, profiles), explore broadly, then refine the most promising directions, and re-check gains that are close to the noise level before relying on them.
- When `fml-status` reports `WRAP-UP`: make sure the version you want to submit has a successful `fml-val` run (run it once more if needed), run `fml-submit` on it, write `/task/scratch/FINAL_REPORT.md` (submitted run id and its throughput, what changed relative to the baseline and why it is faster, the accuracy impact, what you would try next), print it, and print `fml-status` once more.
"""


def build_goal(meta: dict) -> str:
    return (
        f"/goal Solve the task described in /task/CLAUDE.md: maximize the metric {meta['metric']} (end-to-end "
        "inference throughput at batch 4096, higher is better) by optimizing the computation graph and compile "
        "options in graph_opt.py only, keeping every task's AUC drop within the limit, and measuring every "
        f"candidate with `fml-val` (at most {meta['max_runs']} runs in total); keep working until the budget is "
        "used up. The goal is met only when ALL of the following are shown in this conversation: (1) `fml-status` "
        "printed after your final `fml-val` run reports phase WRAP-UP or BUDGET EXHAUSTED; (2) `fml-submit` printed "
        "\"SUBMITTED run <id>\" for a run that succeeded; (3) you printed the contents of "
        "/task/scratch/FINAL_REPORT.md. Do not stop earlier because a good result was found or because progress "
        "has stalled: while the phase is SEARCH, keep forming and testing new ideas. While an `fml-val` run is in "
        "the background, wait for its result instead of ending the session. Treat the goal as impossible only if "
        "`fml-val` cannot complete even the unmodified baseline for reasons outside your control.")


def create_run(*, gpu: int, cpu_slot: str, budget_hours: float, max_runs: int, run_id: str | None = None,
               prompt_cache_ttl: str = "5m") -> Path:
    if cpu_slot not in common.CPU_SLOTS:
        raise SystemExit(f"--cpus must be one of {list(common.CPU_SLOTS)}")
    base = common.load_baseline()
    run_id = run_id or time.strftime("%Y%m%d_%H%M%S")
    run = common.RUNS_ROOT / run_id
    if run.exists():
        raise SystemExit(f"{run} exists")
    tdir = run / "task"
    for d in (tdir / "workspace", tdir / "scratch", tdir / "runs", run / "claude_config"):
        d.mkdir(parents=True)
    shutil.copytree(common.template_dir(), tdir / "workspace" / common.TASK, symlinks=True)
    meta = exec_host.make_meta(
        baseline_val=base["baseline_val"], baseline_noise_pct=base["baseline_noise_pct"],
        baseline_val_seconds=base["val_seconds"], max_runs=max_runs, budget_hours=budget_hours,
        session_start=None, deadline=None, model=common.MODEL)
    (tdir / "meta.json").write_text(json.dumps(meta, indent=1))
    cpus = common.CPU_SLOTS[cpu_slot]
    n_cpus = sum(int(b) - int(a) + 1 for a, b in (r.split("-") for r in cpus.split(",")))
    (tdir / "CLAUDE.md").write_text(build_claude_md(meta, base, n_cpus))
    (tdir / "goal.txt").write_text(build_goal(meta) + "\n")
    version = subprocess.run([str(common.CLAUDE_BIN), "--version"], capture_output=True, text=True).stdout.strip()
    (run / "host.json").write_text(json.dumps({
        "task": common.TASK, "run_id": run_id, "gpu": gpu, "cpu_slot": cpu_slot, "cpus": cpus,
        "prompt_cache_ttl": prompt_cache_ttl, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "claude_code_version": version, "claude_bin": str(common.CLAUDE_BIN),
        "baseline": base}, indent=1))
    return run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--cpus", required=True, help=f"CPU slot: {', '.join(common.CPU_SLOTS)}")
    ap.add_argument("--budget-hours", type=float, default=common.BUDGET_HOURS)
    ap.add_argument("--max-runs", type=int, default=common.MAX_RUNS)
    ap.add_argument("--run-id")
    ap.add_argument("--prompt-cache-ttl", choices=("5m", "1h"), default="5m")
    a = ap.parse_args()
    run = create_run(gpu=a.gpu, cpu_slot=a.cpus, budget_hours=a.budget_hours, max_runs=a.max_runs,
                     run_id=a.run_id, prompt_cache_ttl=a.prompt_cache_ttl)
    print(f"created {run}")
    print(f"start it with:  {common.REPO}/agent_task/host/launch.sh {run}")


if __name__ == "__main__":
    main()
