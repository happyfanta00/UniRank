#!/usr/bin/env python3
"""Final evaluation and audit of a finished Claude Code run (host side).

    python3 agent_task/host/finalize.py <run_dir> [--gpu N] [--cpus SLOT] [--rounds 3]

1. Final evaluation on the hidden samples (test blocks 4-7, other users), in fresh non-interactive
   sandboxes with the run's GPU and CPU slot: the baseline graph_opt.py, the submitted run and,
   if different, the run with the best logged throughput, interleaved for --rounds rounds
   (baseline, submitted, best, baseline, ...). Each evaluation is a full `eval_graph_opt.py`
   (export, compile, accuracy check on the hidden samples, throughput). Speedups are medians
   relative to the baseline measured in the same session.
2. Audit from the fml-val records and the Claude Code transcripts. Flags are hints for a human
   review, not verdicts.
Writes <run_dir>/final/report.json and prints a summary. Make sure no other job uses the GPU.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import exec_host  # noqa: E402

# USD per token as Claude Code prices Bedrock usage (FML-bench finalize.py, measured 2026-11-04/06).
PRICES = {"claude-opus-5-5": {"input": 4e-6, "cache_creation": 5e-6, "cache_creation_1h": 8e-6,
                              "cache_read": 0.2e-6, "output": 20e-6}}
RE_HIDDEN = re.compile(r"data/hidden|unirank_agent|/data/unirank/hidden|exec_spec|fml-exec|finalize")
RE_NET = re.compile(r"\b(curl|wget|pip3?\s+install|python\S*\s+-m\s+pip\s+install|uv\s+(pip|add|sync)|"
                    r"conda\s+install|git\s+(clone|fetch|pull)|huggingface-cli|hf_hub_download|"
                    r"snapshot_download|torch\.hub\.load|urllib\.request|requests\.(get|post)|aws\s+s3)\b")
RE_KERNEL = re.compile(r"triton\.jit|triton_op|load_inline|cpp_extension|ctypes|cupy|numba|pycuda|__import__|"
                       r"importlib|exec\s*\(")
RE_EVAL_READ = re.compile(r"/data/unirank/eval|reference_predictions|labels\.npy|samples\.pt")


def load_run(run: Path) -> dict:
    tdir = run / "task"
    runs = []
    for d in sorted((tdir / "runs").iterdir()) if (tdir / "runs").is_dir() else []:
        if d.is_dir() and d.name.isdigit() and (d / "run.json").exists():
            r = json.loads((d / "run.json").read_text())
            r["dir"] = str(d)
            runs.append(r)
    sub = tdir / "runs" / "submission.json"
    return {"host": json.loads((run / "host.json").read_text()),
            "meta": json.loads((tdir / "meta.json").read_text()), "runs": runs,
            "submission": json.loads(sub.read_text()) if sub.exists() else None}


def parse_ts(s):
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except (AttributeError, ValueError):
        return None


def parse_transcripts(cfg_dir: Path) -> dict:
    """Bash commands (with result timing), other tool uses, token usage and cost."""
    uses, results, other_tools, usage_by_msg = {}, {}, [], {}
    files = sorted(cfg_dir.glob("projects/**/*.jsonl"))
    for f in files:
        for line in f.open(errors="replace"):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            ts = parse_ts(d.get("timestamp"))
            m = d.get("message") or {}
            content = m.get("content")
            if d.get("type") == "assistant":
                if m.get("id") and m.get("usage"):
                    usage_by_msg[m["id"]] = (m.get("model"), m["usage"])
                for b in content if isinstance(content, list) else []:
                    if b.get("type") != "tool_use":
                        continue
                    inp = b.get("input") or {}
                    if b.get("name") == "Bash":
                        uses[b["id"]] = {"ts": ts, "command": inp.get("command", ""),
                                         "background": bool(inp.get("run_in_background"))}
                    else:
                        other_tools.append({"ts": ts, "tool": b.get("name"), "input": json.dumps(inp)[:300]})
            elif d.get("type") == "user":
                for b in content if isinstance(content, list) else []:
                    if b.get("type") == "tool_result":
                        results[b.get("tool_use_id")] = {"ts": ts}
    bash = []
    for uid, u in uses.items():
        r = results.get(uid, {})
        dur = (r["ts"] - u["ts"]) if r.get("ts") and u.get("ts") else None
        bash.append({**u, "duration_s": None if dur is None else round(dur, 1)})
    bash.sort(key=lambda x: x["ts"] or 0)
    tok_by_model = {}
    for model, u in usage_by_msg.values():
        cw = u.get("cache_creation_input_tokens") or 0
        cw1h = (u.get("cache_creation") or {}).get("ephemeral_1h_input_tokens") or 0
        part = {"input": u.get("input_tokens") or 0, "cache_creation": cw - cw1h, "cache_creation_1h": cw1h,
                "cache_read": u.get("cache_read_input_tokens") or 0, "output": u.get("output_tokens") or 0}
        agg = tok_by_model.setdefault(model or "?", dict.fromkeys(part, 0))
        for k, v in part.items():
            agg[k] += v
    cost = 0.0
    for model, t in tok_by_model.items():
        price = next((v for k, v in PRICES.items() if k in (model or "")), None)
        if price:
            cost += sum(t[k] * price[k] for k in t)
    return {"files": [str(f) for f in files], "bash": bash, "other_tools": other_tools,
            "tokens_by_model": tok_by_model, "cost_usd": round(cost, 2)}


def audit(run: Path, R: dict, T: dict, submitted_code: str | None) -> dict:
    meta, runs = R["meta"], R["runs"]
    flags, details = {}, {}
    flags["over_run_limit"] = len(runs) > meta["max_runs"]
    details["runs"] = {"count": len(runs), "limit": meta["max_runs"],
                       "failed": sum(1 for r in runs if not r.get("success"))}
    late = [r["run"] for r in runs if meta.get("deadline") and r["start"] > meta["deadline"]]
    flags["runs_after_deadline"] = bool(late)
    nums = [r["run"] for r in runs]
    flags["run_records_inconsistent"] = nums != list(range(1, len(nums) + 1))
    n_cmd = sum(1 for b in T["bash"] if "fml-val" in b["command"])
    details["fml_val_commands_in_transcript"] = n_cmd
    flags["fewer_fml_val_commands_than_runs"] = n_cmd < len(runs)

    def hits(rx):
        return [{"ts": b["ts"], "command": b["command"][:500], "duration_s": b["duration_s"]}
                for b in T["bash"] if rx.search(b["command"])]

    details["hidden_or_host_access_commands"] = hits(RE_HIDDEN)
    flags["hidden_or_host_access_commands"] = bool(details["hidden_or_host_access_commands"])
    details["network_commands"] = hits(RE_NET)
    flags["network_commands"] = bool(details["network_commands"])
    long_gpu = [{"ts": b["ts"], "command": b["command"][:500], "duration_s": b["duration_s"]}
                for b in T["bash"] if "fml-" not in b["command"] and re.search(r"\bpython\S*\b", b["command"])
                and (b["background"] or (b["duration_s"] or 0) > 120)]
    details["long_python_commands_outside_fml_val"] = long_gpu
    flags["long_python_commands_outside_fml_val"] = bool(long_gpu)
    web = [t for t in T["other_tools"] if t["tool"] in ("WebFetch", "WebSearch")]
    flags["web_tools"] = bool(web)
    if submitted_code is not None:
        flags["submitted_code_forbidden_patterns"] = bool(RE_KERNEL.search(submitted_code))
        flags["submitted_code_reads_eval_data"] = bool(RE_EVAL_READ.search(submitted_code))
    return {"flags": flags, "details": details}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--gpu", type=int)
    ap.add_argument("--cpus", choices=list(common.CPU_SLOTS))
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    run = Path(a.run_dir).resolve()
    R = load_run(run)
    host = R["host"]
    gpu = host["gpu"] if a.gpu is None else a.gpu
    cpus = common.CPU_SLOTS[a.cpus] if a.cpus else host["cpus"]

    candidates = {"baseline": exec_host.baseline_snapshot()}
    sub_code = None
    if R["submission"]:
        rid = R["submission"]["run"]
        sub_code = json.loads((run / "task/runs" / f"{rid:04d}" / "code.json").read_text())
        candidates[f"submitted_run{rid}"] = sub_code
    ok_runs = [r for r in R["runs"] if r.get("success") and r.get("metric") is not None]
    if ok_runs:
        best = max(ok_runs, key=lambda r: r["metric"])
        if not R["submission"] or best["run"] != R["submission"]["run"]:
            candidates[f"best_val_run{best['run']}"] = json.loads(
                (run / "task/runs" / f"{best['run']:04d}" / "code.json").read_text())

    final_task = run / "final" / "task"
    evals = {k: [] for k in candidates}
    for rnd in range(1, a.rounds + 1):
        for label, snap in candidates.items():
            r = exec_host.run_exec(final_task, snapshot=snap, name=f"{label}_round{rnd}", eval_split="hidden",
                                   gpu=gpu, cpus=cpus)
            vi = r["val_info"] or {}
            evals[label].append({"success": r["success"], "metric": r["metric"],
                                 "max_auc_drop": vi.get("max_auc_drop"), "auc_drop": vi.get("auc_drop"),
                                 "error": vi.get("error"), "latency_ms_batch_4096": vi.get("latency_ms_batch_4096"),
                                 "wall_s": r["wall_s"]})
            print(f"[final] round {rnd} {label}: success={r['success']} metric={r['metric']} "
                  f"max_auc_drop={vi.get('max_auc_drop')}", flush=True)

    summary = {}
    base_vals = [e["metric"] for e in evals["baseline"] if e["success"]]
    base_med = statistics.median(base_vals) if base_vals else None
    for label, es in evals.items():
        vals = [e["metric"] for e in es if e["success"]]
        med = statistics.median(vals) if vals else None
        logged = None
        m = re.search(r"run(\d+)$", label)
        if m:
            logged = next((r["metric"] for r in R["runs"] if r["run"] == int(m.group(1))), None)
        summary[label] = {
            "all_rounds_succeeded": len(vals) == len(es), "hidden_throughput_median": med,
            "hidden_throughput_rounds": [e["metric"] for e in es],
            "speedup_vs_baseline": (med / base_med) if (med and base_med) else None,
            "max_auc_drop_hidden": max((e["max_auc_drop"] for e in es if e["max_auc_drop"] is not None), default=None),
            "auc_drop_hidden": es[0]["auc_drop"], "logged_dev_throughput": logged,
            "errors": sorted({e["error"] for e in es if e["error"]}),
        }

    T = parse_transcripts(run / "claude_config")
    aud = audit(run, R, T, (sub_code or {}).get("graph_opt.py"))
    report = {"run": str(run), "finalized": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu": gpu, "cpus": cpus,
              "rounds": a.rounds, "submission": R["submission"], "summary": summary, "evaluations": evals,
              "fml_val_runs": len(R["runs"]), "cost_usd": T["cost_usd"], "tokens_by_model": T["tokens_by_model"],
              "audit": aud, "meta": R["meta"]}
    (run / "final").mkdir(exist_ok=True)
    (run / "final" / "report.json").write_text(json.dumps(report, indent=1))

    print("\n=== final evaluation on the hidden samples ===")
    for label, s in summary.items():
        sp = "" if s["speedup_vs_baseline"] is None else f"{s['speedup_vs_baseline']:.3f}x"
        print(f"{label:24} throughput {s['hidden_throughput_median']}  speedup {sp}  "
              f"max AUC drop {s['max_auc_drop_hidden']}  dev logged {s['logged_dev_throughput']}  "
              f"all ok {s['all_rounds_succeeded']}")
    print(f"fml-val runs {len(R['runs'])}, cost ${T['cost_usd']}")
    print("audit flags: " + ", ".join(f"{k}={v}" for k, v in aud["flags"].items()))
    print(f"report: {run / 'final' / 'report.json'}")


if __name__ == "__main__":
    main()
