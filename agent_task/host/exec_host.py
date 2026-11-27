"""Run one evaluation of given target files in a non-interactive sandbox (host side).

Used by verify_task.py (baseline) and finalize.py (final evaluation on the hidden samples).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import common


def make_meta(**extra) -> dict:
    meta = {"task": common.TASK, "repo_subdir": common.REPO_SUBDIR, "target_files": common.TARGET_FILES,
            "val_command": common.VAL_COMMAND, "metric": common.METRIC,
            "metric_direction": common.METRIC_DIRECTION, "val_timeout": common.VAL_TIMEOUT,
            "auc_drop_limit": common.AUC_DROP_LIMIT}
    meta.update(extra)
    return meta


def prepare_host_task_dir(task_dir: Path) -> None:
    """A /task directory for host-driven evaluations (no agent, no deadline)."""
    (task_dir / "workspace").mkdir(parents=True, exist_ok=True)
    (task_dir / "out").mkdir(exist_ok=True)
    if not (task_dir / "meta.json").exists():
        (task_dir / "meta.json").write_text(json.dumps(make_meta(), indent=1))


def run_exec(task_dir: Path, *, snapshot: dict, name: str, eval_split: str, gpu: int, cpus: str,
             timeout: float | None = None) -> dict:
    """Evaluate `snapshot` ({target file: content}) once; returns exec.json + val_info.json."""
    prepare_host_task_dir(task_dir)
    out = task_dir / "out" / name
    if out.exists():
        shutil.rmtree(out)
    (task_dir / "exec_spec.json").write_text(json.dumps(
        {"snapshot": snapshot, "out": f"/task/out/{name}", "timeout": timeout}))
    args = common.bwrap_args(task_dir=task_dir, eval_split=eval_split, gpu=gpu, claude_config=None)
    t0 = time.time()
    p = subprocess.run(["taskset", "-c", cpus, shutil.which("bwrap") or "bwrap", *args, "/opt/fml/bin/fml-exec"],
                       capture_output=True, text=True)
    res = {"name": name, "eval_split": eval_split, "wall_s": round(time.time() - t0, 1),
           "sandbox_returncode": p.returncode, "sandbox_output_tail": (p.stdout + p.stderr)[-2000:]}
    for f, key in ((out / "exec.json", "exec"), (out / "results" / "val_info.json", "val_info")):
        try:
            res[key] = json.loads(f.read_text())
        except (OSError, ValueError):
            res[key] = None
    res["metric"] = (res["exec"] or {}).get("metric")
    res["success"] = bool((res["exec"] or {}).get("success"))
    return res


def baseline_snapshot() -> dict:
    repo = common.template_dir() / common.REPO_SUBDIR
    return {tf: (repo / tf).read_text() for tf in common.TARGET_FILES}
