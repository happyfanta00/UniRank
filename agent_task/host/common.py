"""Shared definitions for the Claude Code graph-optimization task (see docs/agent_graph_opt.md).

Host-side only, standard library only. Modeled on FML-bench scripts/claude_code/common.py.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]                     # UniRank repository
HOME = Path.home()
AGENT_ROOT = Path(os.environ.get("UNIRANK_AGENT_ROOT", "/mnt/nvme/unirank_agent"))
DATA = AGENT_ROOT / "data"                                       # shared/, dev/, hidden/
TEMPLATE_ROOT = AGENT_ROOT / "template"                          # task template (baseline repo)
CUDA_HOME_DIR = AGENT_ROOT / "cuda_home"
RUNS_ROOT = AGENT_ROOT / "runs"
VERIFY_ROOT = AGENT_ROOT / "verify"
BASELINE_JSON = AGENT_ROOT / "baseline.json"                     # written by verify_task.py

VENV = Path(os.environ.get("UNIRANK_VENV", HOME / ".venvs/unirank"))
UV_PYTHON = Path(os.environ.get("UV_PYTHON_INSTALL_DIR", HOME / ".local/share/uv/python"))
TOOLS_DIR = Path(__file__).resolve().parent / "sandbox_tools"
CLAUDE_BIN = (HOME / ".local/bin/claude").resolve()

TASK = "UniRank_graph_opt"
REPO_SUBDIR = "unirank_graph_opt"
EXPID = "RankMixer_KuaiRand_Video_Action_Ablation_NumLayers_Large"
TARGET_FILES = ["graph_opt.py"]
VAL_COMMAND = "python eval_graph_opt.py"
METRIC = "throughput_samples_per_s"
METRIC_DIRECTION = "higher"

# Inside the sandbox: model inputs shared by every evaluation, and the samples of this evaluation
# (dev samples for the agent, hidden samples for the final evaluation, same file names).
SANDBOX_SHARED = "/data/unirank/shared"
SANDBOX_EVAL = "/data/unirank/eval"

# CPU slots: whole physical cores (logical CPU i and i+48 are siblings on this machine).
CPU_SLOTS = {
    "G0": "0-7,48-55",
    "G1": "8-15,56-63",
    "G2": "16-23,64-71",
    "G3": "24-31,72-79",
}

MODEL = "us.anthropic.claude-opus-5-5"
EVAL_MODEL = "us.anthropic.claude-haiku-5-5"
VAL_TIMEOUT = 1800
MAX_RUNS = 100
BUDGET_HOURS = 12.0
AUC_DROP_LIMIT = 0.001


def template_dir() -> Path:
    return TEMPLATE_ROOT / TASK


def gpu_devices(gpu: int) -> list[str]:
    devs = ["/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools", "/dev/nvidia-modeset",
            f"/dev/nvidia{gpu}"]
    return [d for d in devs if os.path.exists(d)]


def bwrap_args(*, task_dir: Path, eval_split: str, gpu: int, claude_config: Path | None,
               extra_env: dict | None = None) -> list[str]:
    """bubblewrap arguments for an agent sandbox (eval_split='dev') or a final one ('hidden').

    Inside: /task (run's task dir: workspace/, scratch/, runs/), /task/baseline/<TASK> (read-only
    task template), /data/unirank/shared and /data/unirank/eval (read-only), the Python
    environment and CUDA directory at their host paths (read-only), only the assigned GPU,
    /opt/fml (tools), /opt/claude (binary). Nothing else of the host is visible: not this
    repository, not the hidden samples (for the agent), not ~/.claude, ~/.ssh or ~/.aws.
    """
    if eval_split not in ("dev", "hidden"):
        raise ValueError(eval_split)
    a = [
        "--die-with-parent", "--new-session", "--unshare-all", "--share-net",
        "--ro-bind", "/usr", "/usr",
        "--symlink", "usr/bin", "/bin", "--symlink", "usr/sbin", "/sbin",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--ro-bind", "/etc", "/etc",
        "--ro-bind-try", "/run/systemd/resolve", "/run/systemd/resolve",
        "--ro-bind", "/sys", "/sys",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/dev/shm", "--tmpfs", "/tmp",
        "--tmpfs", str(HOME),
        "--ro-bind", str(VENV), str(VENV),
        "--ro-bind", str(UV_PYTHON), str(UV_PYTHON),
        "--ro-bind", str(CUDA_HOME_DIR), str(CUDA_HOME_DIR),
        "--bind", str(task_dir), "/task",
        "--ro-bind", str(template_dir()), f"/task/baseline/{TASK}",
        "--ro-bind", str(DATA / "shared"), SANDBOX_SHARED,
        "--ro-bind", str(DATA / eval_split), SANDBOX_EVAL,
        "--ro-bind", str(TOOLS_DIR), "/opt/fml",
        "--ro-bind", str(CLAUDE_BIN), "/opt/claude/bin/claude",
    ]
    for f in ("CLAUDE.md", "meta.json", "goal.txt"):
        if (task_dir / f).exists():
            a += ["--ro-bind", str(task_dir / f), f"/task/{f}"]
    for d in gpu_devices(gpu):
        a += ["--dev-bind", d, d]
    if claude_config is not None:
        a += ["--bind", str(claude_config), str(HOME / ".claude")]

    env = {
        "HOME": str(HOME), "USER": os.environ.get("USER", "user"), "LANG": "C.UTF-8",
        "TERM": os.environ.get("TERM", "xterm-256color"), "TMPDIR": "/tmp",
        "PATH": f"/opt/fml/bin:/opt/claude/bin:{VENV}/bin:/usr/local/bin:/usr/bin",
        "VIRTUAL_ENV": str(VENV),
        "CUDA_VISIBLE_DEVICES": "0",
        "CUDA_HOME": str(CUDA_HOME_DIR),
        "LIBRARY_PATH": str(CUDA_HOME_DIR / "lib64"),
        "LD_LIBRARY_PATH": str(CUDA_HOME_DIR / "lib64"),
        "FMLBENCH_TASK": TASK,
        "UNIRANK_SHARED": SANDBOX_SHARED,
        "UNIRANK_EVAL": SANDBOX_EVAL,
    }
    if claude_config is not None:
        env.update({
            "CLAUDE_CONFIG_DIR": str(HOME / ".claude"),
            "CLAUDE_CODE_USE_BEDROCK": "1",
            "AWS_REGION": os.environ.get("AWS_REGION", "us-east-1"),
            "ANTHROPIC_MODEL": MODEL,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": MODEL,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": EVAL_MODEL,
            "DISABLE_AUTOUPDATER": "1",
        })
    env.update(extra_env or {})
    a.append("--clearenv")
    for k, v in env.items():
        a += ["--setenv", k, v]
    a += ["--chdir", "/task"]
    return a


def load_baseline() -> dict:
    if not BASELINE_JSON.exists():
        raise SystemExit(f"{BASELINE_JSON} not found: run agent_task/host/verify_task.py first")
    return json.loads(BASELINE_JSON.read_text())
