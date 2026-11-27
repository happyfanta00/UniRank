#!/usr/bin/env python3
"""Build the task template of the graph-optimization task (host side).

    python3 agent_task/host/build_task.py [--force]

1. $UNIRANK_AGENT_ROOT/cuda_home: CUDA headers and libraries for AOTInductor and the C++ build
   (serving/setup_cuda_home.sh), mounted read-only in every sandbox.
2. $UNIRANK_AGENT_ROOT/template/UniRank_graph_opt/unirank_graph_opt: the baseline repository the
   agent starts from (git repo): agent_task/basecode/*, the C++ online inference from
   serving/cpp (built here), and read-only reference copies of the model code and docs.
Run agent_task/host/prepare_data.py first (data), then agent_task/host/verify_task.py (baseline).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

REFERENCE_FILES = [
    "model_zoo/RankMixer.py",
    "unirank/pytorch/layers/attentions/target_attention.py",
    "unirank/pytorch/layers/attentions/dot_product_attention.py",
    "unirank/pytorch/layers/blocks/mlp_block.py",
    "unirank/pytorch/layers/interactions/per_token_ffn.py",
    "unirank/pytorch/layers/interactions/token_mix.py",
    "unirank/pytorch/layers/tokenization/chunk_tokenizer.py",
    "unirank/pytorch/layers/tokenization/unified_tokenizer.py",
    "unirank/pytorch/layers/activations.py",
    "serving/model_utils.py",
    "docs/serving.md",
]
GITIGNORE = "results_tmp/\nbuild_tmp/\ncpp/build/\n__pycache__/\n"
README = """# UniRank graph optimization task

- `graph_opt.py` -- the only evaluated file (see its docstring for the interface and rules).
- `eval_graph_opt.py` -- the official evaluation, run by `fml-val`; re-copied before every run.
- `cpp/` -- the C++ online inference used in production and by the evaluation
  (`ranking_model.cpp`: embedding lookup + AOTInductor package; `benchmark.cpp`: measurement).
  `cpp/build/benchmark` is prebuilt; the evaluation uses the read-only copy of the baseline.
- `reference/` -- read-only copies of the model code (`model_zoo/RankMixer.py`, its layers,
  `serving/model_utils.py` with `RankMixerDenseTower`, the module that was exported) and
  `docs/serving.md` (the serving design and the baseline measurements).
- Data (read-only): `/data/unirank/shared` (baseline graph `dense_exported_program.pt2`, embedding
  tables, `example_inputs.pt`, `calibration_inputs.pt`, `manifest.json`, `model_config.json`) and
  `/data/unirank/eval` (the 131,072 development samples, their labels and the predictions of the
  original fp32 model).
"""


def sh(cmd, **kw):
    print("+ " + (cmd if isinstance(cmd, str) else " ".join(map(str, cmd))), flush=True)
    subprocess.run(cmd, check=True, **kw)


def build_cuda_home(force: bool):
    if common.CUDA_HOME_DIR.exists() and not force:
        print(f"{common.CUDA_HOME_DIR} exists")
        return
    sh(["bash", str(common.REPO / "serving/setup_cuda_home.sh"), str(common.CUDA_HOME_DIR)],
       env={"PATH": f"{common.VENV}/bin:/usr/bin:/bin:{common.HOME}/.local/bin",
            "HOME": str(common.HOME), "PYTHON": str(common.VENV / "bin/python")})


def build_template(force: bool):
    task_root = common.template_dir()
    repo = task_root / common.REPO_SUBDIR
    if task_root.exists():
        if not force:
            print(f"{task_root} exists (use --force to rebuild)")
            return
        shutil.rmtree(task_root)
    repo.mkdir(parents=True)
    for f in (common.REPO / "agent_task/basecode").iterdir():
        if f.is_file():
            shutil.copy2(f, repo / f.name)
    (repo / "cpp").mkdir()
    for name in ("ranking_model.h", "ranking_model.cpp", "benchmark.cpp", "build.sh"):
        shutil.copy2(common.REPO / "serving/cpp" / name, repo / "cpp" / name)
    for rel in REFERENCE_FILES:
        dst = repo / "reference" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(common.REPO / rel, dst)
    (repo / "README.md").write_text(README)
    (repo / ".gitignore").write_text(GITIGNORE)
    env = {"PATH": f"{common.VENV}/bin:/usr/bin:/bin", "HOME": str(common.HOME),
           "CUDA_HOME": str(common.CUDA_HOME_DIR), "PYTHON": str(common.VENV / "bin/python")}
    sh(["bash", str(repo / "cpp/build.sh")], env=env)
    git = ["git", "-C", str(repo), "-c", "user.name=baseline", "-c", "user.email=baseline@localhost"]
    sh(git[:3] + ["init", "-q"])
    sh(git + ["add", "-A"])
    sh(git + ["commit", "-q", "-m", "Baseline: unmodified graph, AOTInductor defaults"])
    print(f"template ready: {repo}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="Rebuild the template (and cuda_home)")
    a = ap.parse_args()
    for d in ("shared", "dev", "hidden"):
        if not (common.DATA / d).is_dir():
            raise SystemExit(f"{common.DATA / d} missing: run agent_task/host/prepare_data.py first")
    build_cuda_home(a.force)
    build_template(a.force)


if __name__ == "__main__":
    main()
