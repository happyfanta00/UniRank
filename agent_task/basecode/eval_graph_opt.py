"""Official evaluation of graph_opt.py. Run as `python eval_graph_opt.py` (by `fml-val`).

Do not modify: fml-val and the final evaluation re-copy this file before every run.

Steps (results in results_tmp/, the main ones in results_tmp/val_info.json):
  1. Static check of graph_opt.py (no hand-written GPU kernels).
  2. In a separate process (the only one that imports graph_opt.py):
     graph_opt.optimize() on the baseline graph, then torch.export with a dynamic batch
     dimension (1..16384); checks: one float32 [batch, 6] output, no mutated buffers or inputs,
     works for other batch sizes.
  3. In the same separate process: AOTInductor compilation with graph_opt.inductor_configs().
  4. C++ online inference (cpp/build/benchmark, the same program as production serving) on all
     evaluation samples: predictions for the accuracy check, then end-to-end latency and
     throughput (copy ids to GPU -> embedding lookup -> compiled dense part -> copy back).
  5. Accuracy: per-task AUC of the C++ predictions vs. the original fp32 model on the same
     samples; every task may lose at most 0.001 AUC.
The metric is the end-to-end throughput at batch size 4096 (samples per second, median of
5 rounds of 200 requests, after 300 warmup requests). The run fails (exit code 1) if any check fails.
"""
import ast
import json
import os
import re
import subprocess
import sys
import time
import traceback
import zipfile
from collections import Counter

import numpy as np
import torch
import torch._inductor
from sklearn.metrics import roc_auc_score
from torch.export import Dim, export

SHARED = os.environ.get("UNIRANK_SHARED", "/data/unirank/shared")
EVAL = os.environ.get("UNIRANK_EVAL", "/data/unirank/eval")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_tmp")
BUILD = os.path.join(HERE, "build_tmp")
# The read-only copy in the task template when run by fml-val; the local build otherwise.
BENCHMARK_BIN = os.environ.get("UNIRANK_BENCHMARK_BIN", os.path.join(HERE, "cpp", "build", "benchmark"))
COMPILE_TIMEOUT = 1500

MAX_BATCH = 16384
PRIMARY_BATCH = 4096
BENCH_ARGS = ["--batch_sizes", "1,256,1024,4096", "--warmup", "300", "--iters", "200", "--repeats", "5"]
AUC_DROP_LIMIT = 0.001
FORBIDDEN = {
    r"\btriton\.jit\b": "Triton kernel",
    r"\btriton_op\b": "torch.library.triton_op",
    r"^\s*(import|from)\s+triton\b": "import of triton",
    r"\bload_inline\b|\bcpp_extension\b": "C++/CUDA extension",
    r"\bctypes\b|\bcffi\b": "ctypes/cffi",
    r"\bcupy\b|\bnumba\b|\bpycuda\b": "external GPU kernel library",
    r"\bexec\s*\(|__import__|\bimportlib\b": "dynamic code execution or import",
}


def log(msg):
    print(f"[eval] {msg}", flush=True)


def code_without_docstrings(src):
    """Source code without comments and docstrings (they may mention forbidden constructs)."""
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                    and isinstance(body[0].value.value, str):
                node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def static_check(path):
    src = code_without_docstrings(open(path).read())
    for pattern, what in FORBIDDEN.items():
        if re.search(pattern, src, flags=re.MULTILINE):
            raise RuntimeError(f"graph_opt.py contains a forbidden construct ({what}: /{pattern}/)")


def check_exported(ep, example_inputs):
    # In-place updates of buffers, parameters or inputs only show up in the signature after
    # functionalization (the exported training-IR graph keeps aten ops like add_).
    sig = ep.run_decompositions({}).graph_signature
    mutations = [f"{spec.kind.name} {spec.target}" for spec in sig.output_specs if spec.kind.name != "USER_OUTPUT"]
    if mutations:
        raise RuntimeError(f"the graph mutates state ({', '.join(mutations)}); it must be a pure function")
    out_node = next(n for n in ep.graph.nodes if n.op == "output")
    outs = out_node.args[0]
    if len(outs) != 1:
        raise RuntimeError(f"the module must return one tensor, it returns {len(outs)} outputs")
    module = ep.module()
    for batch in (1, 3, example_inputs[0].shape[0]):
        args = tuple(x[:batch] for x in example_inputs)
        with torch.no_grad():
            y = module(*args)
        if not (torch.is_tensor(y) and y.dtype == torch.float32 and tuple(y.shape) == (batch, 6)):
            got = (y.dtype, tuple(y.shape)) if torch.is_tensor(y) else type(y)
            raise RuntimeError(f"batch {batch}: expected one float32 tensor of shape ({batch}, 6), got {got}")


def task_aucs(labels, predictions, names):
    return {name: float(roc_auc_score(labels[:, k], predictions[:, k])) for k, name in enumerate(names)}


def compile_stage():
    """Runs in a child process: graph_opt.optimize -> export -> checks -> AOTInductor compile."""
    import graph_opt

    info = {}
    device = torch.device("cuda:0")
    baseline_ep = torch.export.load(os.path.join(SHARED, "dense_exported_program.pt2"))
    example_inputs = tuple(x.to(device) for x in torch.load(os.path.join(SHARED, "example_inputs.pt")))

    log("graph_opt.optimize ...")
    t0 = time.time()
    with torch.no_grad():
        module = graph_opt.optimize(baseline_ep.module(), example_inputs)
    if not isinstance(module, torch.nn.Module):
        raise RuntimeError(f"optimize() must return a torch.nn.Module, got {type(module)}")
    info["optimize_seconds"] = round(time.time() - t0, 2)

    log("torch.export with a dynamic batch dimension ...")
    t0 = time.time()
    batch = Dim("batch", min=1, max=MAX_BATCH)
    with torch.no_grad():
        ep = export(module, example_inputs, dynamic_shapes=({0: batch}, {0: batch}, {0: batch}))
    info["export_seconds"] = round(time.time() - t0, 2)
    check_exported(ep, example_inputs)
    with open(os.path.join(OUT, "optimized_graph.txt"), "w") as f:
        f.write(ep.graph_module.print_readable(print_output=False))
    ops = Counter(str(n.target) for n in ep.graph.nodes if n.op == "call_function")
    info["graph_nodes"] = sum(ops.values())
    info["graph_top_ops"] = dict(ops.most_common(15))

    configs = graph_opt.inductor_configs() or {}
    info["inductor_configs"] = {k: repr(v) for k, v in configs.items()}
    log(f"AOTInductor compile (inductor_configs={info['inductor_configs']}) ...")
    t0 = time.time()
    package = torch._inductor.aoti_compile_and_package(
        ep, package_path=os.path.join(BUILD, "dense_aoti.pt2"), inductor_configs=configs)
    info["compile_seconds"] = round(time.time() - t0, 2)
    with zipfile.ZipFile(package) as z:
        names = z.namelist()
        info["triton_kernels"] = sum(n.endswith(".cubin") for n in names)
        wrappers = [n for n in names if n.endswith(".wrapper.cpp")]
        if wrappers:
            with open(os.path.join(OUT, "aoti_wrapper.cpp"), "wb") as f:
                f.write(z.read(wrappers[0]))
    info["package_mb"] = round(os.path.getsize(package) / 1e6, 2)
    with open(os.path.join(BUILD, "compile_info.json"), "w") as f:
        json.dump(info, f)
    return 0


def run_compile_stage():
    """Run compile_stage() in its own process group and remove whatever it leaves behind."""
    proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--compile-stage"],
                            cwd=HERE, start_new_session=True)
    try:
        rc = proc.wait(timeout=COMPILE_TIMEOUT)
    except subprocess.TimeoutExpired:
        rc = None
    finally:
        try:
            os.killpg(proc.pid, 9)
        except ProcessLookupError:
            pass
    if rc is None:
        raise RuntimeError(f"optimize/export/compile exceeded {COMPILE_TIMEOUT} s")
    if rc != 0:
        raise RuntimeError(f"optimize/export/compile failed (exit code {rc}); see the traceback above")
    with open(os.path.join(BUILD, "compile_info.json")) as f:
        return json.load(f)


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(BUILD, exist_ok=True)
    for stale in ("dense_aoti.pt2", "compile_info.json", "predictions.f32"):
        if os.path.exists(os.path.join(BUILD, stale)):
            os.remove(os.path.join(BUILD, stale))
    info = {"ok": False}
    t_start = time.time()
    try:
        static_check(os.path.join(HERE, "graph_opt.py"))
        with open(os.path.join(SHARED, "manifest.json")) as f:
            labels_names = json.load(f)["labels"]
        info.update(run_compile_stage())
        package = os.path.join(BUILD, "dense_aoti.pt2")

        log("C++ online inference: predictions and benchmark ...")
        predictions_path = os.path.join(BUILD, "predictions.f32")
        bench_json = os.path.join(BUILD, "benchmark.json")
        t0 = time.time()
        proc = subprocess.run(
            [BENCHMARK_BIN, "--package", package, "--tables", os.path.join(SHARED, "embedding_tables.pt"),
             "--samples", os.path.join(EVAL, "samples.pt"), *BENCH_ARGS,
             "--predictions_out", predictions_path, "--results_out", bench_json],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900)
        print(proc.stdout, flush=True)
        if proc.returncode != 0:
            raise RuntimeError(f"C++ benchmark failed with return code {proc.returncode}")
        info["benchmark_seconds"] = round(time.time() - t0, 2)
        with open(bench_json) as f:
            bench = json.load(f)
        with open(os.path.join(OUT, "benchmark.json"), "w") as f:
            json.dump(bench, f, indent=2)
        by_batch = {r["batch_size"]: r for r in bench["results"]}
        primary = by_batch[PRIMARY_BATCH]
        info["throughput_rounds"] = [round(x, 1) for x in primary["round_samples_per_second"]]
        info["latency_ms_batch_4096"] = {k: round(primary[k], 4) for k in
                                         ("mean_ms", "p50_ms", "p99_ms", "h2d_ms", "sparse_ms", "dense_ms", "d2h_ms")}
        info["other_batch_sizes"] = {str(b): {"samples_per_second": round(r["samples_per_second"], 1),
                                              "mean_ms": round(r["mean_ms"], 4), "dense_ms": round(r["dense_ms"], 4)}
                                     for b, r in by_batch.items() if b != PRIMARY_BATCH}

        log("accuracy check ...")
        labels = np.load(os.path.join(EVAL, "labels.npy"))
        with open(os.path.join(EVAL, "reference.json")) as f:
            reference = json.load(f)
        predictions = np.fromfile(predictions_path, dtype=np.float32).reshape(labels.shape).astype(np.float64)
        reference_predictions = np.fromfile(os.path.join(EVAL, "reference_predictions.f32"),
                                            dtype=np.float32).reshape(labels.shape).astype(np.float64)
        if not np.isfinite(predictions).all():
            raise RuntimeError("predictions contain NaN or Inf")
        auc = task_aucs(labels, predictions, labels_names)
        drops = {k: reference["auc"][k] - auc[k] for k in labels_names}
        info["auc"] = {k: round(v, 6) for k, v in auc.items()}
        info["auc_reference"] = {k: round(reference["auc"][k], 6) for k in labels_names}
        info["auc_drop"] = {k: round(v, 6) for k, v in drops.items()}
        info["max_auc_drop"] = round(max(drops.values()), 6)
        info["max_abs_diff_vs_reference"] = float(np.abs(predictions - reference_predictions).max())
        info["num_samples"] = int(labels.shape[0])
        info["accuracy_ok"] = bool(max(drops.values()) <= AUC_DROP_LIMIT)
        if not info["accuracy_ok"]:
            worst = max(drops, key=drops.get)
            raise RuntimeError(f"accuracy constraint violated: {worst} AUC dropped by {drops[worst]:.6f} "
                               f"(limit {AUC_DROP_LIMIT}); AUC drops: {info['auc_drop']}")

        info["throughput_samples_per_s"] = round(primary["samples_per_second"], 1)
        info["ok"] = True
    except Exception as exc:  # report every failure in val_info.json and the log
        traceback.print_exc()
        info["error"] = f"{type(exc).__name__}: {exc}"[:2000]
    info["total_seconds"] = round(time.time() - t_start, 1)
    with open(os.path.join(OUT, "val_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    if info["ok"]:
        log(f"OK  {info['throughput_samples_per_s']:.1f} samples/s at batch {PRIMARY_BATCH}, "
            f"max AUC drop {info['max_auc_drop']:.6f}")
        return 0
    log(f"FAILED: {info['error']}")
    return 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--compile-stage"]:
        sys.exit(compile_stage())
    sys.exit(main())
