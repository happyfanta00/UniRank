# =========================================================================
# Copyright (C) 2026. UniRank Authors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# =========================================================================
"""Reference benchmark and accuracy check for the online inference path.

Runs on the same real test samples as serving/cpp/benchmark.cpp and measures
requests the same way (ids in pinned host memory -> GPU -> model -> predictions
back on the host). Two pipelines are measured:
  original_eager: the unmodified training-time model, executed by PyTorch op by op;
  python_aoti:    the serving pipeline (sparse lookup + compiled dense part) driven from Python.

If --cpp_predictions is given, the C++ predictions are compared with the original
model's predictions on every sample (max difference, AUC and logloss per label).

Usage:
  python -m serving.benchmark_python --expid RankMixer_KuaiRand_Video_Action_Ablation_NumLayers_Large \
      --cpp_predictions serving_artifacts/<expid>/cpp_predictions.f32
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch._inductor
from sklearn.metrics import log_loss, roc_auc_score

from serving.model_utils import (artifact_dir, embedding_tables, load_trained_model,
                                 original_model_predict, sparse_lookup)


def measure(name, run, samples, batch_sizes, warmup, iters, device):
    """run(user_ids, item_ids, mask) -> predictions on device; all inputs already on device."""
    user_ids, item_ids, mask = (samples[k] for k in ("user_ids", "item_ids", "mask"))
    num_samples = user_ids.shape[0]
    start_ev, h2d_ev, model_ev, end_ev = (torch.cuda.Event(enable_timing=True) for _ in range(4))
    results = []
    for batch_size in batch_sizes:
        num_slices = num_samples // batch_size
        e2e, h2d, model_ms, d2h = [], [], [], []
        for it in range(warmup + iters):
            start = (it % num_slices) * batch_size
            t0 = time.perf_counter()
            start_ev.record()
            u = user_ids[start:start + batch_size].to(device, non_blocking=True)
            i = item_ids[start:start + batch_size].to(device, non_blocking=True)
            m = mask[start:start + batch_size].to(device, non_blocking=True)
            h2d_ev.record()
            predictions = run(u, i, m)
            model_ev.record()
            predictions.cpu()
            end_ev.record()
            end_ev.synchronize()
            t1 = time.perf_counter()
            if it < warmup:
                continue
            e2e.append((t1 - t0) * 1e3)
            h2d.append(start_ev.elapsed_time(h2d_ev))
            model_ms.append(h2d_ev.elapsed_time(model_ev))
            d2h.append(model_ev.elapsed_time(end_ev))
        e2e = np.array(e2e)
        results.append({
            "batch_size": batch_size,
            "mean_ms": float(e2e.mean()), "p50_ms": float(np.percentile(e2e, 50)),
            "p90_ms": float(np.percentile(e2e, 90)), "p99_ms": float(np.percentile(e2e, 99)),
            "max_ms": float(e2e.max()),
            "h2d_ms": float(np.mean(h2d)), "model_ms": float(np.mean(model_ms)), "d2h_ms": float(np.mean(d2h)),
            "samples_per_second": float(batch_size * 1e3 / e2e.mean()),
        })
    print(f"\n{name}, {iters} measured requests per batch size (after {warmup} warmup)")
    print(f"{'batch':>8} | {'mean_ms':>9} {'p50_ms':>9} {'p90_ms':>9} {'p99_ms':>9} | "
          f"{'h2d_ms':>8} {'model':>8} {'d2h_ms':>8} | {'samples/s':>12}")
    for r in results:
        print(f"{r['batch_size']:>8} | {r['mean_ms']:9.3f} {r['p50_ms']:9.3f} {r['p90_ms']:9.3f} "
              f"{r['p99_ms']:9.3f} | {r['h2d_ms']:8.3f} {r['model_ms']:8.3f} {r['d2h_ms']:8.3f} | "
              f"{r['samples_per_second']:12.0f}")
    return results


def predict_all(run, samples, device, chunk=4096):
    outputs = []
    for start in range(0, samples["mask"].shape[0], chunk):
        args = [samples[k][start:start + chunk].to(device) for k in ("user_ids", "item_ids", "mask")]
        outputs.append(run(*args).cpu())
    return torch.cat(outputs).numpy().astype(np.float64)


def quality(labels, y_true, y_pred):
    out = {}
    for k, label in enumerate(labels):
        out[label] = {"AUC": float(roc_auc_score(y_true[:, k], y_pred[:, k])),
                      "logloss": float(log_loss(y_true[:, k], np.clip(y_pred[:, k], 1e-7, 1 - 1e-7),
                                                labels=[0, 1]))}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--expid", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--artifact_root", default=None)
    parser.add_argument("--batch_sizes", default="1,16,64,256,1024,4096")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iters", type=int, default=500)
    parser.add_argument("--cpp_predictions", default=None, help="cpp_predictions.f32 written by the C++ benchmark")
    parser.add_argument("--results_out", default=None, help="Defaults to <artifacts>/benchmark_python.json")
    args = parser.parse_args()

    device = torch.device("cuda:0")
    out_dir = artifact_dir(args.expid, args.artifact_root)
    batch_sizes = [int(b) for b in args.batch_sizes.split(",")]

    model, feature_map, _ = load_trained_model(args.expid, args.checkpoint, device)
    with open(os.path.join(out_dir, "serving_manifest.json")) as f:
        manifest = json.load(f)
    user_features, item_features = manifest["user_features"], manifest["item_features"]
    labels = manifest["labels"]
    samples = torch.load(os.path.join(out_dir, "test_samples.pt"))
    y_true = samples.pop("labels").numpy()
    samples = {k: v.pin_memory() for k, v in samples.items()}
    print(f"Loaded {samples['mask'].shape[0]} real test samples")

    user_tables = embedding_tables(model, user_features)
    item_tables = embedding_tables(model, item_features)
    runner = torch._inductor.aoti_load_package(os.path.join(out_dir, "dense_aoti.pt2"))

    def original_eager(u, i, m):
        return original_model_predict(model, feature_map, user_features, item_features, u, i, m)

    def python_aoti(u, i, m):
        user_context_emb, item_seq_emb = sparse_lookup(user_tables, item_tables, u, i)
        return runner(user_context_emb, item_seq_emb, m)

    report = {"num_samples": int(samples["mask"].shape[0]), "gpu": torch.cuda.get_device_name(device)}
    with torch.inference_mode():
        report["original_eager"] = measure("original model, PyTorch op-by-op (original_eager)", original_eager,
                                           samples, batch_sizes, args.warmup, args.iters, device)
        report["python_aoti"] = measure("serving pipeline driven from Python (python_aoti)", python_aoti,
                                        samples, batch_sizes, args.warmup, args.iters, device)

        print("\nAccuracy check on all samples (reference: original model)")
        reference = predict_all(original_eager, samples, device)
        candidates = {"python_aoti": predict_all(python_aoti, samples, device)}
        if args.cpp_predictions:
            candidates["cpp_aoti"] = np.fromfile(args.cpp_predictions, dtype=np.float32) \
                .reshape(reference.shape).astype(np.float64)

    report["quality"] = {"original_eager": quality(labels, y_true, reference)}
    report["max_abs_diff_vs_original"] = {}
    for name, pred in candidates.items():
        report["quality"][name] = quality(labels, y_true, pred)
        report["max_abs_diff_vs_original"][name] = float(np.abs(pred - reference).max())

    header = f"{'label':>12} | " + " | ".join(f"{name:>23}" for name in report["quality"])
    print(header + "\n" + f"{'':>12} | " + " | ".join(f"{'AUC':>11} {'logloss':>11}" for _ in report["quality"]))
    for label in labels:
        print(f"{label:>12} | " + " | ".join(
            f"{q[label]['AUC']:11.6f} {q[label]['logloss']:11.6f}" for q in report["quality"].values()))
    for name, diff in report["max_abs_diff_vs_original"].items():
        print(f"max |{name} - original_eager| over all samples and labels = {diff:.3e}")

    path = args.results_out or os.path.join(out_dir, "benchmark_python.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
