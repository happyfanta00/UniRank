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
"""Offline export stage of docs/serving.md.

Produces, under serving_artifacts/<expid>/:
  dense_exported_program.pt2    computation graph of the dense part (torch.export)
  dense_graph.txt               the same graph as readable text
  dense_graph_core_aten.txt     the graph decomposed to the Core ATen operator set
  dense_aoti.pt2                AOTInductor package: GPU kernels, C++ wrapper, weights
  embedding_tables.pt           embedding tables of the sparse part, readable from C++
  serving_manifest.json         feature order, shapes and environment of this export

Usage (CUDA_HOME must point to a CUDA toolkit, see serving/setup_cuda_home.sh):
  python -m serving.export_model --expid RankMixer_KuaiRand_Video_Action_Ablation_NumLayers_Large
"""

import argparse
import json
import os
import time
import zipfile
from collections import Counter

import torch
import torch._inductor
from torch.export import Dim, export

from serving.model_utils import (artifact_dir, build_dense_tower, embedding_tables,
                                 load_trained_model, original_model_predict,
                                 sparse_lookup, split_feature_names)


def synthetic_ids(feature_map, user_features, item_features, batch_size, seq_len, seed=0):
    """Random but valid ids, only used as example inputs for tracing and a sanity check."""
    generator = torch.Generator().manual_seed(seed)

    def ids(name, shape):
        return torch.randint(1, feature_map.features[name]["vocab_size"], shape, generator=generator)

    user_ids = torch.stack([ids(f, (batch_size,)) for f in user_features], dim=1)
    item_ids = torch.stack([ids(f, (batch_size, seq_len + 1)) for f in item_features], dim=-1)
    lengths = torch.randint(1, seq_len + 1, (batch_size,), generator=generator)
    mask = (torch.arange(seq_len)[None, :] < lengths[:, None]).float()
    item_ids[:, :seq_len] *= mask.long().unsqueeze(-1)
    return user_ids, item_ids, mask


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--expid", required=True)
    parser.add_argument("--checkpoint", default=None, help="Defaults to checkpoints/<dataset>/<expid>.model")
    parser.add_argument("--artifact_root", default=None, help="Defaults to <repo>/serving_artifacts")
    parser.add_argument("--max_batch_size", type=int, default=16384)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    out_dir = artifact_dir(args.expid, args.artifact_root)
    os.makedirs(out_dir, exist_ok=True)
    device = args.device

    print(f"[1/5] Loading trained model {args.expid}")
    model, feature_map, params = load_trained_model(args.expid, args.checkpoint, device)
    user_features, item_features = split_feature_names(feature_map)
    seq_len = int(params["max_len"])
    user_tables = embedding_tables(model, user_features)
    item_tables = embedding_tables(model, item_features)
    dense_tower = build_dense_tower(model, params)

    print("[2/5] Checking that sparse part + dense part reproduces the original model")
    example_batch = 64  # must not be 1, otherwise torch.export specializes the batch dimension
    user_ids, item_ids, mask = [t.to(device) for t in
                                synthetic_ids(feature_map, user_features, item_features, example_batch, seq_len)]
    with torch.no_grad():
        user_context_emb, item_seq_emb = sparse_lookup(user_tables, item_tables, user_ids, item_ids)
        split_output = dense_tower(user_context_emb, item_seq_emb, mask)
        original_output = original_model_predict(model, feature_map, user_features, item_features,
                                                 user_ids, item_ids, mask)
    max_diff = (split_output - original_output).abs().max().item()
    print(f"      max |split - original| = {max_diff:.3e}")
    if max_diff > 1e-5:
        raise RuntimeError("The split model does not reproduce the original model.")

    print("[3/5] Exporting the dense part with torch.export")
    batch = Dim("batch", min=1, max=args.max_batch_size)
    start = time.time()
    with torch.no_grad():
        exported_program = export(dense_tower, (user_context_emb, item_seq_emb, mask),
                                  dynamic_shapes=({0: batch}, {0: batch}, {0: batch}))
    torch.export.save(exported_program, os.path.join(out_dir, "dense_exported_program.pt2"))
    with open(os.path.join(out_dir, "dense_graph.txt"), "w") as f:
        f.write(exported_program.graph_module.print_readable(print_output=False))
    core_aten_program = exported_program.run_decompositions()
    with open(os.path.join(out_dir, "dense_graph_core_aten.txt"), "w") as f:
        f.write(core_aten_program.graph_module.print_readable(print_output=False))
    op_counts = Counter(str(node.target) for node in core_aten_program.graph.nodes
                        if node.op == "call_function")
    print(f"      done in {time.time() - start:.1f}s, {sum(op_counts.values())} Core ATen operator nodes")

    print("[4/5] Compiling the dense part with AOTInductor")
    start = time.time()
    package_path = torch._inductor.aoti_compile_and_package(
        exported_program, package_path=os.path.join(out_dir, "dense_aoti.pt2"))
    with zipfile.ZipFile(package_path) as package:
        names = package.namelist()
    num_kernels = sum(name.endswith(".cubin") for name in names)
    print(f"      done in {time.time() - start:.1f}s, package {os.path.getsize(package_path) / 1e6:.1f} MB, "
          f"{num_kernels} compiled Triton kernels")
    runner = torch._inductor.aoti_load_package(package_path)
    with torch.no_grad():
        compiled_output = runner(user_context_emb, item_seq_emb, mask)
    print(f"      max |compiled - original| = {(compiled_output - original_output).abs().max().item():.3e}")

    print("[5/5] Saving embedding tables for the sparse part")
    torch.save({
        "user_features": user_features,
        "item_features": item_features,
        "user_tables": [t.detach().cpu().contiguous() for t in user_tables],
        "item_tables": [t.detach().cpu().contiguous() for t in item_tables],
    }, os.path.join(out_dir, "embedding_tables.pt"))

    manifest = {
        "expid": args.expid,
        "model": params["model"],
        "labels": list(feature_map.labels),
        "user_features": user_features,
        "item_features": item_features,
        "embedding_dim": int(params["embedding_dim"]),
        "seq_len": seq_len,
        "max_batch_size": args.max_batch_size,
        "inputs": {
            "user_ids": f"int64 [batch, {len(user_features)}]",
            "item_ids": f"int64 [batch, {seq_len + 1}, {len(item_features)}]  (history positions, then target item)",
            "mask": f"float32 [batch, {seq_len}]",
        },
        "output": f"float32 [batch, {len(feature_map.labels)}]  (one probability per label, in label order)",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "compiled_for_gpu": torch.cuda.get_device_name(torch.device(device)),
        "compiled_for_compute_capability": ".".join(map(str, torch.cuda.get_device_capability(torch.device(device)))),
    }
    with open(os.path.join(out_dir, "serving_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Artifacts written to {out_dir}")


if __name__ == "__main__":
    main()
