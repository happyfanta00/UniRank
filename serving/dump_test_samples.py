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
"""Read real samples from the test split and save them as serving requests.

The samples go through the same data loader as test evaluation in run_expid.py,
so ids, history sequences and masks are exactly what the model sees in testing.
They are packed into the serving input format and saved to
serving_artifacts/<expid>/test_samples.pt (readable from C++):
  user_ids  int64   [N, num_user_features]
  item_ids  int64   [N, seq_len + 1, num_item_features]
  mask      float32 [N, seq_len]
  labels    float32 [N, num_labels]

Usage:
  python -m serving.dump_test_samples --expid RankMixer_KuaiRand_Video_Action_Ablation_NumLayers_Large \
      --num_samples 65536 [--part_ids 4,5,6,7] [--output <file>]
--part_ids restricts reading to the given test blocks (part-0000N.parquet); by default all
blocks are read in order. With 4 data-loader workers, the first batches come from the first
4 selected blocks.
"""

import argparse
import json
import os

import torch

from serving.model_utils import artifact_dir, load_feature_map, load_params
from unirank.pytorch.dataloaders import RankDataLoader


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--expid", required=True)
    parser.add_argument("--num_samples", type=int, default=65536)
    parser.add_argument("--artifact_root", default=None)
    parser.add_argument("--part_ids", default=None, help="Comma-separated test block ids, e.g. 4,5,6,7")
    parser.add_argument("--output", default=None, help="Defaults to serving_artifacts/<expid>/test_samples.pt")
    args = parser.parse_args()

    out_dir = artifact_dir(args.expid, args.artifact_root)
    with open(os.path.join(out_dir, "serving_manifest.json")) as f:
        manifest = json.load(f)
    user_features, item_features = manifest["user_features"], manifest["item_features"]

    params = load_params(args.expid)
    feature_map = load_feature_map(params)
    labels = list(feature_map.labels)
    loader_params = dict(params)
    loader_params["batch_size"] = 8192
    test_gen = RankDataLoader(feature_map, stage="test", **loader_params).make_iterator()
    if args.part_ids:
        wanted = {int(x) for x in args.part_ids.split(",")}
        blocks = [b for b in test_gen.dataset.rank_blocks if int(b["part_id"]) in wanted]
        if {int(b["part_id"]) for b in blocks} != wanted:
            raise RuntimeError(f"Test blocks {sorted(wanted)} not all found")
        test_gen.dataset.rank_blocks = blocks
    print("reading test blocks: " + ", ".join(str(b["part_id"]) for b in test_gen.dataset.rank_blocks))

    chunks, collected = [], 0
    for batch_dict, item_dict, mask, _ in test_gen:
        model_user_features = {k for k, spec in feature_map.features.items()
                               if k in batch_dict and spec["type"] != "meta" and k not in labels}
        if model_user_features != set(user_features) or set(item_dict) != set(item_features):
            raise RuntimeError("Test batch features do not match the serving manifest.")
        chunks.append({
            "user_ids": torch.stack([batch_dict[f].long() for f in user_features], dim=1),
            "item_ids": torch.stack([item_dict[f].long() for f in item_features], dim=-1),
            "mask": mask.float(),
            "labels": torch.stack([batch_dict[l].float().view(-1) for l in labels], dim=1),
        })
        collected += mask.shape[0]
        print(f"collected {collected} test samples", flush=True)
        if collected >= args.num_samples:
            break

    samples = {k: torch.cat([c[k] for c in chunks])[:args.num_samples].contiguous() for k in chunks[0]}
    if samples["mask"].shape[1] != manifest["seq_len"]:
        raise RuntimeError(f"Sequence length {samples['mask'].shape[1]} != manifest seq_len {manifest['seq_len']}")
    path = args.output or os.path.join(out_dir, "test_samples.pt")
    torch.save(samples, path)
    valid_history = samples["mask"].sum(dim=1)
    print(f"Saved {samples['mask'].shape[0]} samples to {path}")
    print(f"  valid history length: mean {valid_history.mean():.1f}, "
          f"min {valid_history.min():.0f}, max {valid_history.max():.0f}")
    print("  positive rate per label: " + ", ".join(
        f"{l}={samples['labels'][:, i].mean():.4f}" for i, l in enumerate(labels)))


if __name__ == "__main__":
    main()
