"""Prepare the data of the graph-optimization task (run with the UniRank Python environment).

    python agent_task/host/prepare_data.py [--num_samples 131072]

Writes under $UNIRANK_AGENT_ROOT/data (default /mnt/nvme/unirank_agent/data):
  shared/  dense_exported_program.pt2, embedding_tables.pt, manifest.json   (from serving/export_model.py)
           example_inputs.pt       dense-part inputs of 64 dev samples (tuple of 3 CPU tensors)
           calibration_inputs.pt   dense-part inputs of 4096 dev samples
           model_config.json       hyper-parameters of the trained model (for reference)
  dev/     samples.pt, labels.npy, reference_predictions.f32, reference.json   test blocks 0-3
  hidden/  the same for test blocks 4-7 (different users; only mounted in the final evaluation)
reference_* are the predictions and per-task AUC/logloss of the original fp32 model (PyTorch,
not compiled) on exactly these samples; the accuracy constraint is measured against them.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import log_loss, roc_auc_score  # noqa: E402

from serving.model_utils import (artifact_dir, embedding_tables, load_trained_model,  # noqa: E402
                                 original_model_predict, sparse_lookup)

AGENT_ROOT = os.environ.get("UNIRANK_AGENT_ROOT", "/mnt/nvme/unirank_agent")
DATA = os.path.join(AGENT_ROOT, "data")
EXPID = "RankMixer_KuaiRand_Video_Action_Ablation_NumLayers_Large"
SPLITS = {"dev": "0,1,2,3", "hidden": "4,5,6,7"}


def run(cmd):
    print("+ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num_samples", type=int, default=131072)
    parser.add_argument("--force", action="store_true", help="Rebuild files that already exist")
    args = parser.parse_args()
    serving_dir = artifact_dir(EXPID)
    for d in ("shared", "dev", "hidden"):
        os.makedirs(os.path.join(DATA, d), exist_ok=True)

    # 1. Baseline graph and embedding tables from the serving export.
    if args.force or not os.path.exists(os.path.join(serving_dir, "dense_exported_program.pt2")):
        run([sys.executable, "-m", "serving.export_model", "--expid", EXPID])
    for src, dst in (("dense_exported_program.pt2", "dense_exported_program.pt2"),
                     ("embedding_tables.pt", "embedding_tables.pt"),
                     ("serving_manifest.json", "manifest.json")):
        target = os.path.join(DATA, "shared", dst)
        if args.force or not os.path.exists(target):
            shutil.copy2(os.path.join(serving_dir, src), target)

    # 2. Real test samples per split.
    for split, parts in SPLITS.items():
        raw = os.path.join(DATA, split, "samples_with_labels.pt")
        if args.force or not os.path.exists(os.path.join(DATA, split, "samples.pt")):
            run([sys.executable, "-m", "serving.dump_test_samples", "--expid", EXPID,
                 "--num_samples", str(args.num_samples), "--part_ids", parts, "--output", raw])
            samples = torch.load(raw)
            np.save(os.path.join(DATA, split, "labels.npy"), samples.pop("labels").numpy())
            torch.save(samples, os.path.join(DATA, split, "samples.pt"))
            os.remove(raw)

    # 3. Reference predictions of the original model, example and calibration inputs.
    device = torch.device("cuda:0")
    model, feature_map, params = load_trained_model(EXPID, device=device)
    with open(os.path.join(DATA, "shared", "manifest.json")) as f:
        manifest = json.load(f)
    user_features, item_features, labels = manifest["user_features"], manifest["item_features"], manifest["labels"]
    user_tables = embedding_tables(model, user_features)
    item_tables = embedding_tables(model, item_features)
    with open(os.path.join(DATA, "shared", "model_config.json"), "w") as f:
        keep = ("model", "embedding_dim", "num_layers", "expansion_factor", "token_dim", "num_ns_token",
                "tokenizer_type", "tower_hidden_units", "tower_activations", "max_len", "num_tasks")
        json.dump({k: params[k] for k in keep if k in params}, f, indent=2)

    for split in SPLITS:
        d = os.path.join(DATA, split)
        if not args.force and os.path.exists(os.path.join(d, "reference.json")):
            continue
        samples = torch.load(os.path.join(d, "samples.pt"))
        y_true = np.load(os.path.join(d, "labels.npy"))
        outputs = []
        with torch.no_grad():
            for start in range(0, y_true.shape[0], 4096):
                part = [samples[k][start:start + 4096].to(device) for k in ("user_ids", "item_ids", "mask")]
                outputs.append(original_model_predict(model, feature_map, user_features, item_features, *part).cpu())
        pred = torch.cat(outputs).float().numpy()
        pred.tofile(os.path.join(d, "reference_predictions.f32"))
        ref = {"num_samples": int(y_true.shape[0]), "test_blocks": SPLITS[split], "auc": {}, "logloss": {},
               "positives": {}}
        for k, label in enumerate(labels):
            ref["auc"][label] = float(roc_auc_score(y_true[:, k], pred[:, k]))
            ref["logloss"][label] = float(log_loss(y_true[:, k], np.clip(pred[:, k], 1e-7, 1 - 1e-7), labels=[0, 1]))
            ref["positives"][label] = int(y_true[:, k].sum())
        with open(os.path.join(d, "reference.json"), "w") as f:
            json.dump(ref, f, indent=2)
        print(f"{split}: {ref}", flush=True)

        if split == "dev":
            with torch.no_grad():
                for name, n in (("example_inputs.pt", 64), ("calibration_inputs.pt", 4096)):
                    u, i, m = (samples[k][:n].to(device) for k in ("user_ids", "item_ids", "mask"))
                    user_context_emb, item_seq_emb = sparse_lookup(user_tables, item_tables, u, i)
                    torch.save((user_context_emb.cpu(), item_seq_emb.cpu(), m.cpu()),
                               os.path.join(DATA, "shared", name))
    print(f"data ready under {DATA}")


if __name__ == "__main__":
    main()
