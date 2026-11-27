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
"""Shared helpers for the serving pipeline described in docs/serving.md.

The served model is split into two parts:
  * sparse part: embedding-table lookups, done outside the compiled graph;
  * dense part:  everything after the lookups, exported with torch.export and
                 compiled ahead of time with AOTInductor.
"""

import os

import torch
from torch import nn

from unirank.features import FeatureMap
from unirank.utils import load_config
import model_zoo

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ARTIFACT_ROOT = os.path.join(REPO_ROOT, "serving_artifacts")


def artifact_dir(expid, artifact_root=None):
    return os.path.join(artifact_root or DEFAULT_ARTIFACT_ROOT, expid)


def load_params(expid, config_dir=None):
    params = load_config(config_dir or os.path.join(REPO_ROOT, "config"), expid)
    # Serving builds a single-GPU, fp32, uncompiled model. torch.compile must be
    # off, otherwise the dense sub-modules are replaced by compile wrappers.
    params.update(gpu=0, enable_torch_compile=False, enable_bf16=False,
                  distributed=False, rank=0, local_rank=0, world_size=1)
    return params


def load_feature_map(params):
    data_dir = os.path.join(params["data_root"], params["dataset_id"])
    feature_map = FeatureMap(params["dataset_id"], data_dir)
    feature_map.load(os.path.join(data_dir, "feature_map.json"), params)
    return feature_map


def default_checkpoint_path(params):
    return os.path.join(REPO_ROOT, params["model_root"], params["dataset_id"],
                        params["model_id"] + ".model")


def load_trained_model(expid, checkpoint=None, device="cuda:0", config_dir=None):
    """Build the model of an experiment and load its trained weights (eval mode)."""
    params = load_params(expid, config_dir)
    params["model_id"] = expid
    feature_map = load_feature_map(params)
    model = getattr(model_zoo, params["model"])(feature_map, **params)

    checkpoint = checkpoint or default_checkpoint_path(params)
    state_dict = torch.load(checkpoint, map_location="cpu")
    # Checkpoints are saved from a torch.compile'd model, whose parameter names
    # carry an extra "_orig_mod." segment.
    state_dict = {name.replace("._orig_mod", "").replace("_orig_mod.", ""): value
                  for name, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    model.eval().to(device)
    return model, feature_map, params


def split_feature_names(feature_map):
    """Return (user_features, item_features) in the order the model concatenates them.

    user_features: user and context features, one id per sample.
    item_features: features of the history items and the target item, one id per
                   sequence position (history positions followed by the target).
    The order is the order of feature_map.features, which is the order used by
    FeatureEmbeddingDict.dict2tensor when it concatenates embeddings.
    """
    user_features, item_features = [], []
    for name, spec in feature_map.features.items():
        if spec["type"] == "meta" or name in feature_map.labels:
            continue
        if spec["type"] != "categorical":
            raise NotImplementedError(
                f"Feature {name} has type {spec['type']}; the serving sparse part only "
                f"implements categorical embedding lookups.")
        if spec.get("share_embedding"):
            raise NotImplementedError(f"Feature {name} shares an embedding table; not supported.")
        if spec.get("source") in ("item", "action"):
            item_features.append(name)
        else:
            user_features.append(name)
    return user_features, item_features


def embedding_tables(model, feature_names):
    layers = model.embedding_layer.embedding_layer.embedding_layers
    return [layers[name].weight for name in feature_names]


def sparse_lookup(user_tables, item_tables, user_ids, item_ids):
    """Sparse part of the served model.

    user_ids: int64 [batch, num_user_features]
    item_ids: int64 [batch, seq_len + 1, num_item_features]
    returns user_context_emb [batch, num_user_features * dim]
            item_seq_emb     [batch, seq_len + 1, num_item_features * dim]
    The C++ server (serving/cpp/ranking_model.cpp) implements exactly the same steps.
    """
    user_context_emb = torch.cat(
        [nn.functional.embedding(user_ids[:, i], table) for i, table in enumerate(user_tables)], dim=-1)
    item_seq_emb = torch.cat(
        [nn.functional.embedding(item_ids[:, :, i], table) for i, table in enumerate(item_tables)], dim=-1)
    return user_context_emb, item_seq_emb


class RankMixerDenseTower(nn.Module):
    """Dense part of RankMixer: the second half of model_zoo/RankMixer.py RankMixer.forward.

    It only references the dense sub-modules, never the embedding layer, so the
    exported graph does not carry the embedding tables.
    """

    def __init__(self, model):
        super().__init__()
        self.attention_layers = model.attention_layers
        self.unified_tokenizer_layer = model.unified_tokenizer_layer
        self.unified_interaction_layers = model.unified_interaction_layers
        self.tower = model.tower
        self.output_activation = model.output_activation
        self.tokenizer_uses_field_input = model.tokenizer_uses_field_input
        self.num_tokenizer_fields = model.num_tokenizer_fields
        self.embedding_dim = model.embedding_dim
        self.num_tasks = model.num_tasks

    def forward(self, user_context_emb, item_seq_emb, mask):
        # user_context_emb: [batch, num_user_features * dim]
        # item_seq_emb:     [batch, seq_len + 1, num_item_features * dim]; last position is the target item
        # mask:             [batch, seq_len]; 1 for valid history positions, 0 for padding
        batch_size = mask.shape[0]
        target_emb = item_seq_emb[:, -1, :]
        sequence_emb = item_seq_emb[:, :-1, :]
        seq_pooling_emb = self.attention_layers(target_emb, sequence_emb, mask)
        feature_embeddings = torch.cat([user_context_emb, target_emb, seq_pooling_emb], dim=-1)
        if self.tokenizer_uses_field_input:
            feature_embeddings = feature_embeddings.reshape(
                batch_size, self.num_tokenizer_fields, self.embedding_dim)
        tokens = self.unified_interaction_layers(self.unified_tokenizer_layer(feature_embeddings))
        pooled = tokens.mean(dim=1)
        predictions = [self.output_activation[i](self.tower[i](pooled)) for i in range(self.num_tasks)]
        return torch.cat(predictions, dim=1)  # [batch, num_tasks]


DENSE_TOWERS = {"RankMixer": RankMixerDenseTower}


def build_dense_tower(model, params):
    if params["model"] not in DENSE_TOWERS:
        raise NotImplementedError(
            f"No dense tower defined for model {params['model']}. Add one to "
            f"serving/model_utils.py DENSE_TOWERS, mirroring the model's forward().")
    return DENSE_TOWERS[params["model"]](model).eval()


def original_model_predict(model, feature_map, user_features, item_features, user_ids, item_ids, mask):
    """Run the unmodified training-time model on packed ids; returns [batch, num_tasks]."""
    batch_dict = {name: user_ids[:, i] for i, name in enumerate(user_features)}
    item_dict = {name: item_ids[:, :, i] for i, name in enumerate(item_features)}
    out = model((batch_dict, item_dict, mask))
    return torch.cat([out[f"{label}_pred"] for label in feature_map.labels], dim=1)
