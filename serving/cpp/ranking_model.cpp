// =========================================================================
// Copyright (C) 2026. UniRank Authors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// =========================================================================

#include "ranking_model.h"

#include <fstream>
#include <iterator>
#include <stdexcept>

namespace unirank_serving {

c10::IValue LoadTorchFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("Cannot open " + path);
  std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  return torch::pickle_load(bytes);
}

namespace {

std::vector<std::string> ToStrings(const c10::IValue& value) {
  std::vector<std::string> out;
  for (const auto& item : value.toList()) out.push_back(item.get().toStringRef());
  return out;
}

std::vector<torch::Tensor> ToDeviceTensors(const c10::IValue& value, const torch::Device& device) {
  std::vector<torch::Tensor> out;
  for (const auto& item : value.toList()) out.push_back(item.get().toTensor().to(device));
  return out;
}

}  // namespace

RankingModel::RankingModel(const std::string& dense_package_path,
                           const std::string& embedding_tables_path,
                           const torch::Device& device)
    : device_(device) {
  c10::InferenceMode inference_mode_guard;
  auto tables = LoadTorchFile(embedding_tables_path).toGenericDict();
  user_features_ = ToStrings(tables.at("user_features"));
  item_features_ = ToStrings(tables.at("item_features"));
  user_tables_ = ToDeviceTensors(tables.at("user_tables"), device_);
  item_tables_ = ToDeviceTensors(tables.at("item_tables"), device_);
  if (user_tables_.size() != user_features_.size() || item_tables_.size() != item_features_.size()) {
    throw std::runtime_error("embedding_tables.pt: number of tables does not match number of features");
  }
  dense_ = std::make_unique<torch::inductor::AOTIModelPackageLoader>(
      dense_package_path, "model", /*run_single_threaded=*/false, /*num_runners=*/1,
      /*device_index=*/device_.has_index() ? device_.index() : -1);
}

DenseInputs RankingModel::SparseLookup(const torch::Tensor& user_ids, const torch::Tensor& item_ids) {
  // Same steps as serving/model_utils.py sparse_lookup: one lookup per feature,
  // then concatenate along the last dimension in feature order.
  std::vector<torch::Tensor> user_embs, item_embs;
  user_embs.reserve(user_tables_.size());
  item_embs.reserve(item_tables_.size());
  for (size_t i = 0; i < user_tables_.size(); ++i) {
    user_embs.push_back(torch::embedding(user_tables_[i], user_ids.select(1, static_cast<int64_t>(i))));
  }
  for (size_t i = 0; i < item_tables_.size(); ++i) {
    item_embs.push_back(torch::embedding(item_tables_[i], item_ids.select(2, static_cast<int64_t>(i))));
  }
  return {torch::cat(user_embs, /*dim=*/-1), torch::cat(item_embs, /*dim=*/-1)};
}

torch::Tensor RankingModel::DenseForward(const DenseInputs& embeddings, const torch::Tensor& mask) {
  std::vector<torch::Tensor> outputs = dense_->run({embeddings.user_context_emb, embeddings.item_seq_emb, mask});
  return outputs[0];
}

torch::Tensor RankingModel::Predict(const torch::Tensor& user_ids,
                                    const torch::Tensor& item_ids,
                                    const torch::Tensor& mask) {
  return DenseForward(SparseLookup(user_ids, item_ids), mask);
}

}  // namespace unirank_serving
