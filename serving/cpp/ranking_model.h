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
//
// Online inference of a UniRank model, as described in docs/serving.md:
//   sparse part: embedding-table lookups with libtorch, on the GPU;
//   dense part:  the AOTInductor package produced by serving/export_model.py.

#pragma once

#include <memory>
#include <string>
#include <vector>

#include <torch/torch.h>
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

namespace unirank_serving {

// Load an object saved with torch.save in Python.
c10::IValue LoadTorchFile(const std::string& path);

struct DenseInputs {
  torch::Tensor user_context_emb;  // float32 [batch, num_user_features * dim]
  torch::Tensor item_seq_emb;      // float32 [batch, seq_len + 1, num_item_features * dim]
};

class RankingModel {
 public:
  // dense_package_path: dense_aoti.pt2;  embedding_tables_path: embedding_tables.pt
  RankingModel(const std::string& dense_package_path,
               const std::string& embedding_tables_path,
               const torch::Device& device);

  // Full online inference. All inputs must already be on the model's device.
  //   user_ids: int64 [batch, num_user_features]
  //   item_ids: int64 [batch, seq_len + 1, num_item_features]
  //   mask:     float32 [batch, seq_len]
  // Returns float32 [batch, num_labels] on the device.
  torch::Tensor Predict(const torch::Tensor& user_ids,
                        const torch::Tensor& item_ids,
                        const torch::Tensor& mask);

  // The two stages of Predict, exposed separately for benchmarking.
  DenseInputs SparseLookup(const torch::Tensor& user_ids, const torch::Tensor& item_ids);
  torch::Tensor DenseForward(const DenseInputs& embeddings, const torch::Tensor& mask);

  const torch::Device& device() const { return device_; }
  const std::vector<std::string>& user_features() const { return user_features_; }
  const std::vector<std::string>& item_features() const { return item_features_; }

 private:
  torch::Device device_;
  std::vector<std::string> user_features_;
  std::vector<std::string> item_features_;
  std::vector<torch::Tensor> user_tables_;  // one table per user feature, on device_
  std::vector<torch::Tensor> item_tables_;  // one table per item feature, on device_
  std::unique_ptr<torch::inductor::AOTIModelPackageLoader> dense_;
};

}  // namespace unirank_serving
