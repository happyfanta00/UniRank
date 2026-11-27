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
// Performance benchmark of the C++ online inference path, on real test samples.
//
// Each measured request goes through the full online path:
//   ids in pinned host memory -> copy to GPU -> sparse lookup -> dense part -> copy predictions back to host
// Requests are consecutive slices of the real test samples; every request in a run
// uses different samples until the sample pool is exhausted, then it wraps around.
//
// Usage:
//   serving/cpp/build/benchmark --artifacts serving_artifacts/<expid> \
//       [--batch_sizes 1,16,64,256,1024,4096] [--warmup 50] [--iters 500] [--repeats 1] [--device 0] \
//       [--predictions_out <file>] [--results_out <file.json>]
// --artifacts is the directory holding dense_aoti.pt2, embedding_tables.pt and test_samples.pt;
// --package, --tables and --samples override the individual files.
// With --repeats R, each batch size is measured in R rounds of --iters requests (one warmup before
// the first round); the reported throughput is the median over the rounds, and the latency
// percentiles pool the requests of all rounds.

#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "ranking_model.h"

using unirank_serving::RankingModel;

namespace {

struct Options {
  std::string package, tables, samples;
  std::vector<int64_t> batch_sizes = {1, 16, 64, 256, 1024, 4096};
  int warmup = 50;
  int iters = 500;
  int repeats = 1;
  int device = 0;
  std::string predictions_out;
  std::string results_out;
};

Options ParseArgs(int argc, char** argv) {
  Options opt;
  std::map<std::string, std::string> kv;
  for (int i = 1; i + 1 < argc; i += 2) kv[argv[i]] = argv[i + 1];
  std::string dir = kv.count("--artifacts") ? kv["--artifacts"] : "";
  opt.package = kv.count("--package") ? kv["--package"] : dir + "/dense_aoti.pt2";
  opt.tables = kv.count("--tables") ? kv["--tables"] : dir + "/embedding_tables.pt";
  opt.samples = kv.count("--samples") ? kv["--samples"] : dir + "/test_samples.pt";
  if (dir.empty() && !(kv.count("--package") && kv.count("--tables") && kv.count("--samples"))) {
    std::cerr << "usage: benchmark (--artifacts <dir> | --package f --tables f --samples f)"
                 " [--batch_sizes 1,16,...] [--warmup N] [--iters N] [--repeats N] [--device N]"
                 " [--predictions_out file] [--results_out file.json]\n";
    std::exit(1);
  }
  if (kv.count("--batch_sizes")) {
    opt.batch_sizes.clear();
    std::stringstream ss(kv["--batch_sizes"]);
    for (std::string item; std::getline(ss, item, ',');) opt.batch_sizes.push_back(std::stoll(item));
  }
  if (kv.count("--warmup")) opt.warmup = std::stoi(kv["--warmup"]);
  if (kv.count("--iters")) opt.iters = std::stoi(kv["--iters"]);
  if (kv.count("--repeats")) opt.repeats = std::stoi(kv["--repeats"]);
  if (kv.count("--device")) opt.device = std::stoi(kv["--device"]);
  if (kv.count("--predictions_out")) opt.predictions_out = kv["--predictions_out"];
  if (kv.count("--results_out")) opt.results_out = kv["--results_out"];
  return opt;
}

double Percentile(std::vector<double> values, double p) {
  std::sort(values.begin(), values.end());
  double rank = p / 100.0 * (values.size() - 1);
  size_t lo = static_cast<size_t>(rank), hi = std::min(lo + 1, values.size() - 1);
  return values[lo] + (values[hi] - values[lo]) * (rank - lo);
}

double Mean(const std::vector<double>& values) {
  return std::accumulate(values.begin(), values.end(), 0.0) / values.size();
}

double Median(std::vector<double> values) { return Percentile(std::move(values), 50); }

struct Result {
  int64_t batch_size;
  double mean, p50, p90, p99, max;               // end-to-end milliseconds, all rounds pooled
  double h2d, sparse, dense, d2h;                 // mean GPU-timeline milliseconds per stage
  double throughput;                              // samples per second, median over rounds
  std::vector<double> round_throughputs;          // samples per second of each round
};

}  // namespace

int main(int argc, char** argv) {
  Options opt = ParseArgs(argc, argv);
  c10::InferenceMode inference_mode_guard;
  torch::Device device(torch::kCUDA, opt.device);

  auto t_load = std::chrono::steady_clock::now();
  RankingModel model(opt.package, opt.tables, device);
  double load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count();
  std::cout << "Model loaded in " << load_seconds << " s ("
            << model.user_features().size() << " user features, "
            << model.item_features().size() << " item features)\n";

  auto samples = unirank_serving::LoadTorchFile(opt.samples).toGenericDict();
  // Requests arrive in host memory; pinned memory allows asynchronous copies to the GPU.
  torch::Tensor user_ids = samples.at("user_ids").toTensor().pin_memory();
  torch::Tensor item_ids = samples.at("item_ids").toTensor().pin_memory();
  torch::Tensor mask = samples.at("mask").toTensor().pin_memory();
  const int64_t num_samples = user_ids.size(0);
  std::cout << "Loaded " << num_samples << " real test samples: user_ids " << user_ids.sizes()
            << ", item_ids " << item_ids.sizes() << ", mask " << mask.sizes() << "\n";

  // 1) Predictions for every sample, for the accuracy check in serving/benchmark_python.py.
  if (!opt.predictions_out.empty()) {
    std::vector<torch::Tensor> chunks;
    for (int64_t start = 0; start < num_samples; start += 4096) {
      int64_t len = std::min<int64_t>(4096, num_samples - start);
      chunks.push_back(model.Predict(user_ids.narrow(0, start, len).to(device),
                                     item_ids.narrow(0, start, len).to(device),
                                     mask.narrow(0, start, len).to(device)).to(torch::kCPU));
    }
    torch::Tensor predictions = torch::cat(chunks).contiguous();
    TORCH_CHECK(predictions.scalar_type() == torch::kFloat && predictions.dim() == 2 &&
                    predictions.size(0) == num_samples,
                "the dense part must return float32 [batch, num_labels], got ", predictions.scalar_type(),
                " ", predictions.sizes());
    std::ofstream out(opt.predictions_out, std::ios::binary);
    out.write(reinterpret_cast<const char*>(predictions.data_ptr<float>()),
              predictions.numel() * sizeof(float));
    std::cout << "Wrote predictions " << predictions.sizes() << " (float32, row-major) to "
              << opt.predictions_out << "\n";
  }

  // 2) Latency and throughput per batch size.
  std::vector<Result> results;
  at::cuda::CUDAEvent e_start(cudaEventDefault), e_h2d(cudaEventDefault), e_sparse(cudaEventDefault),
      e_dense(cudaEventDefault), e_end(cudaEventDefault);
  for (int64_t batch_size : opt.batch_sizes) {
    const int64_t num_slices = num_samples / batch_size;
    if (num_slices == 0) {
      std::cerr << "batch size " << batch_size << " exceeds number of samples, skipped\n";
      continue;
    }
    std::vector<double> e2e, h2d, sparse, dense, d2h, round_throughputs;
    const int total = opt.warmup + opt.repeats * opt.iters;
    double round_ms = 0;
    for (int it = 0; it < total; ++it) {
      int64_t start = (it % num_slices) * batch_size;
      auto t0 = std::chrono::steady_clock::now();
      e_start.record();
      torch::Tensor u = user_ids.narrow(0, start, batch_size).to(device, /*non_blocking=*/true);
      torch::Tensor i = item_ids.narrow(0, start, batch_size).to(device, /*non_blocking=*/true);
      torch::Tensor m = mask.narrow(0, start, batch_size).to(device, /*non_blocking=*/true);
      e_h2d.record();
      auto embeddings = model.SparseLookup(u, i);
      e_sparse.record();
      torch::Tensor predictions = model.DenseForward(embeddings, m);
      e_dense.record();
      torch::Tensor host_predictions = predictions.to(torch::kCPU);  // blocks until the request is done
      e_end.record();
      e_end.synchronize();
      auto t1 = std::chrono::steady_clock::now();
      if (it < opt.warmup) continue;
      double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      e2e.push_back(ms);
      h2d.push_back(e_start.elapsed_time(e_h2d));
      sparse.push_back(e_h2d.elapsed_time(e_sparse));
      dense.push_back(e_sparse.elapsed_time(e_dense));
      d2h.push_back(e_dense.elapsed_time(e_end));
      round_ms += ms;
      if ((it - opt.warmup + 1) % opt.iters == 0) {
        round_throughputs.push_back(batch_size * 1000.0 * opt.iters / round_ms);
        round_ms = 0;
      }
    }
    Result r{batch_size, Mean(e2e), Percentile(e2e, 50), Percentile(e2e, 90), Percentile(e2e, 99),
             *std::max_element(e2e.begin(), e2e.end()), Mean(h2d), Mean(sparse), Mean(dense), Mean(d2h),
             Median(round_throughputs), round_throughputs};
    results.push_back(r);
  }

  std::printf("\nC++ online inference, %d round(s) x %d measured requests per batch size (after %d warmup);"
              " samples/s is the median over rounds\n", opt.repeats, opt.iters, opt.warmup);
  std::printf("%8s | %9s %9s %9s %9s | %8s %8s %8s %8s | %12s\n", "batch", "mean_ms", "p50_ms", "p90_ms",
              "p99_ms", "h2d_ms", "sparse", "dense", "d2h_ms", "samples/s");
  for (const auto& r : results) {
    std::printf("%8ld | %9.3f %9.3f %9.3f %9.3f | %8.3f %8.3f %8.3f %8.3f | %12.0f\n", r.batch_size, r.mean,
                r.p50, r.p90, r.p99, r.h2d, r.sparse, r.dense, r.d2h, r.throughput);
  }

  if (!opt.results_out.empty()) {
    std::ofstream out(opt.results_out);
    out << "{\n  \"pipeline\": \"cpp_aoti\",\n  \"load_seconds\": " << load_seconds
        << ",\n  \"warmup\": " << opt.warmup << ",\n  \"iters\": " << opt.iters
        << ",\n  \"repeats\": " << opt.repeats << ",\n  \"results\": [\n";
    for (size_t k = 0; k < results.size(); ++k) {
      const auto& r = results[k];
      out << "    {\"batch_size\": " << r.batch_size << ", \"mean_ms\": " << r.mean << ", \"p50_ms\": " << r.p50
          << ", \"p90_ms\": " << r.p90 << ", \"p99_ms\": " << r.p99 << ", \"max_ms\": " << r.max
          << ", \"h2d_ms\": " << r.h2d << ", \"sparse_ms\": " << r.sparse << ", \"dense_ms\": " << r.dense
          << ", \"d2h_ms\": " << r.d2h << ", \"samples_per_second\": " << r.throughput
          << ", \"round_samples_per_second\": [";
      for (size_t j = 0; j < r.round_throughputs.size(); ++j)
        out << (j ? ", " : "") << r.round_throughputs[j];
      out << "]}"
          << (k + 1 < results.size() ? ",\n" : "\n");
    }
    out << "  ]\n}\n";
    std::cout << "Wrote " << opt.results_out << "\n";
  }
  return 0;
}
