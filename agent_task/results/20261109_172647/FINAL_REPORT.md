# FINAL REPORT — UniRank_graph_opt (RankMixer dense part)

## Submission
- Submitted run: **28** — `throughput_samples_per_s = 2,603,590` (baseline 854,575 → **+204.7%**, 3.05x).
- Batch 4096 latency: 1.573 ms per request (h2d 0.418, sparse 0.503, **dense 0.621** (baseline 3.79 ms, 6.1x), d2h 0.024).
- Max AUC drop vs the fp32 model: **5e-6** (limit 1e-3); ≤1.2e-5 over all runs of this design.
- Fresh-compile samples of the identical final file (runs 23, 24, 26, 27, 28):
  2.561 / 2.597 / 2.601 / 2.599 / 2.604 M samples/s (dense 0.621–0.624 ms). The spread comes from
  autotuning noise in fresh compiles and from a bimodal sparse-stage time (0.50 vs 0.53 ms) that varies
  per compiled artifact and lies outside the dense part. The hidden evaluation recompiles, so expect ~2.56–2.60M.

## What changed vs. the baseline (all in `graph_opt.py`)
`optimize()` rebuilds the dense part as one module from the exported weights (weights pre-transformed in fp64):

1. **Target attention re-associated (biggest FLOP cut).** score_j = (t W_qᵀ)·(W_k x_j)/16 = (t A)·x_j with
   A = W_qᵀW_k/16 (96x96), and the output W_o W_v Σ p_j x_j. The K/V projections of all 100 history items
   (≈7.4 MFLOP/sample) disappear; W_o W_v is folded into the last tokenizer chunk's weight. What remains is
   two memory-bound passes over the 159 MB fp32 history (scores; weighted sum). Fully masked rows give 0 like SDPA.
2. **L2-aware attention passes.** The score pass also writes an fp16 copy of the history (forced to
   materialize with four exact zero addends), which the weighted-sum pass re-reads mostly from L2, in the
   opposite batch order. The whole batch is processed in reversed order (flip; the model is per-sample),
   because the sparse lookup writes item_seq_emb right before the dense part and its tail is still in L2.
   Attention: ~360 µs (fp32 SDPA mem-efficient kernel + projections) → ~130 µs.
3. **Tokenizer** as one bmm over the 4 chunks; **RankMixer layers** in token-major layout [T,B,D] so the
   per-token FFNs are plain bmms; token mixing becomes index math fused into the LayerNorm kernel;
   pffn LayerNorm affine folded into W1/b1; mixer-LN statistics as fp32 sum/sum-of-squares (cheaper kernel).
4. **Towers**: first layers of the 6 towers concatenated into one matmul, layers 2/3 as bmm.
5. **Precision**: fp16 matmul inputs/outputs with fp32 accumulation; residual stream, LayerNorms,
   softmax and the attention scores' accumulation in fp32. (bf16 was tested: ~8x larger logit error and
   AUC deltas up to 5e-4 — too close to the limit; fp8 for the history copy likewise rejected.)
6. **Compile options**: a post-grad custom pass that only sets inductor's size hint of the dynamic batch
   to 4096 (instead of the export example's 64) so heuristics/autotuning target the serving batch;
   `max_autotune` (Triton GEMM templates beat cuBLAS sm80 kernels: ~20 µs vs 26 µs per FFN GEMM),
   `max_epilogue_benchmarked_choices=4`, thorough coordinate-descent tuning (radius 2, all directions),
   which reduced fresh-compile variance (the LN-statistics kernel config was the main variance source).
7. **bmm1 as `baddbmm`** (bias as the GEMM addend, fp16): different template/epilogue selection for the
   fused bias+GELU GEMM, ~2 µs per layer faster.

Dense time breakdown now (≈620 µs): GEMM templates ~340 µs (12 FFN GEMMs ≈300), attention ~145 µs,
LayerNorm/elementwise ~100 µs, small kernels/gaps ~35 µs.

## Accuracy impact
fp16 matmuls: logit error mean ~1e-3–3e-3, max ~1e-2 on calibration data; AUC drop ≤ 1.2e-5 on all
runs (is_follow / is_forward included). Works for batch 1..16384 and arbitrary masks (checked 1, 7, 333,
4097, 16384 with partially and fully masked rows).

## Tried and rejected (see /task/scratch/NOTES.md)
FlexAttention (export fails), history-chunked online-softmax attention, zigzag two fp32 passes,
batch-major single-kernel LayerNorm, fp16 residual stream, tanh GELU, GELU as bmm prologue (bmm template
has no prologue fusion), per-token 2-D matmuls, N-split FFN, block-diagonal towers, K padding,
transposed weights, EXHAUSTIVE GEMM search (25 min compile, slower), CD radius 3 (too slow), hints
2048/6144/8192, multi_kernel, freezing/shape padding, TMA persistent matmul, aggressive fusion.

## What I would try next
- Hand-written fused kernels are out of scope here, but the biggest remaining gap is the FFN GEMMs
  (~45% of peak at K=256/512) and a single-pass attention (one read of the history, ~70 µs saving).
- Pinning kernel configs (e.g. a shipped autotune cache) to remove fresh-compile variance.
- Understanding the sparse-stage bimodality (0.50 vs 0.53 ms), which depends on the compiled artifact.
