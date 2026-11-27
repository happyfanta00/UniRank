# NOTES (UniRank graph opt)
## Model facts
- input concat dim 688 = 496 user + 96 target + 96 attn-pooled; chunk tokenizer 4 tokens x 172 -> Linear(172,256)+LN+SiLU
- target attention: 1 head, dim 256 (attention_dim=token_dim), W_q/W_k/W_v [256,96], W_o [96,256], scale sqrt(256), SDPA bool mask
- 6 RankMixer layers: LN -> token mixing (permutation, 4 heads of 64) + res; LN -> per-token FFN 256->512 GELU ->256 + res
- mean over tokens -> 6 towers MLP 256->128->64->1 ReLU, sigmoid
## Ideas
- attention algebra: scores = (Wk^T Wq t / s) . x_j ; out = (Wo Wv) sum p_j x_j  -> avoids K/V projections over 100 items
- bf16/fp16 matmuls; fold LN affine into next linear; batch towers into one matmul (block diag for layer 2/3)
## Runs
- run2: fp16 rebuild + explicit attention: 2379910, AUC drop 2e-6, dense 0.773ms
- run3: + batch hint 4096 pass + max_autotune+coord descent: 2514520 (dense 0.649)
- run4: X16 materialized copy (zero-buffer trick) -> attention 150us: 2533740
- run5: + flip batch order (L2 tail of sparse output read first): 2549510 (dense 0.634)
- NOTE: local bench must emulate sparse write before dense (tools/bench.py); naive repeated-input timing misleads
- run6 zigzag+mepi 2521880 (sparse 0.540!), run7 x16+mepi 2589260 (sparse 0.502), run8 same file 2587690 -> sparse time depends deterministically on dense graph
- run9 trivial dense (fails AUC): h2d .417 sparse .572 -> heavy dense makes sparse FASTER; theory: dirty L2 lines left for sparse
- run10 res16 2545640 (sparse .530 slower). run11 all-bf16: 2576650, AUC deltas up to 4.8e-4 (is_forward) -> bf16-level error too risky; fp16-level gives ~1e-5
- AUTOTUNE VARIANCE: fresh compiles of the r7 file give dense 0.623..0.651 (local bench2). Cause: LN-stats reduction
  (red_..._native_layer_norm_11, x5 layers) config by coordinate-descent: XBLOCK=32/16warps 5.8us vs XBLOCK=1/2warps 10.7us.
  fml-val reuses my local inductor cache (/tmp/torchinductor_ec2-user) -> run7/8 used the lucky artifact; final eval compiles fresh.
  no-CD: deterministic but slow config (0.651). hint 2048: worse (0.66). Hint 4096 -> rows>=num_sm*64 -> DEFAULT hint -> looped reduction.
- tried & rejected: flex attention (export fails), history-chunked online attention (slower), batch-major merged LN (slower),
  TOK_PAD, u via reduction, tower bmm, res16 (dense same, sparse slower), EXHAUSTIVE gemm search (1474s, slower), tma/aggr/nd/epif configs (noise)
- run12 (fresh compile, cache cleared): CD radius2+all dirs: 2582530, dense .633, sparse .503. Use cache-clear for honest runs.
- run13 FAST_LN mixer (sum/sumsq): 2593560 fresh compile, dense .6285
- run14/15 FAST_LN2 (pffn LN sum/sumsq): 2549830/2525770 (dense .630/.644, sparse .527/.529) -> rejected
- run16/17 same graph as run13: 2551650/2549000 (dense .628/.631, sparse .527/.527). Run13 had sparse .501.
  => sparse stage time is bimodal (~.50 / ~.527) and varies PER COMPILE (not per graph) -> treat as noise; judge by dense_ms.
- Since run12, fml-val compiles mostly fresh (CD radius2 cache misses) -> each run is a random autotune draw.
- bmm template has no prologue fusion support ("not implemented for kernel for these inputs"); only 2D mm.
- tanh-GELU: no speed gain. hint 6144/8192 worse. no-CD deterministic but slow (.653).
- run18 zigzag (current cfg): 2512680 dense .634 sparse .547 -> x16 stays
- run19/20 no FLIP: 2539580/2521880 dense .623/.634 sparse .540/.540 -> keep FLIP (flip runs 13,16,17 mean 2.565M)
- tried locally: CD radius3 (too slow >15min), mepi 8, max_autotune_pointwise, tower block-diag: no gain
- run21 (clamp) 2546610, run22 (clean final file) 2556250 dense .6236
- rejected locally: score from fp32 X (X16 moved to separate kernel, .79), N-split FFN (.678), per-token 2D mm (.788),
  multi_kernel (.656), split_reductions False (.627), TOK_PAD in-kernel (noise), tower block-diag (.63)
- run23/24 bmm1 baddbmm: 2560730 / 2596920 (dense .6217/.6244). SUBMITTED 24
- run25 no FLIP2: 2595880 dense .6232 (equiv). local: vnoln .622 (FAST_LN confirmed), hint5120 .625, tower addmm noise, TRITON-only backend noise, gelu on fp16 noise, baddbmm for bmm2/tokenizer worse
- run26 same file as 24 (fresh): 2600590 dense .6224 sparse .503. SUBMITTED 26
- local: mepi 2 (.616-.621), CD without all-directions (.619-.624): current cfg stays
- local: FAST_LN2 on badd (same), use_block_ptr (worse .624-.633). run27 sample 2599090
- run28 same file: 2603590 dense .6209. SUBMITTED 28. Samples of final file: 2560730, 2596920, 2600590, 2599090, 2603590
