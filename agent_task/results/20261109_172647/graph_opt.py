"""Graph optimization of the RankMixer dense part -- the ONLY file that is evaluated.

`python eval_graph_opt.py` (run by `fml-val`) does, in a fresh copy of this repository:

    ep = torch.export.load("/data/unirank/shared/dense_exported_program.pt2")   # baseline graph, fp32
    module = optimize(ep.module(), example_inputs)                                # <- this file
    ep_opt = torch.export.export(module, example_inputs,
                                 dynamic_shapes=<batch dimension of every input: 1..16384>)
    torch._inductor.aoti_compile_and_package(ep_opt, inductor_configs=inductor_configs())  # <- this file
    C++ online inference on real samples: accuracy check + end-to-end throughput at batch 4096

Optimizations (relative to the exported graph):
  * The dense part is rebuilt as one module from the exported weights (pre-transformed in fp64).
  * Target attention re-associated: score_j = (t Wq^T).(Wk x_j)/16 = (t A).x_j with A = Wq^T Wk / 16,
    output = Wo Wv sum_j p_j x_j. The K/V projections over the 100 history items disappear; the
    attention is two memory-bound passes over the raw 96-dim item embeddings (scores, then weighted
    sum), and Wo Wv is folded into the tokenizer weight of the last chunk. Fully masked rows give 0
    (as the baseline SDPA). The score pass also writes an fp16 copy of the history which the
    weighted-sum pass re-reads (mostly from L2) in the opposite batch order.
  * The batch is processed in reverse order (flip; per-sample model, flipped back at the end): the
    sparse part writes item_seq_emb right before the dense part, so its tail is still in L2.
  * Tokenizer: the 4 chunk linears become one bmm.
  * RankMixer stack kept in token-major layout [T, B, D] so the per-token FFNs are plain bmms;
    the token mixing permutation is index math fused into the layer-norm kernel; the pffn
    layer-norm affine is folded into W1/b1; mixer-LN statistics via fp32 sum / sum of squares.
  * Towers: first layers concatenated into one matmul, layers 2/3 as bmm.
  * fp16 matmul inputs/outputs (fp32 accumulation), fp32 residual stream / LN / softmax.
  * Compile: inductor size hint of the dynamic batch set to 4096 (custom post-grad pass that only
    changes the hint), max_autotune GEMM templates, thorough coordinate-descent tuning.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import sympy
from torch._inductor.custom_graph_pass import CustomGraphPass

MM_DTYPE = torch.float16   # matmul input/output dtype (fp32 accumulation)
HINT_BATCH = 4096          # inductor size hint for the dynamic batch dimension (serving batch size)


class FastRankMixer(nn.Module):
    def __init__(self, sd, mm_dtype=MM_DTYPE):
        super().__init__()
        f64 = lambda x: x.detach().to(torch.float64)
        dt = mm_dtype
        self.dt = dt
        Wq = f64(sd["attention_layers.W_q.weight"])  # [256, 96]
        Wk = f64(sd["attention_layers.W_k.weight"])
        Wv = f64(sd["attention_layers.W_v.weight"])
        Wo = f64(sd["attention_layers.W_o.weight"])  # [96, 256]
        A = (Wq.T @ Wk) / 16.0          # scores: (t @ A) . x_j   (1/sqrt(256) folded)  [96, 96]
        M = Wo @ Wv                     # attn_out = pooled @ M^T  [96, 96]
        self.register_buffer("A", A.float())
        for i in range(4):              # exact no-op addends, see forward()
            self.register_buffer(f"z{i}", torch.zeros(96, dtype=torch.float32))

        # tokenizer: input [user(496), t(96), attn_out(96)] -> 4 chunks of 172 -> Linear(172,256)
        Wt = [f64(sd[f"unified_tokenizer_layer.token_mlps.{i}.mlp.0.weight"]) for i in range(4)]  # [256,172]
        bt = [f64(sd[f"unified_tokenizer_layer.token_mlps.{i}.mlp.0.bias"]) for i in range(4)]
        # last chunk = [t[20:96] (76), attn_out (96)]; fold M: attn_out @ W3[:,76:]^T = pooled @ (W3[:,76:] M)^T
        W3 = Wt[3]
        W3_full = torch.cat([W3[:, :76], W3[:, 76:] @ M], dim=1)
        Wtok = torch.stack([Wt[0].T, Wt[1].T, Wt[2].T, W3_full.T])  # [4, 172, 256]
        self.register_buffer("Wtok", Wtok.to(dt))
        self.register_buffer("btok", torch.stack(bt)[:, None, :].float())  # [4,1,256]
        self.register_buffer("lntok_w", torch.stack(
            [f64(sd[f"unified_tokenizer_layer.token_mlps.{i}.mlp.1.weight"]) for i in range(4)])[:, None, :].float())
        self.register_buffer("lntok_b", torch.stack(
            [f64(sd[f"unified_tokenizer_layer.token_mlps.{i}.mlp.1.bias"]) for i in range(4)])[:, None, :].float())

        self.L = 6
        p = "unified_interaction_layers."
        for l in range(self.L):
            self.register_buffer(f"mn_w{l}", f64(sd[p + f"mixer_norms.{l}.weight"]).float())
            self.register_buffer(f"mn_b{l}", f64(sd[p + f"mixer_norms.{l}.bias"]).float())
            g = f64(sd[p + f"pffn_norms.{l}.weight"])
            be = f64(sd[p + f"pffn_norms.{l}.bias"])
            W1 = f64(sd[p + f"pffn_layers.{l}.W1"])  # [4,256,512]
            b1 = f64(sd[p + f"pffn_layers.{l}.b1"])  # [4,512]
            W2 = f64(sd[p + f"pffn_layers.{l}.W2"])  # [4,512,256]
            b2 = f64(sd[p + f"pffn_layers.{l}.b2"])  # [4,256]
            # pffn LayerNorm affine folded into W1 / b1
            self.register_buffer(f"W1_{l}", (g[None, :, None] * W1).to(dt))
            self.register_buffer(f"b1_{l}", (b1 + torch.einsum("d,tdk->tk", be, W1))[:, None, :].float())
            self.register_buffer(f"W2_{l}", W2.to(dt))
            self.register_buffer(f"b1h_{l}", (b1 + torch.einsum("d,tdk->tk", be, W1))[:, None, :].to(dt))
            self.register_buffer(f"b2_{l}", b2[:, None, :].float())

        # towers: 256 -> 128 -> 64 -> 1, x6
        T1 = [f64(sd[f"tower.{i}.mlp.0.weight"]) for i in range(6)]
        c1 = [f64(sd[f"tower.{i}.mlp.0.bias"]) for i in range(6)]
        T2 = [f64(sd[f"tower.{i}.mlp.2.weight"]) for i in range(6)]
        c2 = [f64(sd[f"tower.{i}.mlp.2.bias"]) for i in range(6)]
        T3 = [f64(sd[f"tower.{i}.mlp.4.weight"]) for i in range(6)]
        c3 = [f64(sd[f"tower.{i}.mlp.4.bias"]) for i in range(6)]
        self.register_buffer("T1", torch.cat(T1, 0).T.contiguous().to(dt))  # [256, 768]
        self.register_buffer("c1", torch.cat(c1).float())
        self.register_buffer("T2", torch.stack([w.T for w in T2]).to(dt))  # [6,128,64]
        self.register_buffer("c2", torch.stack(c2)[:, None, :].float())  # [6,1,64]
        self.register_buffer("T3", torch.stack([w.T for w in T3]).to(dt))  # [6,64,1]
        self.register_buffer("c3", torch.stack(c3)[:, None, :].float())  # [6,1,1]

    def forward(self, user_context_emb, item_seq_emb, mask):
        B = user_context_emb.shape[0]
        dt = self.dt
        # Process the batch in reverse order: the sparse part writes item_seq_emb just before the
        # dense part, so its tail is still in L2 -- read that first. (Per-sample model: the result
        # is flipped back at the end.)
        user_context_emb = user_context_emb.flip(0)
        item_seq_emb = item_seq_emb.flip(0)
        mask = mask.flip(0)

        # ---- target attention (re-associated, see module docstring) ----
        t = item_seq_emb[:, 100, :]                    # [B,96] target item
        X = item_seq_emb[:, :100, :]                   # [B,100,96] history
        u = t @ self.A                                 # [B,96]
        # fp16 copy of the history, written by the score pass and re-read (mostly from L2) by the
        # weighted sum. The four zero buffers are exact no-ops; they make inductor materialize X16 (a
        # pointwise node with > realize_reads_threshold input buffers and 2 users) instead of inlining.
        X16 = (X + self.z0 + self.z1 + self.z2 + self.z3).to(torch.float16)
        s = (X16.float() * u[:, None, :]).sum(-1)      # [B,100] scores
        s = s.masked_fill(mask == 0, float("-inf"))
        p = torch.nan_to_num(torch.softmax(s, -1), nan=0.0)   # fully masked rows -> 0 (as SDPA)
        # weighted sum in the opposite batch order: starts with the rows the score pass wrote last
        pooled = (p.flip(0)[:, :, None] * X16.flip(0).float()).sum(1).flip(0)   # [B,96]

        # ---- tokenizer: chunks [T, B, 172] -> one bmm ----
        c0 = user_context_emb[:, 0:172]
        c1 = user_context_emb[:, 172:344]
        c2 = torch.cat([user_context_emb[:, 344:496], t[:, :20]], dim=1)
        c3 = torch.cat([t[:, 20:], pooled], dim=1)
        chunks = torch.stack([c0, c1, c2, c3]).to(dt)  # [4,B,172]
        h = torch.bmm(chunks, self.Wtok).float() + self.btok
        h = F.layer_norm(h, (256,)) * self.lntok_w + self.lntok_b
        x = F.silu(h)                                  # [4,B,256] fp32 residual stream (token-major)

        # ---- RankMixer layers ----
        for l in range(self.L):
            # mixer LayerNorm, statistics as fp32 sum / sum of squares
            mu = x.mean(-1, keepdim=True)
            var = ((x * x).mean(-1, keepdim=True) - mu * mu).clamp_min(0.0)
            y = (x - mu) * torch.rsqrt(var + 1e-5) * getattr(self, f"mn_w{l}") + getattr(self, f"mn_b{l}")
            # token mixing: new[h, b, t*64:(t+1)*64] = y[t, b, h*64:(h+1)*64]
            y = y.view(4, B, 4, 64).permute(2, 1, 0, 3).reshape(4, B, 256)
            x = x + y
            z = F.layer_norm(x, (256,)).to(dt)         # pffn LN (affine folded into W1/b1)
            hh = torch.baddbmm(getattr(self, f"b1h_{l}"), z, getattr(self, f"W1_{l}")).float()
            hh = F.gelu(hh).to(dt)
            x = x + (torch.bmm(hh, getattr(self, f"W2_{l}")).float() + getattr(self, f"b2_{l}"))

        # ---- towers ----
        pooled_tok = x.mean(dim=0)                     # [B,256]
        a1 = torch.relu(pooled_tok.to(dt) @ self.T1 + self.c1)     # [B,768]
        a1 = a1.view(B, 6, 128).transpose(0, 1).to(dt)             # [6,B,128]
        a2 = torch.relu(torch.bmm(a1, self.T2).float() + self.c2).to(dt)  # [6,B,64]
        a3 = torch.bmm(a2, self.T3).float() + self.c3              # [6,B,1]
        out = torch.sigmoid(a3[:, :, 0].T).flip(0)                 # [B,6], original batch order
        return out.contiguous()


def optimize(gm: torch.fx.GraphModule, example_inputs) -> torch.nn.Module:
    sd = dict(gm.named_parameters())
    sd.update(dict(gm.named_buffers()))
    dev = example_inputs[0].device
    return FastRankMixer(sd).to(dev).eval()


class _BatchHintPass(CustomGraphPass):
    """Compile-time only: make inductor's heuristics/autotuning use HINT_BATCH (the serving batch
    size) as the size hint of the dynamic batch dimension instead of the export example's 64.
    Only the hint changes; the generated code stays valid for every batch size."""

    def __call__(self, graph):
        for n in graph.nodes:
            if n.op != "placeholder":
                continue
            v = n.meta.get("val")
            if isinstance(v, torch.Tensor) and v.dim() > 0 and isinstance(v.shape[0], torch.SymInt):
                expr = v.shape[0].node.expr
                if isinstance(expr, sympy.Symbol):
                    env = v.shape[0].node.shape_env
                    if expr in env.var_to_val:
                        env.var_to_val[expr] = sympy.Integer(HINT_BATCH)
                return

    def uuid(self):
        return f"batch_hint_{HINT_BATCH}"


def inductor_configs() -> dict:
    return {
        "post_grad_custom_post_pass": _BatchHintPass(),
        "max_autotune": True,                       # Triton GEMM templates (tuned at the 4096 hint)
        "max_epilogue_benchmarked_choices": 4,
        "coordinate_descent_tuning": True,          # thorough CD: better / more stable configs
        "coordinate_descent_check_all_directions": True,
        "coordinate_descent_search_radius": 2,
    }
