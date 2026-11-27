"""Graph optimization of the RankMixer dense part -- the ONLY file that is evaluated.

`python eval_graph_opt.py` (run by `fml-val`) does, in a fresh copy of this repository:

    ep = torch.export.load("/data/unirank/shared/dense_exported_program.pt2")   # baseline graph, fp32
    module = optimize(ep.module(), example_inputs)                                # <- this file
    ep_opt = torch.export.export(module, example_inputs,
                                 dynamic_shapes=<batch dimension of every input: 1..16384>)
    torch._inductor.aoti_compile_and_package(ep_opt, inductor_configs=inductor_configs())  # <- this file
    C++ online inference on real samples: accuracy check + end-to-end throughput at batch 4096

Interface
---------
optimize(gm, example_inputs) -> torch.nn.Module
    gm: torch.fx.GraphModule from `ExportedProgram.module()`: the dense part as an ATen-level FX
        graph (aten.linear, aten.einsum, aten.layer_norm, ...); the weights are attributes of gm
        (get_attr nodes). You may rewrite the graph, replace or add weights, change dtypes, or
        build and return an entirely new module, as long as it computes the same function
        within the accuracy constraint. Note that gm starts with aten._assert_tensor_metadata
        nodes that check the float32 inputs; feed it float32 or remove them.
    example_inputs: (user_context_emb, item_seq_emb, mask) on cuda:0, real samples, batch 64:
        user_context_emb float32 [batch, 496], item_seq_emb float32 [batch, 101, 96],
        mask float32 [batch, 100]. The inputs always arrive as float32 (the sparse part is fixed).
    The returned module must accept these three tensors for any batch size from 1 to 16384 and
    return ONE float32 tensor [batch, 6] (probabilities of is_click, is_follow, is_like,
    is_comment, is_forward, long_view). It must be a pure function of its inputs: no state that
    is updated or reused across calls (the evaluation rejects graphs that mutate buffers).

inductor_configs() -> dict
    Options for torch._inductor.aoti_compile_and_package (AOTInductor), e.g. {"max_autotune": True}.

More real inputs (4096 dev samples, same format, on CPU) are in
/data/unirank/shared/calibration_inputs.pt, e.g. for calibrating reduced-precision schemes.

Not allowed here: hand-written GPU kernels (Triton kernels, triton_op, CUDA/C++ extensions,
ctypes) -- the evaluation refuses files that contain them.
"""
import torch


def optimize(gm: torch.fx.GraphModule, example_inputs) -> torch.nn.Module:
    # Baseline: the unmodified graph.
    return gm


def inductor_configs() -> dict:
    # Baseline: AOTInductor defaults.
    return {}
