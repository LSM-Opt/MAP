"""Registry of graph rewrite passes applied to traced submodules of a real Hugging Face LLM.

``graph.py`` rewrites one built-in operator. This module holds named passes for the gated MLP
blocks of an actual causal LM (Qwen3, Qwen2, Llama and other models whose MLP has gate_proj,
up_proj, down_proj and act_fn). Each pass is a pure torch.fx rewrite that keeps the mathematical
function unchanged; the caller has to prove that with a numerical comparison.

Adding a pass: write ``def my_pass(graph_module, torch) -> int`` that returns how many rewrites it
made, and decorate it with ``@register("name", description=...)``. Spec validation reads the
names from ``PASSES``, so no other list needs editing.

Torch is passed in by the caller, so importing this module does not import torch.
"""

import operator

PASSES = {}


def register(name, *, description):
    def wrap(function):
        if name in PASSES:
            raise ValueError(f"duplicate pass name: {name}")
        PASSES[name] = {"function": function, "description": description}
        return function
    return wrap


def _is_silu_module(module, torch):
    # transformers uses its own SiLUActivation class in some releases and torch.nn.SiLU in others.
    return isinstance(module, torch.nn.SiLU) or type(module).__name__ == "SiLUActivation"


@register("decompose-silu", description="silu(x) -> x * sigmoid(x); NPU primitive form of the gate activation")
def decompose_silu(graph_module, torch):
    graph = graph_module.graph
    modules = dict(graph_module.named_modules())
    count = 0
    for node in list(graph.nodes):
        functional = node.op == "call_function" and node.target is torch.nn.functional.silu
        module = node.op == "call_module" and _is_silu_module(modules.get(node.target), torch)
        if not (functional or module):
            continue
        if (functional and node.kwargs.get("inplace", node.args[1] if len(node.args) > 1 else False)
                or module and getattr(modules[node.target], "inplace", False)):
            raise ValueError("decompose-silu does not support in-place SiLU")
        value = node.args[0] if node.args else node.kwargs["input"]
        with graph.inserting_before(node):
            # Match the FP32 intermediate used by the CPU BF16 SiLU kernel.
            # Rounding sigmoid to BF16 before multiplication changes the function.
            bf16 = {p.dtype for p in graph_module.parameters()} == {torch.bfloat16}
            operand = graph.call_method("float", args=(value,)) if bf16 else value
            sigmoid = graph.call_function(torch.sigmoid, args=(operand,))
            product = graph.call_function(torch.mul, args=(operand, sigmoid))
            if bf16:
                product = graph.call_method("type_as", args=(product, value))
        node.replace_all_uses_with(product)
        graph.erase_node(node)
        count += 1
    if count:
        graph.lint()
        graph_module.recompile()
    return count


@register("fuse-gate-up", description="gate_proj(x), up_proj(x) -> one merged GEMM split in two (vLLM MergedColumnParallelLinear form)")
def fuse_gate_up(graph_module, torch):
    """Merges the two projections that read the same input into a single Linear.

    One GEMM with twice the output width replaces two GEMMs over the same activation. This is the
    layout vLLM itself uses for the gated MLP, so the rewritten graph is closer to what an
    accelerator kernel library expects than the Hugging Face layout is.
    """
    graph = graph_module.graph
    modules = dict(graph_module.named_modules())
    users = {}
    projections = {"gate_proj", "up_proj"}
    calls = [node for node in graph.nodes if node.op == "call_module" and node.target in projections]
    if len(calls) != 2 or {node.target for node in calls} != projections:
        raise ValueError("fuse-gate-up requires one call to each projection")
    if "gate_up_proj" in modules or any(
        node.op == "get_attr" and str(node.target).split(".")[0] in projections for node in graph.nodes
    ):
        raise ValueError("fuse-gate-up requires private, independently used projection weights")
    for node in graph.nodes:
        if node.op == "call_module" and node.target in ("gate_proj", "up_proj") and len(node.args) == 1 and not node.kwargs:
            users.setdefault(node.args[0], {})[node.target] = node
    count = 0
    for source, pair in users.items():
        if set(pair) != {"gate_proj", "up_proj"}:
            continue
        gate, up = modules["gate_proj"], modules["up_proj"]
        if not (isinstance(gate, torch.nn.Linear) and isinstance(up, torch.nn.Linear)):
            continue
        if gate.in_features != up.in_features or (gate.bias is None) != (up.bias is None) \
                or gate.weight.dtype != up.weight.dtype or gate.weight.device != up.weight.device:
            continue
        fused = torch.nn.Linear(gate.in_features, gate.out_features + up.out_features,
                                bias=gate.bias is not None, dtype=gate.weight.dtype, device=gate.weight.device)
        with torch.no_grad():
            fused.weight.copy_(torch.cat([gate.weight, up.weight], dim=0))
            if gate.bias is not None:
                fused.bias.copy_(torch.cat([gate.bias, up.bias], dim=0))
        graph_module.add_submodule("gate_up_proj", fused)
        first = min(pair.values(), key=lambda node: list(graph.nodes).index(node))
        with graph.inserting_before(first):
            merged = graph.call_module("gate_up_proj", args=(source,))
            parts = graph.call_function(torch.split, args=(merged, [gate.out_features, up.out_features]), kwargs={"dim": -1})
            gate_out = graph.call_function(operator.getitem, args=(parts, 0))
            up_out = graph.call_function(operator.getitem, args=(parts, 1))
        pair["gate_proj"].replace_all_uses_with(gate_out)
        pair["up_proj"].replace_all_uses_with(up_out)
        graph.erase_node(pair["gate_proj"])
        graph.erase_node(pair["up_proj"])
        graph_module.delete_submodule("gate_proj")
        graph_module.delete_submodule("up_proj")
        count += 1
    if count:
        graph.lint()
        graph_module.recompile()
    return count


def apply_passes(graph_module, names, torch):
    counts = {}
    for name in names:
        if name not in PASSES:
            raise ValueError(f"unknown pass: {name}")
        counts[name] = PASSES[name]["function"](graph_module, torch)
    return counts


def describe():
    return {name: entry["description"] for name, entry in PASSES.items()}
