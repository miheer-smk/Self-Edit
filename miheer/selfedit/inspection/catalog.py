"""Read names and shapes only. No checkpoint loader, tensor views or edit permissions."""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import prod
from typing import Protocol


class ParameterMetadata(Protocol):
    @property
    def shape(self) -> Iterable[int]: ...

    @property
    def dtype(self) -> object: ...


@dataclass(frozen=True)
class Architecture:
    family: str
    layers: int
    hidden: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    experts: int
    top_k: int
    renormalize: bool


def _positive(n: int) -> int:
    if type(n) is not int or n <= 0:
        raise ValueError("expected a positive integer")
    return n


def identify(config: Mapping) -> Architecture:
    """Recognize structural families, never infer checkpoint identity from a path."""
    names = {"qwen2": "Qwen2ForCausalLM", "olmoe": "OlmoeForCausalLM",
             "qwen3_moe": "Qwen3MoeForCausalLM"}
    family = config.get("model_type")
    if type(family) is not str or family not in names:
        raise ValueError("unsupported model family")
    if "architectures" in config and config["architectures"] != [names[family]]:
        raise ValueError("model type and architecture disagree")

    def number(key):
        return _positive(config.get(key))

    layers, hidden = number("num_hidden_layers"), number("hidden_size")
    heads, kv = number("num_attention_heads"), number("num_key_value_heads")
    if kv > heads or heads % kv:
        raise ValueError("unsupported attention grouping")
    if family == "qwen3_moe":
        if (config.get("mlp_only_layers") != []
                or number("decoder_sparse_step") != 1):
            raise ValueError("mixed dense and sparse layers unsupported")
        head_dim = number("head_dim")
        width = number("moe_intermediate_size")
    else:
        head_dim = hidden // heads
        if (hidden % heads or ("head_dim" in config and number("head_dim") != head_dim)):
            raise ValueError("inconsistent head dimension")
        width = number("intermediate_size")
    experts = k = 0
    renorm = False
    if family == "qwen2":
        if any(key in config for key in ("num_experts", "num_experts_per_tok",
                                         "moe_intermediate_size", "num_local_experts")):
            raise ValueError("unexpected expert configuration")
    else:
        experts, k = number("num_experts"), number("num_experts_per_tok")
        renorm = config.get("norm_topk_prob")
        if k > experts or type(renorm) is not bool:
            raise ValueError("invalid routing configuration")
    return Architecture(family, layers, hidden, width, heads, kv, head_dim, experts, k, renorm)


_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}
_LAYER = re.compile(r"model\.layers\.(0|[1-9][0-9]*)\.(.+)")
_NAME = re.compile(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*")


@dataclass(frozen=True)
class Parameter:
    name: str
    shape: tuple[int, ...]
    dtype: str
    layer: int | None
    component: str
    expert_id: int | None = None

    @property
    def nbytes(self) -> int:
        return prod(self.shape) * _BYTES[self.dtype]


@dataclass(frozen=True)
class Projection:
    """Physical metadata plus half-open ranges. Contains no reference to a tensor."""
    parameter: Parameter
    axis_ranges: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Memory:
    listed_parameter_bytes: int
    mlp_and_router_bytes: int
    kv_cache_bytes: int
    router_logits_bytes: int


@dataclass(frozen=True)
class Catalog:
    architecture: Architecture
    layout: str
    parameters: tuple[Parameter, ...]

    def projection(self, layer: int, part: str, expert: int | None = None) -> Projection:
        a = self.architecture
        if (type(layer) is not int or not 0 <= layer < a.layers
                or part not in ("gate", "up", "down")):
            raise ValueError("invalid layer or MLP projection")
        if a.experts:
            if type(expert) is not int or not 0 <= expert < a.experts:
                raise ValueError("invalid expert")
        elif expert is not None:
            raise ValueError("dense layers have no experts")
        fused = self.layout == "fused"
        component = "gate_up" if fused and part != "down" else part
        p = next(p for p in self.parameters
                 if p.layer == layer and p.component == component
                 and p.expert_id == (None if fused else expert))
        ranges = [(0, n) for n in p.shape]
        if fused:
            ranges[0] = (expert, expert + 1)
            if part != "down":
                start = a.intermediate if part == "up" else 0
                ranges[1] = (start, start + a.intermediate)
        return Projection(p, tuple(ranges))

    def memory(self, *, batch: int, tokens: int, kv_element_bytes: int = 2) -> Memory:
        """Logical sums only. Cache assumes full history, logits assume FP32, all layers."""
        a = self.architecture
        positions = _positive(batch) * _positive(tokens) * a.layers
        return Memory(sum(p.nbytes for p in self.parameters),
                      sum(p.nbytes for p in self.parameters if p.component != "restricted"),
                      2 * positions * a.kv_heads * a.head_dim * _positive(kv_element_bytes),
                      positions * a.experts * 4)


def _required(a: Architecture, layout: str):
    """Build the exact allowed inventory of recognized MLP descriptors per layer."""
    h, i, e = a.hidden, a.intermediate, a.experts
    if e:
        yield "gate.weight", ((e, h), "router", None)
    if layout == "fused":
        yield "experts.gate_up_proj", ((e, 2 * i, h), "gate_up", None)
        yield "experts.down_proj", ((e, h, i), "down", None)
        return
    for expert in range(e) if e else (None,):
        prefix = f"experts.{expert}." if e else ""
        for part in ("gate", "up", "down"):
            shape = (h, i) if part == "down" else (i, h)
            yield f"{prefix}{part}_proj.weight", (shape, part, expert)


def describe(config: Mapping, named_parameters: Iterable[tuple[str, ParameterMetadata]],
             *, fused_order: tuple[str, str] | None = None) -> Catalog:
    """Require complete MLP coverage. Other parameters are opaque, restricted inventory."""
    a = identify(config)
    entries = {}
    fused = False
    for name, obj in named_parameters:
        if type(name) is not str or not _NAME.fullmatch(name) or name in entries:
            raise ValueError("invalid or duplicate parameter name")
        shape = tuple(_positive(n) for n in obj.shape)
        dtype = str(obj.dtype).removeprefix("torch.")
        if not shape or dtype not in _BYTES:
            raise ValueError("unsupported shape or dtype")
        layer, suffix = None, None
        match = _LAYER.fullmatch(name)
        if match:
            layer = int(match[1])
            if layer >= a.layers:
                raise ValueError("unknown layer")
            if match[2].startswith("mlp."):
                suffix = match[2][4:]
                fused |= suffix == "experts.gate_up_proj"
        elif name.startswith("model.layers."):
            raise ValueError("invalid layer path")
        if suffix is None and "mlp" in name.split("."):
            raise ValueError("unrecognized MLP path")
        entries[name] = (shape, dtype, layer, suffix)

    layout = ("fused" if fused else "separate") if a.experts else "dense"
    if fused_order != (("gate", "up") if layout == "fused" else None):
        raise ValueError("fused gate/up order requires explicit independent confirmation")
    # Check coverage before expanding expected expert names.
    per_layer = 3 if layout != "separate" else 1 + 3 * a.experts
    if sum(v[3] is not None for v in entries.values()) != a.layers * per_layer:
        raise ValueError("incomplete, mixed or unexpected MLP layout")
    required = dict(_required(a, layout))
    records = []
    for name, (shape, dtype, layer, suffix) in sorted(entries.items()):
        component, expert = "restricted", None
        if suffix is not None:
            if suffix not in required:
                raise ValueError("unknown projection, expert or router path")
            expected, component, expert = required[suffix]
            if expected != shape:
                raise ValueError(f"incompatible dimensions for {name}")
        records.append(Parameter(name, shape, dtype, layer, component, expert))
    return Catalog(a, layout, tuple(records))
