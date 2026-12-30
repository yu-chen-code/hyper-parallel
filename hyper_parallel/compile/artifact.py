# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Bounded local storage for the post-pass static joint FX graph."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import tempfile

import torch
from torch import fx, nn
from torch.utils._pytree import tree_flatten

from .artifact_guards import MAX_DIM, MAX_RANK, MAX_SLOTS, MAX_TENSOR_BYTES, encode_json, environment, tensor_bytes
from .tracer.dynamic_shapes import InputGuards
from .tracer.graph_tracer import (
    JointGraph,
    _container_aliases,
    _input_meta,
    extract_module_state,
    logical_parameter_shapes,
)

_FORMAT = "hyper-parallel-joint-fx-v1"
_MAX_BYTES = 1 << 20
_MAX_CALLS = 2048

# Only functional, single-tensor ATen overloads. No file-supplied names are
# resolved via imports or getattr. In particular, exclude out= and in-place ops.
_OPERATORS = """
    alias.default detach.default t.default transpose.int view.default expand.default clone.default
    mm.default bmm.default addmm.default mv.default dot.default
    add.Tensor add.Scalar sub.Tensor sub.Scalar mul.Tensor mul.Scalar div.Tensor div.Scalar
    neg.default pow.Tensor_Scalar sum.default sum.dim_IntList mean.default mean.dim
    ones_like.default zeros_like.default relu.default threshold_backward.default
    sigmoid.default sigmoid_backward.default tanh.default tanh_backward.default
    mse_loss.default mse_loss_backward.default
""".split()
_CONSTANTS = {
    str(item): item for item in (torch.preserve_format, torch.contiguous_format, torch.float32, torch.float64)
}


@dataclass(frozen=True)
class LoadResult:
    """Outcome of an explicit load attempt. A miss leaves the compiler fresh."""

    hit: bool
    reason: str

    def __bool__(self) -> bool:
        """Return whether a compatible graph was loaded."""
        return self.hit


def _check(condition, message):
    if not condition:
        raise ValueError(f"Invalid graph artifact: {message}")


def _operator(name):
    _check(name in _OPERATORS, f"unsupported operator {name!r}")
    op, overload = name.split(".")
    return getattr(getattr(torch.ops.aten, op), overload)


def _encode(value, index):
    if isinstance(value, fx.Node):
        return {"ref": index[value]}
    if isinstance(value, (tuple, list)):
        return list(value)
    if type(value) in (int, float, bool, type(None)):
        return value
    if isinstance(value, (torch.memory_format, torch.dtype)) and str(value) in _CONSTANTS:
        return {"constant": str(value)}
    raise ValueError(f"Unsupported graph artifact argument: {type(value).__name__}")


def _program(joint, slots):
    index, calls = {}, []
    for node in joint.graph_module.graph.nodes:
        if node.op == "output":
            _check(len(index) == slots + len(calls), "placeholder count")
            _check(isinstance(node.args[0], (list, tuple)), "output type")
            _check(all(isinstance(item, fx.Node) for item in node.args[0]), "non-tensor output")
            return calls, [index[item] for item in node.args[0]]
        if node.op == "placeholder":
            _check(not calls, "misplaced placeholder")
        else:
            _check(node.op == "call_function", f"unsupported FX node {node.op}")
            name = str(node.target).removeprefix("aten.")
            _check(node.target is _operator(name), "operator identity")
            calls.append([name, [_encode(arg, index) for arg in node.args],
                          {key: _encode(arg, index) for key, arg in node.kwargs.items()}])
        index[node] = len(index)
    raise ValueError("Missing graph output")


def _integer(value):
    """JSON booleans must not be accepted as indices or tensor dimensions."""
    return isinstance(value, int) and not isinstance(value, bool)


def _reference(index, values):
    _check(_integer(index) and 0 <= index < len(values), "invalid node reference")
    return values[index]


def _decode(value, values):
    if isinstance(value, dict):
        if value.keys() == {"ref"}:
            return _reference(value["ref"], values)
        _check(value.keys() == {"constant"} and value["constant"] in _CONSTANTS, "unknown constant")
        return _CONSTANTS[value["constant"]]
    if isinstance(value, list):
        _check(len(value) <= MAX_RANK and all(_integer(dim) and abs(dim) <= MAX_DIM for dim in value),
               "dimension limit")
        return value
    _check(value is None or isinstance(value, bool) or (isinstance(value, float) and math.isfinite(value))
           or (_integer(value) and abs(value) <= MAX_TENSOR_BYTES), "invalid scalar")
    return value


def _meta(value):
    if isinstance(value, torch.Tensor):
        return torch.empty_strided(value.shape, value.stride(), device="meta", dtype=value.dtype)
    return value


def _decode_call(call, meta, nodes):
    _check(isinstance(call, list) and len(call) == 3, "operator record")
    name, args, kwargs = call
    op = _operator(name)
    _check(isinstance(args, list) and 1 <= len(args) <= 8
           and isinstance(kwargs, dict) and len(kwargs) <= 8,
           "argument count")
    _check(kwargs.keys() <= {"alpha", "beta", "dtype", "memory_format", "pin_memory", "keepdim", "implicit"}
           and kwargs.get("pin_memory", False) is False, "unsupported keyword")
    _check(isinstance(args[0], dict) and "ref" in args[0], "missing tensor operand")

    def _arguments(values):
        return tuple(_decode(arg, values) for arg in args), {key: _decode(v, values) for key, v in kwargs.items()}

    operands, options = _arguments(meta)
    _check(isinstance(operands[0], torch.Tensor), "invalid first operand")
    result = op(*operands, **options)
    return result, op, _arguments(nodes)


def _restore_graph(data, flat, parameters):
    """Check real input sizes and infer intermediate sizes without allocating their storage."""
    calls = data["calls"]
    _check(isinstance(calls, list) and 0 < len(calls) <= _MAX_CALLS, "operator count limit")
    _check(len(flat) <= MAX_SLOTS, "input count limit")
    size = sum(tensor_bytes(t) for t in flat if isinstance(t, torch.Tensor))
    _check(size <= MAX_TENSOR_BYTES, "input size limit")
    graph = fx.Graph()
    nodes = [graph.placeholder(f"arg{index}") for index in range(len(flat))]
    meta = [_meta(value) for value in flat]
    for call in calls:
        result, op, (args, kwargs) = _decode_call(call, meta, nodes)
        size += tensor_bytes(result)
        _check(size <= MAX_TENSOR_BYTES, "intermediate size limit")
        meta.append(result)
        nodes.append(graph.call_function(op, args, kwargs))

    _set_outputs(graph, data, nodes, meta, parameters)
    graph.lint()
    return graph


def _set_outputs(graph, data, nodes, meta, parameters):
    outputs = data["outputs"]
    _check(isinstance(outputs, list) and len(outputs) == 1 + len(parameters) + len(data["loss_keys"]), "output count")
    tensors = [_reference(index, meta) for index in outputs]
    _check(all(isinstance(v, torch.Tensor) for v in tensors) and tensors[0].numel() == 1, "loss output")
    for index, (name, param) in enumerate(parameters.items(), 1):
        grad = tensors[index]
        _check(grad.shape == param.shape and grad.dtype == param.dtype, "gradient shape or dtype")
        if name in data["unused"]:
            node = nodes[outputs[index]]
            _check(node.target is torch.ops.aten.zeros_like.default
                   and node.args[0] is nodes[data["state"].index(name)], "unused gradient slot")
    graph.output([nodes[index] for index in outputs])


def _names(values):
    _check(isinstance(values, list) and len(values) <= MAX_SLOTS
           and all(isinstance(v, str) and 0 < len(v) <= 512 for v in values)
           and len(values) == len(set(values)), "invalid names")
    # An escaped lone surrogate is legal to Python's JSON decoder but invalid in UTF-8.
    encode_json(values)


def _restore(data, model, inputs):
    state = extract_module_state(model)
    named = dict(model.named_parameters())
    params = {name: p for name, p in named.items() if p.requires_grad}
    for field in ("state", "parameters", "loss_keys", "unused"):
        _names(data[field])
    _check(data["state"] == list(state) and data["parameters"] == list(params), "state or parameter order")
    _check(set(data["unused"]) < params.keys(), "unused parameter names")
    flat, spec = tree_flatten(inputs)
    graph = _restore_graph(data, [*state.values(), *flat], params)
    module = fx.GraphModule({}, graph)
    module.state_fqns = list(state)
    module.state_is_param = [name in named for name in state]
    module.num_state_inputs = len(state)
    module.user_inputs_spec = spec
    module.user_container_aliases = _container_aliases(inputs)
    module.loss_dict_keys = data["loss_keys"]
    # Example tensors are only used by passes, which never run after restore.
    return JointGraph(
        graph_module=module, inputs=[_input_meta(v) for v in inputs.values()], outputs=[],
        param_names=list(params), param_shapes=logical_parameter_shapes(model),
        num_layers=len(model.layers) if hasattr(model, "layers") else 0,
        state_fqns=list(state), example_inputs=(), unused_params=set(data["unused"]),
        input_guards=InputGuards(flat, (), None),
    )


def _write(path, content):
    _check(len(content) <= _MAX_BYTES, "file size limit")
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ValueError("Graph artifact destination must be a regular file")
    stream = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def save(path: Path, joint: JointGraph, model: nn.Module, inputs: dict, signature: dict) -> None:
    """Validate a complete replay program before atomically replacing the destination.

    Args:
        path: Trusted local destination.
        joint: Compiled joint forward and backward graph.
        model: Live model providing parameter and buffer metadata.
        inputs: Static example input batch.
        signature: Compatibility keys checked by the compiler.
    """
    slots = len(joint.state_fqns) + len(tree_flatten(inputs)[0])
    calls, outputs = _program(joint, slots)
    data = {
        "format": _FORMAT, "environment": environment(), "signature": signature,
        "state": joint.state_fqns, "parameters": joint.param_names,
        "unused": sorted(joint.unused_params), "loss_keys": joint.graph_module.loss_dict_keys,
        "calls": calls, "outputs": outputs,
    }
    _restore(data, model, inputs)
    body = encode_json(data)
    _write(path, hashlib.sha256(body).hexdigest().encode() + b"\n" + body)


def _unique_fields(pairs):
    result = dict(pairs)
    _check(len(result) == len(pairs), "duplicate JSON fields")
    return result


def _read(path):
    _check(not path.is_symlink(), "symlink")
    info = path.stat()
    _check(stat.S_ISREG(info.st_mode), "expected a regular file")
    _check(65 < info.st_size <= _MAX_BYTES, "file size limit")
    with path.open("rb") as stream:
        content = stream.read(_MAX_BYTES + 1)
    _check(len(content) == info.st_size and content[64:65] == b"\n", "file length or header")
    body = content[65:]
    _check(hashlib.sha256(body).hexdigest().encode() == content[:64], "checksum mismatch")
    data = json.loads(body.decode("utf-8"), object_pairs_hook=_unique_fields)
    _check(isinstance(data, dict) and data.keys() == {
        "format", "environment", "signature", "state", "parameters", "unused", "loss_keys", "calls", "outputs",
    }, "missing or unexpected fields")
    _check(isinstance(data["format"], str) and data["format"], "invalid format")
    return data


def load(path: Path, model: nn.Module, inputs: dict, signature: dict) -> tuple[LoadResult, JointGraph | None]:
    """Read and validate an artifact without modifying the live compiler or model.

    Args:
        path: Trusted local artifact.
        model: Target model whose state will be bound at execution.
        inputs: Current input sample.
        signature: Expected compatibility keys.

    Returns:
        The compatibility result and a restored graph on a hit.
    """
    try:
        data = _read(path)
        if data["format"] != _FORMAT:
            return LoadResult(False, "format version mismatch"), None
        for group, expected in (("environment", environment()), ("signature", signature)):
            actual = data[group]
            _check(isinstance(actual, dict) and actual.keys() == expected.keys(), f"invalid {group} fields")
            for key, value in expected.items():
                _check(isinstance(actual[key], str) and actual[key], f"invalid {key}")
                if actual[key] != value:
                    return LoadResult(False, f"{key} mismatch"), None
        joint = _restore(data, model, inputs)
    except FileNotFoundError:
        return LoadResult(False, "missing artifact"), None
    except (ValueError, TypeError, RuntimeError, KeyError, IndexError, ArithmeticError) as exc:
        raise ValueError(f"Cannot restore graph artifact {path}: {exc}") from exc
    return LoadResult(True, "hit"), joint
