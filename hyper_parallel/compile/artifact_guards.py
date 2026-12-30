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
"""Conservative compatibility keys for static CPU joint graphs."""

from __future__ import annotations

import dis
import hashlib
import json
import marshal
import os
from pathlib import Path
import platform
import types
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.utils._pytree import tree_flatten

from .pass_config import PassConfig
from .tracer.dynamic_shapes import has_dynamic_marks
from .tracer.graph_tracer import _reject_state_aliases, extract_module_state

MAX_SLOTS = 256
MAX_DIM = 1 << 20
MAX_RANK = 8
MAX_TENSOR_BYTES = 256 << 20
_MAX_INPUT_DEPTH = 32
_MAX_INPUT_VISITS = 1024

# A global torch reference alone does not identify the behavior of e.g.
# torch.initial_seed(). Only allow direct calls to known tensor functions.
_TORCH_FUNCTIONS = frozenset("""
    add addmm bmm clone div dot flatten linear matmul mean mm mse_loss mul mv neg pow
    relu reshape sigmoid square sub sum t tanh transpose zeros_like ones_like
""".split())

# A user attribute such as loss_hooks can itself select a forward branch.
_HOOK_REGISTRIES = frozenset({
    "_backward_pre_hooks", "_backward_hooks", "_forward_hooks", "_forward_hooks_with_kwargs",
    "_forward_hooks_always_called", "_forward_pre_hooks", "_forward_pre_hooks_with_kwargs",
    "_state_dict_hooks", "_state_dict_pre_hooks", "_load_state_dict_pre_hooks", "_load_state_dict_post_hooks",
})


def encode_json(value: Any) -> bytes:
    """Encode Unicode scalar values without folding two surrogate code points into one character.

    Args:
        value: Compatibility information or graph data.

    Returns:
        Compact UTF-8 JSON suitable for checksums and storage.
    """
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("Graph artifacts do not support surrogate code points") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(encode_json(value)).hexdigest()


def environment() -> dict[str, str]:
    """Identify the actual compiler source tree, including unversioned local edits."""
    root = Path(__file__).parent
    sources = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        if "examples" not in path.relative_to(root).parts:
            sources.update(path.relative_to(root).as_posix().encode())
            sources.update(path.read_bytes())
    return {
        "compiler": sources.hexdigest(),
        "python": platform.python_implementation() + platform.python_version(),
        "torch": str(torch.__version__),
        "hardware": _digest([platform.system(), platform.release(), platform.machine(),
                             platform.processor(), torch.backends.cpu.get_cpu_capability()]),
    }


def _plain_type(value, *allowed):
    """Reject subclasses whose dispatch or iteration could change traced semantics."""
    return type(value) in allowed


def _string_dict(value):
    return _plain_type(value, dict) and all(_plain_type(key, str) for key in value)


def _literal(value, seen):
    """Encode plain static values and their sharing by first occurrence, never by address."""
    if value is None or _plain_type(value, bool):
        return value
    identity = id(value)
    if type(value) in (str, int, float):
        # A code constant can reserve an index before the first static value is encoded.
        return [type(value).__name__, seen.setdefault(identity, len(seen)), value]
    if identity in seen:
        if seen[identity] is None:
            raise ValueError("Cyclic static value in graph artifact")
        return ["ref", seen[identity]]
    index = len(seen)
    seen[identity] = None
    if isinstance(value, (torch.dtype, torch.device)):
        items = str(value)
    elif _plain_type(value, dict):
        if not all(_plain_type(key, str) for key in value):
            raise ValueError("Static graph dictionaries require string keys")
        items = [[_literal(key, seen), _literal(item, seen)] for key, item in value.items()]
    elif type(value) in (list, tuple):
        items = [_literal(item, seen) for item in value]
    else:
        raise ValueError(f"Unsupported static value in graph artifact: {type(value).__name__}")
    seen[identity] = index
    return [type(value).__name__, index, items]


def _torch_reference(module, instructions, start):
    for instruction in instructions[start:]:
        if instruction.opname not in ("LOAD_ATTR", "LOAD_METHOD"):
            break
        name = instruction.argval
        if name in _TORCH_FUNCTIONS:
            return [module.__name__, name]
        if module is torch and name == "nn":
            module = nn
        elif module is nn and name == "functional":
            module = nn.functional
        else:
            break
    raise ValueError("Unsupported Torch dependency in graph function")


def _constant_alias(value, seen):
    """Link constant slots to the same identity table as model attributes and defaults."""
    if type(value) not in (str, int, float, tuple):
        return None
    index = seen.setdefault(id(value), len(seen))
    if _plain_type(value, tuple):
        return index, tuple(_constant_alias(item, seen) for item in value)
    return index


def _code_key(code, instructions, seen):
    """Normalize only order-independent string membership tests in Python bytecode."""
    if any(isinstance(item, types.CodeType) for item in code.co_consts):
        raise ValueError("Nested code in graph functions is unsupported")
    # CPython 3.10 marshals a constant frozenset in hash-seed-dependent order.
    # Keep its constant slot and type distinct from an ordinary tuple or None.
    memberships = {}
    for index, instruction in enumerate(instructions):
        values = instruction.argval
        if not _plain_type(values, frozenset):
            continue
        if (instruction.opname != "LOAD_CONST" or index + 1 == len(instructions)
                or instructions[index + 1].opname != "CONTAINS_OP" or not all(_plain_type(v, str) for v in values)):
            raise ValueError("Graph artifacts only support constant sets for string membership tests")
        memberships[instruction.arg] = sorted(values)
    aliases = tuple(_constant_alias(item, seen) for item in code.co_consts)
    if memberships:
        constants = tuple(None if i in memberships else item for i, item in enumerate(code.co_consts))
        code = code.replace(co_consts=constants)
    # Marshal v2 records values. The explicit ordinals also guard identity across functions.
    return hashlib.sha256(marshal.dumps((code, memberships, aliases), 2)).hexdigest()


def _check_attribute(name):
    # These also expose unordered sets without BUILD_SET. A new interpreter
    # may execute a different branch even when the names match exactly.
    if name in ("keys", "items"):
        raise ValueError(f"Graph artifacts do not support dictionary view access: .{name}")
    if name == "_non_persistent_buffers_set":
        raise ValueError("Graph artifacts do not support reading the non-persistent buffer name set")


def _function_globals(fn, seen, stack, instructions):
    bound = {}
    for index, instruction in enumerate(instructions):
        if instruction.opname in ("BUILD_SET", "SET_ADD", "SET_UPDATE"):
            raise ValueError("Graph artifacts do not support runtime set construction")
        if instruction.opname in ("LOAD_METHOD", "LOAD_ATTR"):
            _check_attribute(instruction.argval)
        if instruction.opname in ("IMPORT_NAME", "STORE_GLOBAL", "STORE_DEREF", "STORE_ATTR"):
            raise ValueError("Local imports and side effects in graph functions are unsupported")
        if instruction.opname != "LOAD_GLOBAL":
            continue
        name = instruction.argval
        if name not in fn.__globals__:
            if name not in {"abs", "bool", "enumerate", "float", "int", "len", "max", "min", "range", "sum", "zip"}:
                raise ValueError(f"Unsupported builtin in graph function: {name}")
            continue
        value = fn.__globals__[name]
        if isinstance(value, types.ModuleType) and value in (torch, nn, nn.functional):
            bound[name] = _torch_reference(value, instructions, index + 1)
        elif name in bound:
            # Retain the first definition instead of overwriting it with an alias.
            continue
        elif isinstance(value, types.FunctionType):
            bound[name] = ["function", _function_key(value, seen, (*stack, fn))]
        else:
            bound[name] = _literal(value, seen)
    return bound


def _function_key(fn, seen, stack=()):
    """Hash Python code and its bound dependencies. Never unmarshal artifact bytes."""
    if not isinstance(fn, types.FunctionType) or fn in stack:
        raise ValueError("Graph artifacts require non-recursive Python functions")
    instructions = list(dis.get_instructions(fn))
    bound = _function_globals(fn, seen, stack, instructions)
    return _digest([fn.__module__, fn.__qualname__, _code_key(fn.__code__, instructions, seen),
                    _literal(fn.__defaults__, seen), _literal(fn.__kwdefaults__, seen),
                    _literal(vars(fn), seen),
                    [_literal(cell.cell_contents, seen) for cell in fn.__closure__ or ()], bound])


def _class_key(cls, seen):
    result = []
    for position, base in enumerate(cls.__mro__):
        # A mixin can follow nn.Module. Its position also determines which member wins.
        if base is nn.Module or base is object:
            continue
        key = [position, base.__module__, base.__qualname__]
        if base.__module__.startswith("torch.nn.") and issubclass(base, nn.Module):
            # Stock modules are versioned with Torch. Also guard the actual forward.
            result.append([key, _function_key(base.forward, seen)])
            continue
        members = {}
        for name, member in vars(base).items():
            if name in {"__call__", "__getattr__", "__getattribute__", "_call_impl", "_wrapped_call_impl"}:
                raise ValueError(f"Unsupported custom module dispatch: {name}")
            if name in {"__init__", "__annotations__", "__dict__", "__module__", "__doc__", "__weakref__"}:
                continue
            if isinstance(member, types.FunctionType):
                members[name] = ["function", _function_key(member, seen)]
            else:
                members[name] = _literal(member, seen)
        result.append([key, members])
    return result


def _module_key(model, seen):
    registry = nn.modules.module
    if any(getattr(registry, name, {}) for name in (
        "_global_forward_hooks", "_global_forward_pre_hooks", "_global_backward_hooks", "_global_backward_pre_hooks"
    )):
        raise ValueError("Global module hooks are unsupported for graph artifacts")
    modules = []
    classes = {}
    owners = {}
    for name, module in model.named_modules(remove_duplicate=False):
        cls = type(module)
        if cls not in classes:
            classes[cls] = _class_key(cls, seen)
        attrs = {}
        for key, value in vars(module).items():
            if key in ("_parameters", "_buffers", "_modules"):
                attrs[key] = [(item, obj is None) for item, obj in value.items()]
            elif key == "_non_persistent_buffers_set":
                attrs[key] = sorted(value)
            elif key in _HOOK_REGISTRIES:
                if not isinstance(value, dict) or value:
                    raise ValueError(f"Unsupported module hooks: {name}.{key}")
            else:
                attrs[key] = _literal(value, seen)
        modules.append([name, owners.setdefault(id(module), name), classes[cls], attrs])
    return modules


def _tensor_key(tensor, objects, storages):
    if (type(tensor) not in (torch.Tensor, nn.Parameter)
            or tensor.device.type != "cpu" or tensor.layout != torch.strided):
        raise ValueError("Graph artifacts require plain strided CPU tensors")
    # Joint replay writes gradients directly and cannot run autograd's tensor hooks.
    if tensor._backward_hooks or tensor._post_accumulate_grad_hooks:
        raise ValueError("Graph artifacts do not support tensor gradient hooks or post-accumulate hooks")
    if (has_dynamic_marks([tensor]) or getattr(tensor, "_dynamo_weak_dynamic_indices", None)
            or getattr(tensor, "_dynamo_dynamic_range", None)):
        raise ValueError("Graph artifacts reject dynamic input marks")
    if tensor.is_quantized or tensor.is_nested or tensor.is_conj() or tensor.is_neg() or tensor.is_inference():
        raise ValueError("Unsupported graph artifact tensor flags")
    return [
        type(tensor).__name__, str(tensor.dtype), str(tensor.device), str(tensor.layout),
        tuple(tensor.shape), tensor.stride(), tensor.storage_offset(), tensor.requires_grad, tensor.is_leaf,
        objects.setdefault(id(tensor), len(objects)), storages.setdefault(tensor.untyped_storage(), len(storages)),
    ]


def tensor_bytes(value: torch.Tensor) -> int:
    """Bound individual tensor dimensions and charge views at their logical size.

    Args:
        value: Input, state or intermediate tensor.

    Returns:
        Logical size in bytes across all elements.
    """
    if not isinstance(value, torch.Tensor) or value.ndim > MAX_RANK or any(d > MAX_DIM for d in value.shape):
        raise ValueError("Graph artifact tensor rank or dimension limit exceeded")
    return value.numel() * value.element_size()


def _check_input_limits(state, inputs):
    """Bound expanded work before flattening and collect the input container identities."""
    visits = slots = size = 0
    active, containers = set(), set()

    def _charge(leaf):
        nonlocal slots, size
        slots += 1
        if slots > MAX_SLOTS:
            raise ValueError("Graph artifact input count limit exceeded (including model state)")
        if isinstance(leaf, torch.Tensor):
            if leaf.is_nested:
                raise ValueError("Graph artifacts do not support nested tensors")
            size += tensor_bytes(leaf)
            if size > MAX_TENSOR_BYTES:
                raise ValueError("Graph artifact input size limit exceeded (including model state)")

    def _visit(value):
        nonlocal visits
        visits += 1
        if visits > _MAX_INPUT_VISITS:
            raise ValueError("Graph artifact input visit limit exceeded")
        if type(value) not in (dict, list, tuple):
            _charge(value)
            return
        if id(value) in active:
            raise ValueError("Cyclic graph artifact input")
        if len(active) >= _MAX_INPUT_DEPTH:
            raise ValueError("Graph artifact input depth limit exceeded")
        # Repeated subtrees expand once per occurrence, even if they have no leaves.
        active.add(id(value))
        containers.add(id(value))
        for child in value.values() if _plain_type(value, dict) else value:
            _visit(child)
        active.remove(id(value))

    for tensor in state.values():
        _charge(tensor)
    _visit(inputs)
    return containers


def _input_key(inputs, seen):
    objects, storages = {}, {}

    def _visit(value):
        if _string_dict(value):
            index = objects.setdefault(id(value), len(objects))
            return ["dict", index, [[_literal(key, seen), _visit(item)] for key, item in value.items()]]
        if _plain_type(value, tuple, list):
            index = objects.setdefault(id(value), len(objects))
            return [type(value).__name__, index, [_visit(item) for item in value]]
        if isinstance(value, torch.Tensor):
            return _tensor_key(value, objects, storages)
        if type(value) not in (str, int, bool, float, type(None)):
            raise ValueError("Graph artifact inputs must be plain pytrees of tensors and primitives")
        return _literal(value, seen)

    return _visit(inputs)


def _state_key(model):
    objects, storages = {}, {}
    parameters = model.named_parameters(remove_duplicate=False)
    buffers = model.named_buffers(remove_duplicate=False)
    return [[kind, name, _tensor_key(value, objects, storages)]
            for kind, entries in (("parameter", parameters), ("buffer", buffers)) for name, value in entries]


def _check_pass_config(config):
    degrees = (config.fsdp_degree, config.dp_replicate_degree, config.pp_degree)
    if (not _plain_type(config, PassConfig) or config.pp_enabled or config.fsdp_bucketing or config.dp_mode != "fsdp"
            or any(size not in (None, 1) for size in degrees)):
        raise ValueError("Graph artifacts do not support parallel execution")
    if config.inductor_mode != "off" or config.aclgraph_mode != "off" or config.ac_mode != "off":
        raise ValueError("Graph artifacts require the plain FX backend without activation checkpointing")


def signature(
    model: nn.Module, train_fn: Any, inputs: dict, config: PassConfig, device: torch.device,
) -> dict[str, str]:
    """Return guards independent of weight values, storage addresses and batch data.

    Args:
        model: Model with the execution structure to match.
        train_fn: Python training function captured in the joint graph.
        inputs: Static example batch.
        config: Effective graph passes.
        device: Configured execution device.

    Returns:
        Compatibility fingerprints grouped by mismatch reason.
    """
    if not _plain_type(inputs, dict):
        raise ValueError("Graph artifact inputs must be a keyword dictionary")
    if dist.is_initialized() or os.environ.get("WORLD_SIZE", "1") != "1":
        raise ValueError("Graph artifacts do not support distributed execution")
    if torch.device(device).type != "cpu" or torch.get_default_device().type != "cpu":
        raise ValueError("Graph artifacts require CPU execution")
    if not torch.is_grad_enabled() or torch.is_autocast_enabled("cpu") or torch.is_inference_mode_enabled():
        raise ValueError("Graph artifacts require normal grad mode without autocast")
    _check_pass_config(config)
    state = extract_module_state(model)
    containers = _check_input_limits(state, inputs)
    # Static objects can be shared across inputs, modules, attributes and callables.
    seen = {}
    input_key = _digest(_input_key(inputs, seen))
    _reject_state_aliases(state, tree_flatten(inputs)[0])
    key = {
        "config": _digest([_literal(vars(config), {}), str(device), str(torch.get_default_dtype()),
                           torch.get_float32_matmul_precision(), torch.are_deterministic_algorithms_enabled()]),
        "inputs": input_key,
        "state": _digest(_state_key(model)),
        "model": _digest(_module_key(model, seen)),
        "train_fn": _function_key(train_fn, seen),
    }
    # Tracing rebuilds the input tree separately from module attributes and function dependencies.
    if not containers.isdisjoint(seen):
        raise ValueError("Graph artifact input container is shared with model or function static state")
    return key
