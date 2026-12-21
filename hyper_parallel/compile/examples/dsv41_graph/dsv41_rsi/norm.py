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
"""Recreate the EP8 eager reduction order using model metadata alone."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import torch
import torch.distributed as dist

import hyper_parallel.core.utils.clip_grad as cg


def signature(groups: Iterable) -> tuple:
    """Describe the current layout without retaining step-dependent gradients."""
    return tuple(tuple(g) for g in groups if len(g) > 1)


def cache_layouts() -> dict:
    """Reuse only explicit shard metadata. Never retain live gradient tensors."""
    original = cg._get_param_mesh_info
    counts = {"hits": 0, "misses": 0}
    cache = {}

    def lookup(param, parameter_layout=None):
        # A DTensor gradient can supply its own placement. Always let HP
        # validate it. GraphCompiler replaces layout objects after a rebind.
        if parameter_layout is None or cg._is_dtensor(param) or cg._is_dtensor(cg._get_grad_obj(param)):
            return original(param, parameter_layout)
        entry = cache.get(param)
        if entry is not None and entry[0] is parameter_layout:
            counts["hits"] += 1
            return entry[1]
        result = original(param, parameter_layout)
        counts["misses"] += 1
        cache[param] = (parameter_layout, result)
        return result

    cg._get_param_mesh_info = lookup
    return counts


def install(trainer: Any, request: dict, aligned: bool) -> None:
    """Install the selected overrides in this dedicated training process."""
    rank = dist.get_rank()
    check = request["phase"] in ("dynamic", "check")
    original = cg._total_norm_fsdp2_aligned
    compiled = None
    order = None

    def total(grad_groups, norm_type, mesh_cache, device, norm_grads, key_per_grad):
        nonlocal compiled, order
        if order is None:
            by_key, pgs, keys = cg._reduction_signature(grad_groups, mesh_cache)
            names = [n for n, p in trainer.base.model.named_parameters() if cg._get_local_grad(p) is not None]
            if len(names) != len(key_per_grad):
                raise ValueError("norm input count differs from active gradient count")
            current = [(g, [n for n, k in zip(names, key_per_grad) if by_key[k] == g]) for g in keys]
            canonical = json.dumps(current, separators=(",", ":"))
            if check:
                Path(f"norm{rank}.json").write_text(canonical)
            target = canonical
            if aligned:
                # EP tensors use a singleton expert-DP axis followed by EP8.
                # Preserving the two independent sums matters at float32 precision.
                world = tuple(range(dist.get_world_size()))
                dense = [n for n in names if ".mlp.experts." not in n]
                experts = [n for n in names if ".mlp.experts." in n]
                if len(world) != 8 or len(experts) != 2 * len(trainer.experts):
                    raise ValueError("expected EP8 with two matrices per expert layer")
                target = json.dumps([((world,), dense), (((rank,), world), experts)], separators=(",", ":"))
            trainer.norm_layout = hashlib.sha256(target.encode()).hexdigest()
            order = list(key_per_grad)
            if aligned:
                source = {name: (i, signature(by_key[k])) for i, (name, k) in enumerate(zip(names, order))}
                compiled = []
                seen = set()
                for groups, members in json.loads(target):
                    sig = signature(groups)
                    nontrivial = next(
                        (
                            [group for group in pgs[k] if dist.get_world_size(group) > 1]
                            for k in keys
                            if signature(k) == sig
                        ),
                        None,
                    )
                    if nontrivial is None and sig:
                        raise ValueError("missing equivalent shard group")
                    indices = []
                    for name in members:
                        if name in seen:
                            raise ValueError("repeated norm input")
                        seen.add(name)
                        index, actual = source[name]
                        if actual != sig:
                            raise ValueError(f"sharding mismatch for {name}: {actual} vs {sig}")
                        indices.append((index, trainer.logical_shapes[name]))
                    compiled.append((nontrivial or [], indices))
                if any(all(trainer.logical_shapes[n]) for n in source.keys() - seen):
                    raise ValueError("valid gradient omitted by norm plan")
        if not aligned:
            return original(grad_groups, norm_type, mesh_cache, device, norm_grads, key_per_grad)
        if len(order) != len(key_per_grad) or order != list(key_per_grad):
            raise ValueError("norm gradient layout changed during replay")
        total_p = torch.zeros((), dtype=torch.float32, device=device)
        for groups, indices in compiled:
            values = [norm_grads[i] if all(shape) else norm_grads[i].narrow(0, 0, 0) for i, shape in indices]
            if values:
                norms = cg._per_tensor_norms(values, norm_type, device)
                local = torch.linalg.vector_norm(torch.stack(norms).float(), norm_type) ** norm_type
            else:
                local = torch.zeros((), dtype=torch.float32, device=device)
            for pg in groups:
                cg._all_reduce_maybe_offloaded(local, op=dist.ReduceOp.SUM, group=pg)
            total_p = total_p + local
        if check:
            native = original(grad_groups, norm_type, mesh_cache, device, norm_grads, key_per_grad)
            trainer.native_norm = float(native ** (1.0 / norm_type))
        return total_p

    cg._total_norm_fsdp2_aligned = total
