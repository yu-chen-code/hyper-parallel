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
"""Share immutable FSDP reads across the two halves of a VLM joint graph."""

from __future__ import annotations

import operator
import re
from collections import defaultdict

import torch
from torch import fx

from ..overlap.utils import is_barrier, is_view

PREFIX = re.compile(r"^model\.vision\.blocks\.(\d+)\.(.+)$")
GATHER = ("fsdp_all_gather", "fsdp_all_gather_backward")
RELEASE = ("fsdp_reshard_free", "fsdp_reshard_free_backward")
HEAD = "lm_head.weight"


def _read_only(wait: fx.Node) -> bool:
    """Reject aliases that escape the graph or reach a possible mutation."""
    pending = list(wait.users)
    seen = set()
    while pending:
        user = pending.pop()
        if user in seen:
            continue
        seen.add(user)
        if user.op == "output" or is_barrier(user):
            return False
        if is_view(user):
            pending.extend(user.users)
    return True


def _validate_reads(families, releases):
    """Require identical layer sets, group, shard tensors and read lifetimes before rewriting."""
    layers = sorted(next(iter(families.values())))
    if len(layers) < 2 or layers != list(range(len(layers))):
        return None
    launches = []
    waits = set()
    groups = set()
    for rows in families.values():
        if sorted(rows) != layers:
            return None
        signatures = set()
        for reads in rows.values():
            if tuple(node.meta["comm_type"] for node in reads) not in (GATHER, GATHER[:1]):
                return None
            for ag in reads:
                if len(ag.args) != 3 or len(ag.users) != 1:
                    return None
                arg, degree, group = ag.args
                if (
                    not isinstance(arg, fx.Node)
                    or arg.op != "placeholder"
                    or arg is not reads[0].args[0]
                    or type(degree) is not int
                    or degree <= 1
                    or set(arg.users) != set(reads)
                ):
                    return None
                (wait,) = ag.users
                if not str(wait.target).startswith("_c10d_functional.wait_tensor") or not _read_only(wait):
                    return None
                size = ag.meta.get("fsdp_unsharded_nbytes")
                if type(size) is not int or size <= 0:
                    return None
                value = arg.meta.get("val")
                signatures.add((size, tuple(value.shape) if value is not None else None, getattr(value, "dtype", None)))
                groups.add((degree, group))
                waits.add(wait)
                launches.append(ag)
        if len(signatures) != 1:
            return None
    if len(groups) != 1 or any(not n.args or n.args[0] not in waits or n.users for n in releases):
        return None
    if len(releases) != len(waits) or {node.args[0] for node in releases} != waits:
        return None
    return launches, layers, groups.pop()


def coalesce_vision_weights(gm: fx.GraphModule) -> fx.GraphModule:
    """Collect repeated block parameters by family and retain read-only views through recomputation."""
    graph = gm.graph
    nodes = list(graph.nodes)
    order = {node: i for i, node in enumerate(nodes)}
    families = defaultdict(lambda: defaultdict(list))
    releases = []
    for node in nodes:
        match = PREFIX.fullmatch(node.meta.get("param_name") or "")
        if not match:
            continue
        kind = node.meta.get("comm_type")
        if kind in GATHER:
            families[match[2]][int(match[1])].append(node)
        elif kind in RELEASE:
            releases.append(node)
    if not families:
        return gm
    plan = _validate_reads(families, releases)
    if plan is None:
        return gm
    launches, layers, (degree, group) = plan
    # FX last-use elimination owns the new packed storage. A per-parameter
    # resize_ would invalidate its sibling views and the backward reads.
    for free in releases:
        graph.erase_node(free)
    aten, c10d = torch.ops.aten, torch.ops._c10d_functional
    first = min(launches, key=order.get)
    packs = []
    with graph.inserting_before(first):
        for key in sorted(families):
            rows = families[key]
            params = [rows[i][0].args[0] for i in layers]
            stacked = graph.call_function(aten.stack.default, args=(params, 0))
            gathered = graph.call_function(c10d.all_gather_into_tensor.default, args=(stacked, degree, group))
            packs.append((gathered, rows))

    for gathered, rows in packs:
        original = [next(iter(ag.users)) for reads in rows.values() for ag in reads]
        with graph.inserting_before(min(original, key=order.get)):
            wait = graph.call_function(c10d.wait_tensor.default, args=(gathered,))
            by_rank = graph.call_function(aten.unflatten.int, args=(wait, 0, [degree, len(layers)]))
            by_layer = graph.call_function(aten.transpose.int, args=(by_rank, 0, 1))
            dense = graph.call_function(aten.contiguous.default, args=(by_layer,))
            matrix = graph.call_function(aten.flatten.using_ints, args=(dense, 1, 2))
            views = graph.call_function(aten.unbind.int, args=(matrix, 0))
            params = [graph.call_function(operator.getitem, args=(views, i)) for i in layers]
        for i, param in enumerate(params):
            for ag in rows[i]:
                (saved,) = ag.users
                saved.replace_all_uses_with(param)
                graph.erase_node(saved)
                graph.erase_node(ag)
    graph.lint()
    gm.recompile()
    gm.meta["fsdp_vision_reads"] = {"original": len(launches), "packed": len(packs)}
    return gm


def reuse_output_projection(gm: fx.GraphModule) -> fx.GraphModule:
    """Keep one output weight only when both transposes have a single, bounded matmul use."""
    graph = gm.graph
    nodes = list(graph.nodes)
    pos = {node: i for i, node in enumerate(nodes)}
    reads = defaultdict(list)
    for node in nodes:
        if node.meta.get("param_name") == HEAD:
            reads[node.meta.get("comm_type")].append(node)
    if any(len(reads[kind]) != 1 for kind in (*GATHER, *RELEASE)):
        return gm
    a, b, first, last = (reads[kind][0] for kind in (*GATHER, *RELEASE))
    if (
        len(a.args) != 3
        or a.args != b.args
        or len(a.users) != 1
        or len(b.users) != 1
        or not isinstance(a.args[0], fx.Node)
        or a.args[0].op != "placeholder"
        or set(a.args[0].users) != {a, b}
        or first.users
        or last.users
        or not pos[a] < pos[first] < pos[b] < pos[last]
    ):
        return gm
    for launch, release in ((a, first), (b, last)):
        (wait,) = launch.users
        if (
            not str(wait.target).startswith("_c10d_functional.wait_tensor")
            or not release.args
            or wait is not release.args[0]
            or len(wait.users) != 2
        ):
            return gm
        (use,) = (node for node in wait.users if node is not release)
        if str(use.target) != "aten.t.default" or len(use.users) != 1:
            return gm
        (matmul,) = use.users
        if (
            str(matmul.target) not in ("aten.matmul.default", "aten.matmul_backward.default")
            or pos[matmul] >= pos[release]
        ):
            return gm

    # Both transposes read an immutable weight. Keep the original final release.
    graph.erase_node(first)
    old = last.args[0]
    old.replace_all_uses_with(next(iter(a.users)))
    graph.erase_node(old)
    graph.erase_node(b)

    gm.meta["fsdp_reused_projection"] = HEAD
    graph.lint()
    gm.recompile()
    return gm
