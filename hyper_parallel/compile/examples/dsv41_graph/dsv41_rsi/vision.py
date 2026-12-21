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
"""Coalesce read-only vision weights in the HyperParallel joint FX graph.

One launch per repeated parameter family instead of a launch at each layer.
The same reconstructed read-only replicas serve forward and recomputation.
No optimizer updates are allowed inside this joint graph.
"""

from __future__ import annotations

import operator
import re
from collections import defaultdict
from typing import Any

import torch

from hyper_parallel.compile.passes.bucketing.bucketing_pass import FsdpBucketingPass

PREFIX = re.compile(r"^model\.vision\.blocks\.(\d+)\.(.+)$")
GATHER = ("fsdp_all_gather", "fsdp_all_gather_backward")
RELEASE = ("fsdp_reshard_free", "fsdp_reshard_free_backward")
STATS = {}


def coalesce(gm: Any) -> torch.fx.GraphModule:
    """Gather a packed family once and reuse its layer views throughout the step."""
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
    if len(families) != 9:
        raise ValueError("expected the nine projection, bias and norm families")
    launches = []
    waits = set()
    for rows in families.values():
        if set(rows) != set(range(32)):
            raise ValueError("incomplete vision family")
        for reads in rows.values():
            if len(reads) > 2 or reads[0].meta["comm_type"] != GATHER[0]:
                raise ValueError("unexpected vision gather phases")
            for ag in reads:
                arg, degree, group = ag.args
                if (
                    arg.op != "placeholder"
                    or arg is not reads[0].args[0]
                    or degree != 8
                    or any(u.meta.get("comm_type") not in GATHER for u in arg.users)
                    or len(ag.users) != 1
                ):
                    raise ValueError("vision requires read-only, directly gathered FSDP8 inputs")
                (wait,) = ag.users
                if not str(wait.target).startswith("_c10d_functional.wait_tensor"):
                    raise ValueError("vision gather has an unexpected user")
                waits.add(wait)
                launches.append(ag)
    if any(n.args[0] not in waits or n.users for n in releases):
        raise ValueError("unexpected vision release or alias")
    if len({ag.args[2] for ag in launches}) != 1:
        raise ValueError("vision uses multiple process groups")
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
            params = [rows[i][0].args[0] for i in range(32)]
            sizes = {rows[i][0].meta.get("fsdp_unsharded_nbytes") for i in range(32)}
            if len(sizes) != 1 or None in sizes:
                raise ValueError(f"heterogeneous vision family {key}")
            stacked = graph.call_function(aten.stack.default, args=(params, 0))
            gathered = graph.call_function(c10d.all_gather_into_tensor.default, args=(stacked, 8, group))
            packs.append((gathered, rows))

    for gathered, rows in packs:
        original = [next(iter(ag.users)) for reads in rows.values() for ag in reads]
        with graph.inserting_before(min(original, key=order.get)):
            wait = graph.call_function(c10d.wait_tensor.default, args=(gathered,))
            by_rank = graph.call_function(aten.unflatten.int, args=(wait, 0, [8, 32]))
            by_layer = graph.call_function(aten.transpose.int, args=(by_rank, 0, 1))
            dense = graph.call_function(aten.contiguous.default, args=(by_layer,))
            matrix = graph.call_function(aten.flatten.using_ints, args=(dense, 1, 2))
            views = graph.call_function(aten.unbind.int, args=(matrix, 0))
            params = [graph.call_function(operator.getitem, args=(views, i)) for i in range(32)]
        for i, param in enumerate(params):
            for ag in rows[i]:
                (saved,) = ag.users
                saved.replace_all_uses_with(param)
                graph.erase_node(saved)
                graph.erase_node(ag)
    graph.lint()
    gm.recompile()
    STATS.update(vision_original=len(launches), vision_packed=len(packs), vision_releases=len(releases))
    return gm


def install() -> None:
    """Install the selected overrides in this dedicated training process."""
    run = FsdpBucketingPass.run

    def rewrite(self, graph_module, pass_config, **kwargs):
        return run(self, coalesce(graph_module), pass_config, **kwargs)

    FsdpBucketingPass.run = rewrite
