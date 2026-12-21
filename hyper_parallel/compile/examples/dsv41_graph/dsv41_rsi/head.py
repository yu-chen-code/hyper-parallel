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
"""Shorten the critical path of the projection and swap on the pinned VLM graph."""

from __future__ import annotations

from typing import Any

HEAD = "lm_head.weight"
ARMED = None


def arm(stager: Any) -> None:
    """Queue a single optimizer prefetch for the next backward pass."""
    global ARMED
    if ARMED is not None:
        raise RuntimeError("previous backward prefetch was not consumed")
    ARMED = stager


def prefetch(value: Any) -> Any:
    """Order CPU submission after the head release without changing any FX value."""
    global ARMED
    if ARMED is not None:
        ARMED.start()
        ARMED = None
    return value


def reuse(gm: Any, stats: dict) -> Any:
    """Share the gathered projection between forward and backward."""
    graph = gm.graph
    nodes = list(graph.nodes)
    pos = {n: i for i, n in enumerate(nodes)}

    def find(kind):
        found = [n for n in nodes if n.meta.get("comm_type") == kind and n.meta.get("param_name") == HEAD]
        if len(found) != 1:
            raise ValueError("expected one head " + kind)
        return found[0]

    a, b = find("fsdp_all_gather"), find("fsdp_all_gather_backward")
    first, last = find("fsdp_reshard_free"), find("fsdp_reshard_free_backward")
    if (
        a.args != b.args
        or a.args[1] != 8
        or a.args[0].op != "placeholder"
        or set(a.args[0].users) != {a, b}
        or first.users
        or last.users
        or not pos[a] < pos[first] < pos[b] < pos[last]
    ):
        raise ValueError("expected one read-only FSDP8 output head")
    for launch, release in ((a, first), (b, last)):
        (wait,) = launch.users
        if not str(wait.target).startswith("_c10d_functional.wait_tensor") or wait is not release.args[0]:
            raise ValueError("invalid head wait or release")
        (use,) = (n for n in wait.users if n is not release)
        if str(use.target) != "aten.t.default":
            raise ValueError("unrecognized output projection view")
        (matmul,) = use.users
        if (
            str(matmul.target) not in ("aten.matmul.default", "aten.matmul_backward.default")
            or pos[matmul] >= pos[release]
        ):
            raise ValueError("unsafe output projection lifetime")

    # Both transposes read an immutable weight. Keep the original final release.
    graph.erase_node(first)
    old = last.args[0]
    old.replace_all_uses_with(next(iter(a.users)))
    graph.erase_node(old)
    graph.erase_node(b)

    # Keep pinned host state authoritative through the projection/loss peak.
    # One later sharded read supplies a live edge in the FX graph. Its complete
    # dependency chain still runs on the original stream.
    later = [
        n
        for n in nodes[pos[last] + 1 :]
        if n.meta.get("comm_type") == "fsdp_all_gather_backward" and n.args[0].op == "placeholder"
    ]
    if not later:
        raise ValueError("missing backward swap launch point")
    read = later[len(later) // 2]
    with graph.inserting_before(read):
        trigger = graph.call_function(prefetch, args=(read.args[0],))
        trigger.meta["autograd_backward"] = True
    read.replace_input_with(read.args[0], trigger)
    stats.update(head_reused=1, late_prefetch=1)
    graph.lint()
    gm.recompile()
    return gm
