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
"""A2-specific FSDP scheduling experiments on HyperParallel's joint FX graph."""

from __future__ import annotations

from collections import Counter
from functools import partial
from typing import Any

from hyper_parallel.compile.passes.bucketing import bucketing_pass
from hyper_parallel.compile.passes.bucketing.planner import BucketPolicy
from hyper_parallel.compile.passes.overlap import overlap_param_gather as ag
from hyper_parallel.compile.passes.overlap import schedule
from hyper_parallel.compile.passes.overlap.utils import is_collective

from .head import reuse

STATS = Counter()


def install(config: Any, layers: int, reuse_head: bool = False) -> None:
    """Install the selected overrides in this dedicated training process."""

    # Fuse within a block subject to HP's layout, ownership and effect checks.
    # Preserve independent FSDP storage releases. Each worker compiles one model.
    config.fsdp_bucket_modules = (
        [f"model.vision.blocks.{i}" for i in range(32)]
        + [f"model.layers.{i}" for i in range(layers)]
        + ["model.aligner", "model.embed_tokens", "lm_head", "model.norm"]
    )
    bucketing_pass.plan_fsdp_buckets = partial(
        bucketing_pass.plan_fsdp_buckets, policy=BucketPolicy(cap_bytes=128 * 2**20)
    )
    original = schedule.overlap_grad_comm

    def schedule_reads(graph_module, pass_config):
        gm = original(graph_module, pass_config)
        graph = gm.graph
        nodes = list(graph.nodes)
        positions = {node: i for i, node in enumerate(nodes)}
        gathers = ag._collect_gathers(graph)
        tags = {"fsdp_all_gather", "fsdp_all_gather_backward", "fsdp_reduce_scatter"}
        # Only direct inputs whose *only* consumers are replicated reads.
        # Wider lookahead covers large embedding / LM-head shards that do
        # not fit the normal budget. Never move a wait or a storage release.
        planned = []
        for entry in gathers:
            launch = entry.launch
            size = ag._gather_nbytes(launch)
            if size is None or size < 4 * 2**20 or size > 1536 * 2**20:
                continue
            arg = launch.args[0]
            if arg.op != "placeholder" or any(user.meta.get("comm_type") not in ag._GATHER_TYPES for user in arg.users):
                continue
            end = positions[launch]
            if positions[entry.first_user] - end > 96:
                continue
            start = end
            backward = launch.meta.get("autograd_backward", False)
            name = launch.meta.get("param_name")
            if not name:
                continue
            depth = 1024 if reuse_head and name == "model.embed_tokens.weight" else 224
            for pos in range(end - 1, max(-1, end - depth - 1), -1):
                prev = nodes[pos]
                kind = prev.meta.get("comm_type")
                if (
                    prev.op in ("placeholder", "get_attr")
                    or prev.meta.get("autograd_backward", False) != backward
                    or (is_collective(prev) and kind not in tags)
                    or (
                        kind in {"fsdp_reshard_free", "fsdp_reshard_free_backward"}
                        and prev.meta.get("param_name") == name
                    )
                ):
                    break
                if prev.op == "call_function" and kind is None and ag._is_heavy(prev):
                    start = pos
            if start >= end:
                continue
            if size + sum(bytes_ for left, right, bytes_ in planned if left < end and right > start) > 1536 * 2**20:
                continue
            nodes[start].prepend(launch)
            planned.append((start, end, size))
            STATS["early_bytes"] += size
        STATS["early"] += len(planned)
        STATS["gathers"] = len(gathers)
        STATS["reductions"] = sum(n.meta.get("comm_type") == "fsdp_reduce_scatter" for n in nodes)
        if reuse_head:
            return reuse(gm, STATS)
        graph.lint()
        gm.recompile()
        return gm

    schedule.overlap_grad_comm = schedule_reads
