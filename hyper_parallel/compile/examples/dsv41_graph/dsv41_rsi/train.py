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
"""One torchrun worker. Keep validation copies out of timed benchmarks."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable, Iterator

import torch
import torch.distributed as dist
import torch_npu
import yaml

from hyper_parallel.compile.passes.overlap import overlap_param_gather as ag
from hyper_parallel.core.optimizer.swap_optimizer import is_swap_optimizer
from hyper_parallel.trainer.config.resolver import resolve_config
from hyper_parallel.trainer.vlm_trainer import VLMTrainer, recovery_train_step

from . import head
from .dynamic import install, varied_batch
from .exchange import COUNTS, PLACEMENT
from .exchange import install as install_exchange
from .head import arm
from .host import OneAhead
from .indexer import install_indexer
from .initial import bind_initialization
from .late_read import TokenCount, train_step
from .norm import cache_layouts
from .norm import install as install_norm
from .precision import instrument, snapshot
from .recipe import (
    ALIGNED,
    BALANCED,
    BUCKET,
    EXCHANGE,
    HYBRID,
    INTERLEAVE,
    LATE_READ,
    LOCAL_STREAM,
    LOOKAHEAD,
    PHASES,
    PIPELINED,
    PLANNED,
    REUSE,
    ROWS,
    STAGED,
    STATIC_PLAN,
    VISION,
    WINDOW,
)
from .swap import StagedSwap
from .vision import STATS as vision_stats
from .vision import install as install_vision
from .window import STATS
from .window import install as install_window

REQ: dict = {}


def digest(values: Iterable) -> str:
    """Hash tensor names, data types, shapes and exact bytes in sorted order."""
    result = hashlib.sha256()
    for name, tensor in sorted(values):
        if hasattr(tensor, "to_local"):
            tensor = tensor.to_local()
        result.update(str((name, tuple(tensor.shape), tensor.dtype)).encode())
        result.update(tensor.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy())
    return result.hexdigest()


def emit(**row: Any) -> None:
    """Append a single per-rank measurement to the current run."""
    with Path(f"rank{os.environ['RANK']}.jsonl").open("a") as file:
        print(json.dumps(row, allow_nan=False), file=file)


class Measured(VLMTrainer):
    """VLM training with opt-in transforms and per-rank validation."""

    previous = None
    sampled = None
    input_pipe = None

    def on_train_begin(self) -> None:
        """Install the selected graph and optimizer transformations."""
        super().on_train_begin()
        bind_initialization(self, REQ, digest, emit)
        install_norm(self, REQ, REQ["policy"] in ALIGNED)
        if REQ["policy"] in HYBRID:
            self.norm_plan = cache_layouts()
        self.stager = None
        if REQ["phase"] == "profile":
            self.markers = []
            self._mark_before("prepare_optimizer_step")
            self._mark_before("step_optimizers_and_schedulers")
        if REQ["phase"] in ("dynamic", "check"):
            instrument(self)
        if self.base.graph_compiler is not None:
            self.base.graph_compiler.pass_config.fsdp_bucketing = REQ["policy"] in BUCKET
            if REQ["policy"] in WINDOW:
                install_window(self.base.graph_compiler.pass_config, len(self.experts), REQ["policy"] in REUSE)
            if REQ["policy"] in VISION:
                install_vision()
            if REQ["policy"] in LOOKAHEAD:
                ag.fsdp_forward_prefetch_depth = LOOKAHEAD[REQ["policy"]]
                ag.fsdp_backward_prefetch_depth = LOOKAHEAD[REQ["policy"]]
            install_indexer(self.base.model)
            install(self.base.graph_compiler)
        torch.npu.reset_peak_memory_stats()

    def _mark_before(self, name):
        fn = getattr(self.base, name)

        def marked(*args, **kwargs):
            if self.markers:
                self._record_marker()
            return fn(*args, **kwargs)

        setattr(self.base, name, marked)

    def _record_marker(self):
        point = torch.npu.Event(enable_timing=True)
        point.record()
        self.markers.append(point)

    def on_micro_step_begin(self, micro_batch: dict) -> None:
        """Prepare swap state and optional input evidence for this batch."""
        super().on_micro_step_begin(micro_batch)
        if REQ["policy"] in LATE_READ:
            self.early_count = TokenCount(self.base)
        if REQ["policy"] in STAGED and self.base.state.global_step > 0:
            # GraphCompiler installs the sharded optimizer after the first trace.
            if self.stager is None:
                self.stager = StagedSwap(
                    self, cache=REQ["policy"] in STATIC_PLAN, stream_wait=REQ["policy"] in INTERLEAVE
                )
            if REQ["policy"] in REUSE:
                arm(self.stager)
            else:
                self.stager.start()
        self.shapes = {k: list(v.shape) for k, v in micro_batch.items() if torch.is_tensor(v)}
        if REQ["phase"] in ("dynamic", "check"):
            self.sampled = digest((k, v) for k, v in micro_batch.items() if torch.is_tensor(v))
            boundaries = tuple(micro_batch["packed_seq_params"].document_boundaries())
            self.sampled = hashlib.sha256((self.sampled + str(boundaries)).encode()).hexdigest()

    def train_step(self, data_iterator: Iterator) -> dict:
        """Measure one optimizer step, including input preparation and callbacks."""
        if REQ["policy"] in PIPELINED:
            if self.input_pipe is None:
                count = PHASES[REQ["phase"]]
                self.source = data_iterator
                source = data_iterator
                if REQ["phase"] == "dynamic":
                    source = (next(varied_batch(self.source, step)) for step in range(count))
                self.input_pipe = OneAhead(source, count)
            if data_iterator is not self.source:
                raise RuntimeError("CPU prefetch requires a single uninterrupted epoch")
            data_iterator = self.input_pipe
        elif REQ["phase"] == "dynamic":
            data_iterator = varied_batch(data_iterator, self.base.state.global_step)
        if REQ["phase"] == "profile" and self.base.state.global_step == 4:
            prof = torch_npu.profiler
            dest = str(Path.cwd() / "profile" / os.environ["RANK"])
            with prof.profile(
                activities=[prof.ProfilerActivity.NPU],
                schedule=prof.schedule(wait=0, warmup=0, active=1, repeat=1),
                on_trace_ready=prof.tensorboard_trace_handler(dest),
            ) as session:
                metrics = self._measure(data_iterator)
                session.step()
            return metrics
        return self._measure(data_iterator)

    @recovery_train_step
    def _late_step(self, data_iterator):
        return train_step(self, data_iterator, REQ["phase"] in ("dynamic", "check"))

    def _measure(self, data_iterator):
        dist.barrier()
        torch.npu.synchronize()
        start = time.perf_counter()
        timed = REQ["phase"] == "profile" and self.base.state.global_step >= 3
        if timed:
            self._record_marker()
        try:
            if REQ["policy"] in LATE_READ:
                metrics = self._late_step(data_iterator)
            else:
                metrics = super().train_step(data_iterator)
        finally:
            if self.stager:
                self.stager.close()
        if timed:
            self._record_marker()
        torch.npu.synchronize()
        elapsed = time.perf_counter() - start
        step = self.base.state.global_step
        info = dict(
            step=step,
            seconds=elapsed,
            shapes=self.shapes,
            batch=self.sampled,
            norm_layout=self.norm_layout,
            native_norm=getattr(self, "native_norm", None),
            allocated=torch.npu.max_memory_allocated(),
            reserved=torch.npu.max_memory_reserved(),
            **{key: float(val) for key, val in metrics.items()},
        )
        if timed:
            if len(self.markers) != 4:
                raise ValueError("incomplete trainer timeline")
            info["stream_ms"] = dict(
                zip(
                    ("input_and_joint", "normalize_clip", "update_and_callbacks"),
                    (a.elapsed_time(b) for a, b in zip(self.markers, self.markers[1:])),
                )
            )
            self.markers.clear()
        if REQ["policy"] != "eager":
            if REQ["policy"] in LATE_READ:
                info["readback"] = dict(self.readback)
            if self.input_pipe is not None:
                info["inputs_left"] = self.input_pipe.left
            if REQ["policy"] in WINDOW:
                info["schedule"] = dict(STATS)
            if REQ["policy"] in HYBRID:
                info["mesh_cache"] = dict(self.norm_plan)
            if REQ["policy"] in VISION:
                info["schedule"].update(vision_stats)
            if self.stager and step > 1:
                if REQ["policy"] in REUSE:
                    if head.ARMED is not None:
                        raise RuntimeError("graph missed backward prefetch")
                info["swap_transfer"] = dict(self.stager.counts)
                if self.stager.plans:
                    info["plan_replays"] = [p.replays for p in self.stager.plans]
            if REQ["policy"] in LOOKAHEAD:
                info["lookahead"] = [ag.fsdp_forward_prefetch_depth, ag.fsdp_backward_prefetch_depth]
            if REQ["policy"] in EXCHANGE:
                info["exchange"] = dict(COUNTS)
            if REQ["policy"] in PLANNED:
                info["placement"] = dict(PLACEMENT)
            graph = self.base.graph_compiler._joint_graph.graph_module
            info["replay"] = self.previous is graph
            if self.previous is None:
                passes = self.base.graph_compiler.pass_config
                info["passes"] = dict(
                    bucket=passes.fsdp_bucketing,
                    limit=passes.max_in_flight_gb,
                    prefetch=passes.fsdp_allgather_prefetch,
                    reduce=passes.fsdp_overlap_grad_reduce,
                    recompute=passes.ac_mode,
                )
                nodes = [
                    n
                    for module in graph.modules()
                    if isinstance(module, torch.fx.GraphModule)
                    for n in module.graph.nodes
                ]
                info["nodes"] = len(nodes)
                if os.environ["RANK"] == "0" and REQ["phase"] == "dynamic":
                    Path("captured.py.txt").write_text(graph.code)
                info["dynamic_ops"] = sorted({str(n.target) for n in nodes if "hp_rsi" in str(n.target)})
                if len(self.experts) == 4 and not any("hp_rsi.select_" in op for op in info["dynamic_ops"]):
                    raise RuntimeError("dynamic indexer selection missing from graph")
                info["moe_ops"] = sorted({str(n.target) for n in nodes if "moe" in str(n.target).lower()})[:30]
            self.previous = graph
        if step == 1:
            info["cpu_affinity"] = sorted(os.sched_getaffinity(0))
            opt = self.base.optimizer
            if not hasattr(opt, "chained_optimizers"):
                opt = getattr(opt, "optimizer", opt)
            leaves = list(getattr(opt, "chained_optimizers", [opt]))
            info["swap"] = [is_swap_optimizer(leaf) for leaf in leaves]
            info["active_experts"] = sum(m._executor is not None for m in self.experts)
        if REQ["phase"] in ("dynamic", "check"):
            info["gradient_hash"] = self.gradient_hash
            info["parameter_hash"] = snapshot(self, "param", step)
            for key, pattern in (
                ("vision", "vision.patch_embed"),
                ("head", "lm_head.weight"),
                ("moe", "mlp.experts.down_proj"),
                ("engram", "engram.wkv.weight"),
                ("table", "engram.embed.weight"),
            ):
                pair = next(((k, p) for k, p in self.base.model.named_parameters() if pattern in k), None)
                if pair:
                    info[key] = digest([pair])
        emit(**info)
        return metrics


def main() -> None:
    """Run this entry point for one isolated experiment."""
    REQ.update(json.loads(Path("request.json").read_text()))
    if REQ["policy"] in EXCHANGE:
        install_exchange(
            defer=REQ["policy"] in BALANCED,
            planned=REQ["policy"] in PLANNED,
            rows=REQ["policy"] in ROWS,
            interleave=REQ["policy"] in INTERLEAVE,
            local_stream=REQ["policy"] in LOCAL_STREAM,
        )
    cfg = yaml.safe_load(Path("recipe.yaml").read_text())
    trainer = Measured(resolve_config(cfg))
    try:
        trainer.train()
    finally:
        if trainer.input_pipe is not None:
            trainer.input_pipe.close()
    if trainer.base.state.global_step != cfg["training"]["max_steps"]:
        raise RuntimeError("Training ended before the requested step count")


if __name__ == "__main__":
    main()
