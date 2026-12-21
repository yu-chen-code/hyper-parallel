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
"""CPU checks for the opt-in V4.1 graph example. All eight peers are simulated."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import Mock, patch

import torch
from torch import fx

from hyper_parallel.compile.examples.dsv41_graph.dsv41_rsi import (
    evidence,
    exchange,
    head,
    host,
    late_read,
    norm,
    placement,
    rows,
    swap,
    vision,
)


class _Peers(fx.Interpreter):
    """Simulate distinct remote weight shards without any process group."""

    def call_function(self, target: Callable, args: tuple, kwargs: dict) -> Any:
        """Reassemble remote shards in rank order."""
        if str(target).startswith("_c10d_functional.all_gather_into_tensor"):
            return torch.cat([args[0] + rank * 10000 for rank in range(8)])
        if str(target).startswith("_c10d_functional.wait_tensor"):
            return args[0]
        return super().call_function(target, args, kwargs)


def _release(value: torch.Tensor) -> None:
    value.untyped_storage().resize_(0)


def _read(graph: fx.Graph, shard: fx.Node, tag: str, suffix: str) -> fx.Node:
    ops = torch.ops._c10d_functional
    gather = graph.call_function(ops.all_gather_into_tensor, args=(shard, 8, "dp"))
    gather.meta.update(comm_type="fsdp_all_gather" + suffix, param_name=tag, fsdp_unsharded_nbytes=24)
    return graph.call_function(ops.wait_tensor, args=(gather,))


def _free(graph: fx.Graph, weight: fx.Node, tag: str, suffix: str) -> None:
    free = graph.call_function(_release, args=(weight,))
    free.meta.update(comm_type="fsdp_reshard_free" + suffix, param_name=tag)


class TestGraphReads(unittest.TestCase):
    """Test FX lifetimes and rank-major weight reconstruction."""

    def test_vision_family_packing(self) -> None:
        """Both original reads of each parameter must see the exact same bytes."""
        graph = fx.Graph()
        inputs = [graph.placeholder(f"param{i}") for i in range(32 * 9)]
        outputs = []
        for suffix in ("", "_backward"):
            for i, arg in enumerate(inputs):
                tag = f"model.vision.blocks.{i // 9}.projection{i % 9}.weight"
                wait = _read(graph, arg, tag, suffix)
                outputs.append(graph.call_function(torch.clone, args=(wait,)))
                _free(graph, wait, tag, suffix)
        graph.output(tuple(outputs))
        module = fx.GraphModule({}, graph)
        values = [torch.arange(6).reshape(2, 3) + i * 10 if i % 9 else torch.arange(2) + i for i in range(288)]
        expected = _Peers(module).run(*values)
        with patch.dict(vision.STATS, clear=True):
            actual = _Peers(vision.coalesce(module)).run(*values)
            self.assertEqual(vision.STATS["vision_packed"], 9)
            self.assertEqual(vision.STATS["vision_original"], 576)
        self.assertEqual(len(actual), 576)
        for before, after in zip(expected, actual, strict=True):
            self.assertTrue(torch.equal(before, after))

    def test_single_projection_release_and_prefetch(self) -> None:
        """Leave one release after backward and submit swap once during replay."""
        graph = fx.Graph()
        shard, tokens, other = [graph.placeholder(name) for name in ("weight", "tokens", "other")]
        outputs = []
        for suffix in ("", "_backward"):
            weight = _read(graph, shard, head.HEAD, suffix)
            view = graph.call_function(torch.ops.aten.t.default, args=(weight,))
            outputs.append(graph.call_function(torch.ops.aten.matmul.default, args=(tokens, view)))
            _free(graph, weight, head.HEAD, suffix)
        outputs.append(_read(graph, other, "next", "_backward"))
        graph.output(tuple(outputs))
        module = fx.GraphModule({}, graph)
        values = (torch.ones(8, 4), torch.ones(12, 4), torch.ones(3, 2))
        expected = _Peers(module).run(*values)
        stats, stage = {}, Mock()
        transformed = head.reuse(module, stats)
        self.assertEqual(sum(n.target is _release for n in transformed.graph.nodes), 1)
        with patch.object(head, "ARMED", None):
            head.arm(stage)
            actual = _Peers(transformed).run(*values)
            stage.start.assert_called_once_with()
            self.assertIsNone(head.ARMED)
        for before, after in zip(expected, actual, strict=True):
            self.assertTrue(torch.equal(before, after))


class TestOptimizer(unittest.TestCase):
    """Validate distributed optimizer invariants on CPU."""

    def test_round_trip(self) -> None:
        """Owner reassignment must preserve each parameter and handle empty peers."""
        params = [torch.empty(h, w) for h, w in [(8, 3), (16, 8), (8, 11), (24, 7)]]
        coords = {p: (rank,) for p, rank in zip(params, (1, 7, 0, 1), strict=True)}
        plan = exchange.plan(params, coords, 8)
        full = {p: torch.arange(p.numel()).reshape_as(p).float() + i for i, p in enumerate(params)}
        shards = [{p: v.chunk(8)[rank] for p, v in full.items()} for rank in range(8)]
        sends = [exchange.pack_local(plan, shard).split(plan.sizes) for shard in shards]
        replies = []
        for rank in range(8):
            gathered = exchange.unpack_owner(plan, rank, torch.cat([send[rank] for send in sends]))
            self.assertEqual(set(gathered), {p for p in params if coords[p] == (rank,)})
            for p, data in gathered.items():
                self.assertTrue(torch.equal(data, full[p]))
            updates = {p: v * 3 + rank for p, v in gathered.items()}
            replies.append(exchange.pack_owner(plan, rank, updates, torch.device("cpu")).chunk(8))
        for rank in range(8):
            received = torch.cat([reply[rank] for reply in replies])
            updated = dict(exchange.local_updates(plan, received))
            self.assertEqual(set(updated), set(full))
            for p, values in updated.items():
                expected = (shards[rank][p] * 3 + coords[p][0]).bfloat16()
                self.assertTrue(torch.equal(values.view_as(expected), expected))

    def test_wait_on_local_compute_failure(self) -> None:
        """Leaving the overlap callback still drains the asynchronous work."""
        work = Mock()
        with (
            patch.object(rows.dist, "get_world_size", return_value=8),
            patch.object(rows.dist, "all_gather_into_tensor", return_value=work),
        ):
            with self.assertRaisesRegex(RuntimeError, "compute failure"):
                rows.gather(torch.ones(4, 4), None, Mock(side_effect=RuntimeError("compute failure")))
        work.wait.assert_called_once_with()

    def test_reject_fp32_row_partition(self) -> None:
        """Row tiling can change FP32 dot product rounding."""
        with self.assertRaisesRegex(TypeError, "BF16"):
            rows.row_ns(torch.ones(64, 16), [], 1e-10, 0, 8, Mock())

    def test_unique_packed_ranges(self) -> None:
        """Detect an overlap or gap before any DMA is submitted."""

        def slot(offset: int) -> SimpleNamespace:
            return SimpleNamespace(regions={"state": SimpleNamespace(host_offset=offset, numel=4)})

        swap.validate_ranges([slot(0), slot(4)], {"state": 8})
        for offset in (3, 5):
            with self.assertRaises(RuntimeError):
                swap.validate_ranges([slot(0), slot(offset)], {"state": 8})

    def test_preserve_muon_groups(self) -> None:
        """Equal-shape batches assigned to different owners cannot be merged."""
        owners, before, after = placement.plan([([(8, 32)] * 4, [0, 0, 1, 1])], 8)
        self.assertEqual(owners[0][0], owners[0][1])
        self.assertNotEqual(owners[0][0], owners[0][2])
        self.assertLessEqual(max(after), max(before))


class TestTrainingStep(unittest.TestCase):
    """Check scalar parity, input boundaries and strict thresholds."""

    def test_separate_expert_norms(self) -> None:
        """Keep the two eager sums even if the graph reports identical shard groups."""
        names = ["model.mlp.experts.a", "model.dense.a", "model.mlp.experts.b", "model.dense.b"]
        model = Mock()
        model.named_parameters.return_value = [(name, object()) for name in names]
        trainer = SimpleNamespace(
            base=SimpleNamespace(model=model), experts=[object()], logical_shapes=dict.fromkeys(names, (1,))
        )
        gradients = [torch.tensor([float(i)]) for i in (3, 5, 4, 12)]
        group = (tuple(range(8)),)
        with patch.object(norm, "cg") as clip, patch.object(norm, "dist") as dist:
            dist.get_rank.return_value = 0
            dist.get_world_size.return_value = 8
            clip._reduction_signature.return_value = ({"same": group}, {group: [object()]}, [group])
            clip._per_tensor_norms.side_effect = lambda values, kind, device: [
                torch.linalg.vector_norm(value, kind) for value in values
            ]
            norm.install(trainer, {"phase": "bench"}, True)
            total = clip._total_norm_fsdp2_aligned({}, 2.0, {}, torch.device("cpu"), gradients, ["same"] * 4)
            sums = [[value.item() for value in call.args[0]] for call in clip._per_tensor_norms.call_args_list]
            self.assertEqual(sums, [[5, 12], [3, 4]])
            self.assertEqual(clip._all_reduce_maybe_offloaded.call_count, 2)
            self.assertEqual(total.item(), 194)

    def test_delayed_division(self) -> None:
        """Use Python division on the original scalar, without an early device read."""
        value = Mock()
        value.item.return_value = 902.3515625
        result = late_read.Metric(value) / 997
        value.item.assert_not_called()
        self.assertEqual(result.read(), 902.3515625 / 997)
        with self.assertRaises(ValueError):
            _ = late_read.Metric(value) / 0

    def test_token_guard(self) -> None:
        """Loss metadata is lazy, and a changed count must invalidate reuse."""
        token = torch.tensor(17)
        counter = late_read.TokenCount.__new__(late_read.TokenCount)
        counter.key, counter.source, counter.version = "foundation_tokens", token, token._version
        counter.host, counter.ready = token.clone(), Mock()
        base = SimpleNamespace(
            current_token_counts={counter.key: token},
            step_token_counts={counter.key: token},
            loss_names=("foundation_loss",),
            _loss_denominator=lambda: 17,
        )
        self.assertEqual(counter.read(base, True), 17)
        counter.ready.synchronize.assert_called_once_with()
        token.add_(1)
        with self.assertRaisesRegex(RuntimeError, "token count"):
            counter.read(base, False)

    def test_bounded_input(self) -> None:
        """Do not prefetch into the next epoch."""
        source = iter(range(7))
        self.assertEqual(list(host.OneAhead(source, 6)), list(range(6)))
        self.assertEqual(next(source), 6)

    def test_strict_gates(self) -> None:
        """Strict limits and exact parity both block acceptance."""
        results = dict(
            check={"exact": True},
            dynamic={"exact": False},
            bench={"speedup": 1.1, "memory_saved": 0.1},
            profile={"graph": {"free_pct": 2.0, "exposed_pct": 5.0}},
        )
        self.assertEqual(evidence.gates(results), ["nonzero dynamic", "free", "communication"])
        results["dynamic"]["exact"] = True
        results["profile"]["graph"].update(free_pct=1.99, exposed_pct=4.99)
        self.assertFalse(evidence.gates(results))
