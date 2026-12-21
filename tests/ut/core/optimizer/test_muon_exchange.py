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
"""Check sharded Muon owner transport and packed device staging on CPU."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hyper_parallel.core.optimizer import muon_exchange as exchange
from hyper_parallel.core.optimizer.muon import Muon, zeropower_via_newtonschulz5
from hyper_parallel.core.optimizer.swap_optimizer_base import PipelineSwapRuntime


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
            patch.object(exchange.dist, "get_world_size", return_value=8),
            patch.object(exchange.dist, "all_gather_into_tensor", return_value=work),
        ):
            with self.assertRaisesRegex(RuntimeError, "compute failure"):
                exchange.gather(torch.ones(4, 4), None, Mock(side_effect=RuntimeError("compute failure")))
        work.wait.assert_called_once_with()

    def test_reject_fp32_row_partition(self) -> None:
        """Row tiling can change FP32 dot product rounding."""
        with self.assertRaisesRegex(TypeError, "BF16"):
            exchange.row_ns(torch.ones(64, 16), [], 1e-10, 0, 8, Mock())

    def test_eligible_shard_layout(self) -> None:
        """Keep uneven, replicated, and column shard assignments on the regular path."""
        optimizer = Muon([torch.nn.Parameter(torch.zeros(4, 4))], owner_exchange=True)
        layout = SimpleNamespace(shard_axes=((0, 0),))
        assignment = SimpleNamespace(layout_spec=layout, is_replicated=False)
        params = [torch.empty(8, 2)]
        self.assertTrue(optimizer._supports_owner_exchange(params, assignment, (2,)))
        self.assertFalse(optimizer._supports_owner_exchange(params, assignment, (3,)))
        assignment.is_replicated = True
        self.assertFalse(optimizer._supports_owner_exchange(params, assignment, (2,)))
        assignment.is_replicated = False
        layout.shard_axes = ((0, 1),)
        self.assertFalse(optimizer._supports_owner_exchange(params, assignment, (2,)))

    def test_equal_rows_match_muon(self) -> None:
        """Check rank-local Gram rows and reconstructed products against standard BF16 NS."""
        weight = (torch.arange(128).reshape(16, 8) / 128).bfloat16()
        x = weight.mT
        x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-10)
        coeff = (3.0, -4.0, 1.5)
        gram = x @ x.mT
        product = (gram * coeff[1] + (gram @ gram) * coeff[2]) @ x
        expected = zeropower_via_newtonschulz5(weight, steps=1, ns_variant="custom", ns_coefficients=[coeff])
        for rank in (0, 1):
            complete = iter((gram, product))

            def assemble(part):
                full = next(complete)
                self.assertTrue(torch.equal(part, full.chunk(2)[rank]))
                return full.clone()

            actual = exchange.row_ns(weight, [coeff], 1e-10, rank, 2, assemble)
            self.assertTrue(torch.equal(expected, actual))

    def test_exchange_waits_on_callback_error(self) -> None:
        """Keep the all-to-all buffers alive through failure cleanup."""
        param = torch.empty(4, 3)
        work = Mock()
        with (
            patch.object(exchange.dist, "get_rank", return_value=0),
            patch.object(exchange.dist, "get_world_size", return_value=2),
            patch.object(exchange.dist, "all_to_all_single", return_value=work),
        ):
            with self.assertRaisesRegex(RuntimeError, "abort"):
                exchange.exchange_inputs(
                    [param], [torch.ones(2, 3)], {param: (0,)}, None, 0, Mock(side_effect=RuntimeError("abort"))
                )
        work.wait.assert_called_once_with()

    def test_staged_ranges(self) -> None:
        """Disjoint host ranges have matching device offsets and survive the final copy."""
        runtime = PipelineSwapRuntime(SimpleNamespace(packed_swap=True))
        dtype = torch.float32
        host = torch.zeros(8)
        runtime._host_buffers = {dtype: host}
        runtime._staged_buffers = {dtype: torch.arange(8).float()}
        runtime.current_stream = Mock(return_value=Mock())
        runtime._staged_ready = Mock()

        def plan(offset):
            slot = SimpleNamespace(host_offset=offset, numel=4, shape=(2, 2))
            region = SimpleNamespace(host_offset=offset, numel=4, slots=[slot])
            return SimpleNamespace(regions={dtype: region})

        runtime._build_packed_batch_plan = Mock(side_effect=plan)
        for offset in (3, 5):
            with self.assertRaisesRegex(RuntimeError, "range"):
                runtime.begin_packed_step([0, offset])
        runtime.begin_packed_step([0, 4])
        runtime._staged_ready.wait.assert_called_once()
        runtime._copy_packed_to_host(1, 1)
        self.assertTrue(torch.equal(host, torch.tensor([0.0, 0.0, 0.0, 0.0, 4.0, 5.0, 6.0, 7.0])))

    def test_skipped_update_drains_prefetch(self) -> None:
        """A failed step must not retain pending DMA or state pointers for the next batch."""
        runtime = PipelineSwapRuntime(SimpleNamespace(packed_swap=True))
        stream = Mock()
        runtime._copy_stream = stream
        runtime._host_buffers = {torch.float32: torch.ones(8)}
        with (
            patch.object(runtime, "stream_context", return_value=torch.no_grad()),
            patch.object(runtime, "record_event", return_value=Mock()),
        ):
            with self.assertRaisesRegex(RuntimeError, "skipped"):
                with runtime.prefetch_packed_state(torch.device("cpu")):
                    raise RuntimeError("skipped")
        stream.synchronize.assert_called_once()
        self.assertFalse(runtime._staged_buffers)
