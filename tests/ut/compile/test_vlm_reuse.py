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
"""Exercise native joint graph passes and the VLM Trainer recipe on CPU."""

from __future__ import annotations

import unittest
from pathlib import Path
from typing import Any, Callable

import torch
from torch import fx

from hyper_parallel.compile.pass_config import build_pass_config_from_trainer_config
from hyper_parallel.compile.passes.bucketing import vlm_reuse
from hyper_parallel.models.build_options import CompileConfig
from hyper_parallel.trainer.config.parser import load_training_config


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
                outputs.append(graph.call_function(torch.ops.aten.clone.default, args=(wait,)))
                _free(graph, wait, tag, suffix)
        graph.output(tuple(outputs))
        module = fx.GraphModule({}, graph)
        values = [torch.arange(6).reshape(2, 3) + i * 10 if i % 9 else torch.arange(2) + i for i in range(288)]
        expected = _Peers(module).run(*values)
        actual = _Peers(vlm_reuse.coalesce_vision_weights(module)).run(*values)
        self.assertEqual(module.meta["fsdp_vision_reads"], {"original": 576, "packed": 9})
        self.assertEqual(len(actual), 576)
        for before, after in zip(expected, actual, strict=True):
            self.assertTrue(torch.equal(before, after))

    def test_single_projection_release(self) -> None:
        """Leave one release after backward and check both matrix products."""
        graph = fx.Graph()
        shard, tokens, other = [graph.placeholder(name) for name in ("weight", "tokens", "other")]
        outputs = []
        for suffix in ("", "_backward"):
            weight = _read(graph, shard, vlm_reuse.HEAD, suffix)
            view = graph.call_function(torch.ops.aten.t.default, args=(weight,))
            outputs.append(graph.call_function(torch.ops.aten.matmul.default, args=(tokens, view)))
            _free(graph, weight, vlm_reuse.HEAD, suffix)
        outputs.append(_read(graph, other, "next", "_backward"))
        graph.output(tuple(outputs))
        module = fx.GraphModule({}, graph)
        values = (torch.ones(8, 4), torch.ones(12, 4), torch.ones(3, 2))
        expected = _Peers(module).run(*values)
        transformed = vlm_reuse.reuse_output_projection(module)
        self.assertEqual(sum(n.target is _release for n in transformed.graph.nodes), 1)
        actual = _Peers(transformed).run(*values)
        for before, after in zip(expected, actual, strict=True):
            self.assertTrue(torch.equal(before, after))

    def test_mixed_shards_preserve_original_graph(self) -> None:
        """Detect a heterogeneous family before erasing even one release."""
        graph = fx.Graph()
        inputs = [graph.placeholder(f"p{i}") for i in range(2)]
        outputs = []
        for i, arg in enumerate(inputs):
            tag = f"model.vision.blocks.{i}.projection.weight"
            value = _read(graph, arg, tag, "")
            value.args[0].meta["fsdp_unsharded_nbytes"] = 24 + i
            outputs.append(graph.call_function(torch.ops.aten.clone.default, args=(value,)))
            _free(graph, value, tag, "")
        graph.output(tuple(outputs))
        module = fx.GraphModule({}, graph)
        before = str(graph)
        vlm_reuse.coalesce_vision_weights(module)
        self.assertEqual(str(module.graph), before)

    def test_mutable_view_keeps_separate_reads(self) -> None:
        """A write through a view prevents sharing the corresponding projection."""
        graph = fx.Graph()
        params = [graph.placeholder(f"p{i}") for i in range(2)]
        outputs = []
        for i, shard in enumerate(params):
            tag = f"model.vision.blocks.{i}.projection.weight"
            weight = _read(graph, shard, tag, "")
            view = graph.call_function(torch.ops.aten.t.default, args=(weight,))
            graph.call_function(torch.ops.aten.zero_.default, args=(view,))
            outputs.append(graph.call_function(torch.ops.aten.clone.default, args=(weight,)))
            _free(graph, weight, tag, "")
        graph.output(tuple(outputs))
        module = fx.GraphModule({}, graph)
        before = str(graph)
        vlm_reuse.coalesce_vision_weights(module)
        self.assertEqual(str(module.graph), before)

    def test_recipe_projection(self) -> None:
        """Check that the native YAML reaches the compiler and swap runtime."""
        path = Path(__file__).resolve().parents[3] / "hyper_parallel/compile/examples/dsv41_graph/train_vlm.yaml"
        config = load_training_config(path)
        passes = build_pass_config_from_trainer_config(config)
        self.assertTrue(config.compile.selects_graph_compiler())
        self.assertTrue(passes.fsdp_bucketing and passes.fsdp_vlm_reuse)
        self.assertEqual(passes.fsdp_prefetch_depth, 8)
        self.assertTrue(config.optimizer.swap.prefetch_packed)
        self.assertTrue(config.compile.dynamic)
        self.assertIsNone(config.compile.dynamic_arg_dims)
        self.assertFalse(CompileConfig().fsdp_vlm_reuse)
        with self.assertRaisesRegex(ValueError, "fsdp_prefetch_depth"):
            CompileConfig(fsdp_prefetch_depth=-1)
