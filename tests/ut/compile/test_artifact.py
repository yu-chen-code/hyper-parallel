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
"""Static local GraphCompiler artifact tests, including the live optimizer path."""

from copy import deepcopy
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from hyper_parallel.compile import GraphCompiler, PassConfig
from hyper_parallel.compile.passes.pipeline import PassPipeline
from hyper_parallel.compile.tracer.graph_tracer import run_traced_graph


class _Regressor(nn.Module):
    factor = 2

    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(3, 3)
        self.register_buffer("offset", torch.randn(3), persistent=False)
        self.frozen = nn.Parameter(torch.randn(3), requires_grad=False)
        self.unused = nn.Parameter(torch.randn(3))
        self.scale = 0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the regression output for the current batch."""
        return (self.layer(x) + self.offset + self.frozen) * self.scale * self.factor


class _Tied(nn.Module):
    def __init__(self, tied=True):
        super().__init__()
        self.left = nn.Linear(3, 3, bias=False)
        self.right = nn.Linear(3, 3, bias=False)
        if tied:
            self.right.weight = self.left.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the regression output for the current batch."""
        return self.left(x) + self.right(x)


def _train(model, x, batch):
    target, weight = batch["target"]
    loss = (model(x) - target).square().mean()
    return loss * weight, {"mse": loss.detach()}


def _compiler(model=None, train=_train, **options):
    return GraphCompiler(model if model is not None else _Regressor(), train, device=torch.device("cpu"), **options)


def _batch():
    return {"x": torch.randn(2, 3), "batch": {"target": (torch.randn(2, 3), 0.5)}}


def _write_payload(path, payload):
    body = json.dumps(payload).encode()
    path.write_bytes(hashlib.sha256(body).hexdigest().encode() + b"\n" + body)


class _Scaling:
    factor = 2.0

    def scale(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the inherited scaling factor."""
        return x * self.factor


class _StaticLayer(nn.Module, _Scaling):
    def __init__(self, value, shared=True):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([value]))
        self.feature_hooks = None
        self.left = [1]
        self.right = self.left if shared else [1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the regression output for the current batch."""
        value = self.scale(x * self.weight)
        if self.feature_hooks is not None:
            value = -value
        return value if self.left is self.right else value * 3


class _ConstantLayer(_StaticLayer):
    def __init__(self, value, shared):
        super().__init__(value)
        literal = next(v for v in self.forward.__code__.co_consts if v == "training branch")
        self.label = literal if shared else "".join([literal, ""])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the regression output for the current batch."""
        local = "training branch"
        return self.weight * x * (1 if self.label is local else -1)


class _TextLayer(_StaticLayer):
    def __init__(self, value, shared=True):
        super().__init__(value)
        self.left = "".join(["训练", "分支"])
        self.right = self.left if shared else "".join(["训练", "分支"])
        self.label = "\U0001f600"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the regression output for the current batch."""
        multiplier = 2 if self.left is self.right else 5
        return self.weight * x * multiplier * len(self.label)


def _reduce(x):
    return x.sum()


_reduce.coefficient = 0.5


def _scaled_loss(model, x):
    return _reduce(model(x)) * _reduce.coefficient


class TestStaticDependencies(unittest.TestCase):
    """A changed static branch must be detected before a live gradient is written."""

    def setUp(self) -> None:
        """Keep each artifact isolated until the test and its subtests finish."""
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.path = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "graph.hpg"
        self.inputs = {"x": torch.tensor([1.0, 3.0])}

    def _load_unchanged(self, shared=True):
        _compiler(_StaticLayer(2.0, shared), _scaled_loss).compile_and_save(self.path, **self.inputs)
        compiler = _compiler(_StaticLayer(5.0, shared), _scaled_loss)
        self.assertTrue(compiler.load(self.path, self.inputs, trusted=True).hit)
        self.original = self._assert_training(compiler)
        compiler.model.zero_grad(set_to_none=True)
        return compiler

    def _assert_training(self, compiler):
        weight = compiler.model.weight
        expected = _scaled_loss(compiler.model, **self.inputs)
        gradient, = torch.autograd.grad(expected, weight)
        loss, _ = compiler.forward_backward(**self.inputs)
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(weight.grad, gradient)
        self.assertNotEqual(gradient.item(), 0.0)
        return loss

    def _assert_changed(self, loaded, reason="model"):
        fresh = _compiler(deepcopy(loaded.model), _scaled_loss)
        with self.subTest(stage="load"):
            miss = fresh.load(self.path, self.inputs, trusted=True)
            self.assertFalse(miss.hit)
            self.assertIn(reason, miss.reason)
            self.assertFalse(fresh.is_compiled)
            self.assertIsNone(fresh.model.weight.grad)
            optimizer = torch.optim.SGD(fresh.model.parameters(), lr=0.1)
            before = fresh.model.weight.detach().clone()
            fresh.compile(**self.inputs)
            current = self._assert_training(fresh)
            self.assertFalse(torch.equal(self.original, current))
            optimizer.step()
            self.assertFalse(torch.equal(before, fresh.model.weight))
        with self.subTest(stage="replay"):
            with patch.object(loaded.joint_graph.graph_module, "forward", side_effect=AssertionError) as run:
                with self.assertRaisesRegex(ValueError, reason):
                    loaded.forward_backward(**self.inputs)
                run.assert_not_called()
            self.assertIsNone(loaded.model.weight.grad)

    def test_mixin_after_module_in_mro(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Change an inherited attribute or method after nn.Module in the MRO.
        Expectation: Both loading and replay detect the change.
        """
        loaded = self._load_unchanged()
        for name, value in (("factor", 4.0), ("scale", lambda self, x: -x)):
            with self.subTest(member=name), patch.object(_Scaling, name, value):
                self._assert_changed(loaded)

    def test_ordinary_hooks_suffix_is_static_state(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Replace a user attribute ending in _hooks with another false value.
        Expectation: The changed branch invalidates the graph.
        """
        loaded = self._load_unchanged()
        loaded.model.feature_hooks = False
        self._assert_changed(loaded)

    def test_registered_hook_still_rejected(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Register a forward hook on a loaded module.
        Expectation: Both entry points reject execution with the added hook.
        """
        loaded = self._load_unchanged()
        with loaded.model.register_forward_hook(lambda module, args, output: -output):
            fresh = _compiler(loaded.model, _scaled_loss)
            with self.assertRaisesRegex(ValueError, "module hooks"):
                fresh.load(self.path, self.inputs, trusted=True)
            with self.assertRaisesRegex(ValueError, "module hooks"):
                loaded.forward_backward(**self.inputs)
            self.assertIsNone(loaded.model.weight.grad)

    def test_parameter_gradient_hooks(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Attach gradient and post-accumulate hooks to a parameter.
        Expectation: No artifact bypasses a registered hook.
        """
        _compiler(_StaticLayer(2.0), _scaled_loss).compile_and_save(self.path, **self.inputs)
        for post in (False, True):
            with self.subTest(post_accumulate=post):
                reference = _StaticLayer(5.0)
                calls = []
                optimizer = torch.optim.SGD(reference.parameters(), lr=0.125)
                baseline, = torch.autograd.grad(_scaled_loss(reference, **self.inputs), reference.weight)
                with self._attach_hook(reference.weight, post, calls):
                    _scaled_loss(reference, **self.inputs).backward()
                    expected = 2 * baseline if post else -baseline
                    torch.testing.assert_close(reference.weight.grad, expected)
                    self.assertEqual(len(calls), 1)
                    optimizer.step()
                    torch.testing.assert_close(reference.weight, 5.0 - 0.125 * expected)
                for stage in ("save", "load", "replay"):
                    with self.subTest(stage=stage):
                        self._check_hook_rejection(stage, post)

    @staticmethod
    def _attach_hook(weight, post, calls):
        def _reverse(grad):
            calls.append(grad)
            return -grad

        def _double_grad(param):
            calls.append(param)
            param.grad.mul_(2)

        if post:
            return weight.register_post_accumulate_grad_hook(_double_grad)
        return weight.register_hook(_reverse)

    def _check_hook_rejection(self, stage, post):
        compiler = _compiler(_StaticLayer(5.0), _scaled_loss)
        if stage == "replay":
            self.assertTrue(compiler.load(self.path, self.inputs, trusted=True).hit)
        weight = compiler.model.weight
        destination = self.path.with_name("hook.hpg")
        calls = []
        with self._attach_hook(weight, post, calls), \
                patch("hyper_parallel.compile.compiler.trace_model_graph", side_effect=AssertionError), \
                patch("hyper_parallel.compile.artifact.load", side_effect=AssertionError), \
                patch("hyper_parallel.compile.compiler.run_traced_graph", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "gradient hook"):
                if stage == "save":
                    compiler.compile_and_save(destination, **self.inputs)
                elif stage == "load":
                    compiler.load(self.path, self.inputs, trusted=True)
                else:
                    compiler.forward_backward(**self.inputs)
            self.assertEqual(compiler.is_compiled, stage == "replay")
            self.assertFalse(destination.exists())
            self.assertIsNone(weight.grad)
            self.assertEqual(calls, [])
        if not compiler.is_compiled:
            self.assertTrue(compiler.load(self.path, self.inputs, trusted=True).hit)
        self._assert_training(compiler)

    def test_global_function_attribute(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Modify a scalar read from a referenced function.
        Expectation: The training function signature no longer matches.
        """
        loaded = self._load_unchanged()
        with patch.object(_reduce, "coefficient", 1.75):
            self._assert_changed(loaded, "train_fn")

    def test_unsupported_function_attribute(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Attach a nonliteral value to a helper.
        Expectation: Loading and replay reject the unsupported dependency.
        """
        loaded = self._load_unchanged()
        cycle = []
        cycle.append(cycle)
        for value in (object(), cycle):
            with self.subTest(kind=type(value)), patch.object(_reduce, "coefficient", value):
                fresh = _compiler(loaded.model, _scaled_loss)
                with self.assertRaisesRegex(ValueError, "static value"):
                    fresh.load(self.path, self.inputs, trusted=True)
                with self.assertRaisesRegex(ValueError, "static value"):
                    loaded.forward_backward(**self.inputs)
                self.assertIsNone(loaded.model.weight.grad)

    def test_membership_key_preserves_set_contents(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Change only the members of a constant set.
        Expectation: The training signature changes on load and replay.
        """
        def _loss(model, x, kind):
            return model(x).sum() * (2 if kind in {"train", "valid"} else -1)

        inputs = {**self.inputs, "kind": "train"}
        _compiler(_StaticLayer(2.0), _loss).compile_and_save(self.path, **inputs)
        loaded = _compiler(_StaticLayer(3.0), _loss)
        self.assertTrue(loaded.load(self.path, inputs, trusted=True).hit)
        # Change only the set. Keep the code location, bytecode and every other constant identical.
        code = _loss.__code__
        constants = tuple(frozenset({"other"}) if isinstance(c, frozenset) else c for c in code.co_consts)
        _loss.__code__ = code.replace(co_consts=constants)
        fresh = _compiler(_StaticLayer(3.0), _loss)
        self.assertIn("train_fn", fresh.load(self.path, inputs, trusted=True).reason)
        with self.assertRaisesRegex(ValueError, "train_fn"):
            loaded.forward_backward(**inputs)
        self.assertIsNone(loaded.model.weight.grad)

    def test_order_dependent_set_iteration_rejected(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Iterate over a constant set in the loss.
        Expectation: Compilation rejects hash-dependent control flow.
        """
        def _loss(model, x):
            factor = 1
            # A sequence would remove the hash-dependent iteration this test rejects.
            for tag in {"train", "valid"}:  # pylint: disable=use-sequence-for-iteration
                factor = factor * 2 if tag == "train" else factor + 1
            return model(x).sum() * factor

        with self.assertRaisesRegex(ValueError, "string membership"):
            _compiler(_StaticLayer(2.0), _loss).compile_and_save(self.path, **self.inputs)
        self.assertFalse(self.path.exists())

    def test_runtime_set_rejected_before_trace_or_restore(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Build a set from variables in the training function.
        Expectation: Hash-dependent branching is rejected before execution.
        """
        def _loss(model, x, key="train"):
            factor = 1
            # A sequence would remove the hash-dependent iteration this test rejects.
            for tag in {key, "valid", "test"}:  # pylint: disable=use-sequence-for-iteration
                factor = factor * 2 if tag == key else factor + 1
            return model(x).sum() * factor

        compiler = _compiler(_StaticLayer(2.0), _loss)
        with patch("hyper_parallel.compile.compiler.trace_model_graph", side_effect=AssertionError) as trace:
            with self.assertRaisesRegex(ValueError, "runtime set"):
                compiler.compile_and_save(self.path, **self.inputs)
            trace.assert_not_called()
        self.assertFalse(self.path.exists())
        with patch("hyper_parallel.compile.artifact.load", side_effect=AssertionError) as restore:
            with self.assertRaisesRegex(ValueError, "runtime set"):
                compiler.load(self.path, self.inputs, trusted=True)
            restore.assert_not_called()
        self.assertIsNone(compiler.model.weight.grad)

    def test_dictionary_view_set_operations(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Use dictionary views to derive a set during training.
        Expectation: Order-dependent computations are rejected before tracing.
        """
        def _key_intersection(model, x, a, b):
            scale = 0
            for key in a.keys() & b.keys():
                scale = scale * 10 + a[key]
            return model(x).sum() * scale

        def _item_union(model, x, a, b):
            scale = 0
            items = a.items
            for key, digit in items() | b.items():
                scale = scale * 10 + digit
            return model(x).sum() * scale

        inputs = dict(self.inputs, a={"train": 1, "valid": 2}, b={"valid": 2, "train": 1})
        for _loss in (_key_intersection, _item_union):
            with self.subTest(train=_loss.__name__):
                compiler = _compiler(_StaticLayer(2.0), _loss)
                with patch("hyper_parallel.compile.compiler.trace_model_graph", side_effect=AssertionError), \
                        patch("hyper_parallel.compile.artifact.load", side_effect=AssertionError):
                    with self.assertRaisesRegex(ValueError, "dictionary view"):
                        compiler.compile_and_save(self.path, **inputs)
                    with self.assertRaisesRegex(ValueError, "dictionary view"):
                        compiler.load(self.path, inputs, trusted=True)
                self.assertFalse(self.path.exists())
                self.assertFalse(compiler.is_compiled)
                self.assertIsNone(compiler.model.weight.grad)

    def test_nonpersistent_buffer_order(self) -> None:
        """Feature: Cross-process graph compatibility.
        Description: Derive the arithmetic order from an unordered set or a fixed pair of buffer names.
        Expectation: Only the fixed order can be saved and restored.
        """
        def _model():
            layer = nn.Linear(1, 1, bias=False)
            layer.register_buffer("multiplier", torch.tensor([2.0]), persistent=False)
            layer.register_buffer("offset", torch.tensor([1.0]), persistent=False)
            return layer

        def _unordered(model, x):
            y = model(x)
            for name in model._non_persistent_buffers_set:
                y = y * model.multiplier if name == "multiplier" else y + model.offset
            return y.square().sum()

        def _ordered(model, x):
            y = model(x)
            for name in ("multiplier", "offset"):
                y = y * model.multiplier if name == "multiplier" else y + model.offset
            return y.square().sum()

        inputs = {"x": torch.ones(1, 1)}
        _compiler(_model(), _ordered).compile_and_save(self.path, **inputs)
        loaded = _compiler(_model(), _ordered)
        self.assertTrue(loaded.load(self.path, inputs, trusted=True).hit)
        expected = _ordered(loaded.model, **inputs)
        grad, = torch.autograd.grad(expected, loaded.model.weight)
        loss, _ = loaded.forward_backward(**inputs)
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(loaded.model.weight.grad, grad)
        with patch("hyper_parallel.compile.compiler.trace_model_graph", side_effect=AssertionError), \
                patch("hyper_parallel.compile.artifact.load", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "buffer name set"):
                _compiler(_model(), _unordered).compile_and_save(self.path, **inputs)
            with self.assertRaisesRegex(ValueError, "buffer name set"):
                _compiler(_model(), _unordered).load(self.path, inputs, trusted=True)

    def test_constant_and_attribute_identity(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Share a static attribute with a code constant.
        Expectation: A change in object identity invalidates the previous branch.
        """
        shared, separate = _ConstantLayer(5.0, True), _ConstantLayer(5.0, False)
        self.assertEqual(shared.label, separate.label)
        self.assertIsNot(shared.label, separate.label)
        for model, sign in ((shared, 1), (separate, -1)):
            expected = _scaled_loss(model, **self.inputs)
            expected.backward()
            self.assertEqual(expected.item(), sign * 10.0)
            self.assertEqual(model.weight.grad.item(), sign * 2.0)
        for sharing in (True, False):
            with self.subTest(shared=sharing):
                _compiler(_ConstantLayer(2.0, sharing), _scaled_loss).compile_and_save(self.path, **self.inputs)
                loaded = _compiler(_ConstantLayer(5.0, sharing), _scaled_loss)
                self.assertTrue(loaded.load(self.path, self.inputs, trusted=True).hit)
                self.original = self._assert_training(loaded)
                loaded.model.zero_grad(set_to_none=True)
                loaded.model.label = separate.label if sharing else shared.label
                self._assert_changed(loaded)

    def test_scalar_identity_in_both_directions(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Tie or untie equal-valued scalars.
        Expectation: Identity-dependent control flow cannot reuse the old graph.
        """
        shared, separate = _TextLayer(5.0), _TextLayer(5.0, False)
        self.assertEqual(separate.left, separate.right)
        self.assertIsNot(separate.left, separate.right)
        self.assertIs(shared.left, shared.right)
        self.assertNotEqual(_scaled_loss(shared, **self.inputs).item(), _scaled_loss(separate, **self.inputs).item())
        for sharing in (True, False):
            with self.subTest(sharing=sharing):
                _compiler(_TextLayer(2.0, sharing), _scaled_loss).compile_and_save(self.path, **self.inputs)
                loaded = _compiler(_TextLayer(5.0, sharing), _scaled_loss)
                self.assertTrue(loaded.load(self.path, self.inputs, trusted=True).hit)
                self.original = self._assert_training(loaded)
                loaded.model.zero_grad(set_to_none=True)
                loaded.model.right = "".join(["训练", "分支"]) if sharing else loaded.model.left
                self._assert_changed(loaded)

    def test_surrogate_pair_differs_from_one_code_point(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Vary the code points in a static string.
        Expectation: Distinct Python values cannot collide in the signature.
        """
        def _loss(model, x, labels):
            return model(x).sum() * len(labels["中文"])

        single, pair = "\U0001f600", "\ud83d\ude00"
        inputs = {**self.inputs, "labels": {"中文": single, single: 1}}
        _compiler(_TextLayer(2.0), _loss).compile_and_save(self.path, **inputs)
        loaded = _compiler(_TextLayer(5.0), _loss)
        self.assertTrue(loaded.load(self.path, inputs, trusted=True).hit)
        expected = _loss(loaded.model, **inputs)
        loss, _ = loaded.forward_backward(**inputs)
        torch.testing.assert_close(loss, expected)
        loaded.model.zero_grad(set_to_none=True)
        with patch.object(loaded.joint_graph.graph_module, "forward", side_effect=AssertionError) as run:
            for label, labels in ((pair, inputs["labels"]), (single, {"中文": pair, single: 1}),
                                  (single, {"中文": single, pair: 1}), (single, {"中文": "\ud83d"})):
                with self.subTest(label=ascii(label), labels=ascii(labels)):
                    loaded.model.label = label
                    bad = {**self.inputs, "labels": labels}
                    if pair in (label, labels["中文"]):
                        torch.testing.assert_close(_loss(loaded.model, **bad), 2 * expected)
                    fresh = _compiler(deepcopy(loaded.model), _loss)
                    with self.assertRaisesRegex(ValueError, "surrogate"):
                        fresh.load(self.path, bad, trusted=True)
                    with self.assertRaisesRegex(ValueError, "surrogate"):
                        loaded.forward_backward(**bad)
                    self.assertIsNone(fresh.model.weight.grad)
                    self.assertIsNone(loaded.model.weight.grad)
            run.assert_not_called()

    def test_loss_names_reject_surrogates_before_publish(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Return loss names containing surrogates.
        Expectation: No lossy mapping is published.
        """
        def _invalid(model, x):
            loss = model(x).sum()
            return loss, {"\ud83d\ude00": loss.detach()}

        def _collision(model, x):
            loss = model(x).sum()
            return loss, {"\U0001f600": loss.detach(), "\ud83d\ude00": -loss.detach()}

        for _loss in (_invalid, _collision):
            with self.subTest(name=_loss.__name__):
                compiler = _compiler(_StaticLayer(2.0), _loss)
                compiler.compile(**self.inputs)
                _, names = compiler.forward_backward(**self.inputs)
                self.assertIn("\ud83d\ude00", names)
                self.assertEqual(len(names), 2 if _loss is _collision else 1)
                compiler = _compiler(_StaticLayer(2.0), _loss)
                with self.assertRaisesRegex(ValueError, "surrogate code points"):
                    compiler.compile_and_save(self.path, **self.inputs)
                self.assertFalse(self.path.exists())
                self.assertFalse(compiler.is_compiled)
                self.assertIsNone(compiler.model.weight.grad)
                with self.assertRaisesRegex(RuntimeError, "only be called once"):
                    compiler.forward_backward(**self.inputs)

    def test_unicode_dictionary_keys_and_ordered_loss_names(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Round-trip multilingual loss keys and static dictionaries.
        Expectation: Output keys retain their original code points and order.
        """
        def _loss(model, x):
            y = model(x)
            return y.sum(), {"中文": y.mean().detach(), "\U0001f600": y.sum().detach()}

        model = _StaticLayer(3.0)
        model.options = {"\U0001f600": "训练"}
        source = _compiler(deepcopy(model), _loss)
        source.compile_and_save(self.path, **self.inputs)
        loaded = _compiler(model, _loss)
        self.assertTrue(loaded.load(self.path, self.inputs, trusted=True).hit)
        _, expected = _loss(model, **self.inputs)
        for compiler in (source, loaded):
            _, actual = compiler.forward_backward(**self.inputs)
            self.assertEqual(list(actual), list(expected))
            torch.testing.assert_close(actual, expected)
        model.zero_grad(set_to_none=True)
        model.options = {"\ud83d\ude00": "训练"}
        with self.assertRaisesRegex(ValueError, "surrogate"):
            _compiler(model, _loss).load(self.path, self.inputs, trusted=True)
        with self.assertRaisesRegex(ValueError, "surrogate"):
            loaded.forward_backward(**self.inputs)
        self.assertIsNone(model.weight.grad)

    def test_static_list_alias_both_directions(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Tie or untie two lists with identical contents.
        Expectation: The changed sharing invalidates the graph.
        """
        for shared in (True, False):
            with self.subTest(shared=shared):
                loaded = self._load_unchanged(shared=shared)
                model = loaded.model
                model.right = list(model.left) if shared else model.left
                self._assert_changed(loaded)


def _padded_loss(model, x, padding):
    del padding  # Exercise input limits independently of graph size.
    return model(x).sum()


class TestArtifactInputLimits(unittest.TestCase):
    """Limit the expanded pytree before constructing keys or flattening any user inputs."""

    def setUp(self) -> None:
        """Keep each artifact isolated until the test and its subtests finish."""
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.path = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "padded.hpg"
        self.x = torch.randn(2, 3)

    def _round_trip(self, padding):
        inputs = {"x": self.x, "padding": padding}
        _compiler(train=_padded_loss).compile_and_save(self.path, **inputs)
        loaded = _compiler(train=_padded_loss)
        self.assertTrue(loaded.load(self.path, inputs, trusted=True).hit)
        loss, _ = loaded.forward_backward(**inputs)
        torch.testing.assert_close(loss, loaded.model(self.x).sum())
        self.assertIsNotNone(loaded.model.layer.weight.grad)
        loaded.model.zero_grad(set_to_none=True)
        return loaded

    def test_expanded_input_limits_before_flatten(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Pass cyclic or oversized trees to artifact operations.
        Expectation: Limits are enforced before flattening or running the graph.
        """
        loaded = self._round_trip([])
        original = self.path.read_bytes()
        direct, indirect = [], []
        direct.append(direct)
        indirect.append({"cycle": (indirect,)})
        deep, leaves, empty = 0, 0, []
        for _ in range(32):
            deep = [deep]
        for _ in range(12):
            leaves, empty = [leaves, leaves], [empty, empty]
        expanded = torch.ones(1).expand(8192, 8192)
        cases = (
            ("self", direct, "yclic"), ("indirect", indirect, "yclic"), ("deep", deep, "depth"),
            ("slots", [0] * 251, "count"), ("shared leaves", leaves, "count"),
            ("empty", [[]] * 1022, "visit"), ("shared empty", empty, "visit"),
            ("tensor bytes", expanded, "size"), ("rank", torch.ones([1] * 9), "rank"),
        )
        for name, padding, reason in cases:
            inputs = {"x": self.x, "padding": padding}
            for action in ("save", "load", "replay"):
                with self.subTest(case=name, action=action):
                    compiler = loaded if action == "replay" else _compiler(train=_padded_loss)
                    with patch("hyper_parallel.compile.artifact_guards._input_key", side_effect=AssertionError), \
                            patch("hyper_parallel.compile.artifact_guards.tree_flatten", side_effect=AssertionError), \
                            patch("hyper_parallel.compile.compiler.trace_model_graph", side_effect=AssertionError), \
                            patch("hyper_parallel.compile.artifact.load", side_effect=AssertionError), \
                            patch.object(loaded.joint_graph.graph_module, "forward", side_effect=AssertionError):
                        with self.assertRaisesRegex(ValueError, reason):
                            if action == "save":
                                compiler.compile_and_save(self.path, **inputs)
                            elif action == "load":
                                compiler.load(self.path, inputs, trusted=True)
                            else:
                                compiler.forward_backward(**inputs)
                    self.assertIsNone(compiler.model.layer.weight.grad)
                    self.assertEqual(self.path.read_bytes(), original)

    def test_inputs_at_boundaries(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Exercise input trees at the supported limits.
        Expectation: Valid boundary inputs can be restored.
        """
        deep = 0
        for _ in range(31):
            deep = [deep]
        # Five distinct state tensors, x and 250 leaves fill all 256 slots.
        # The keyword root, x, padding and 1021 empty lists consume 1024 visits.
        for name, padding in (("below", [0] * 249), ("slots", [0] * 250),
                              ("depth", deep), ("visits", [[]] * 1021)):
            with self.subTest(case=name):
                self._round_trip(padding)

    def test_legal_shared_input_preserves_tensor_aliases(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Share a nested input within the expansion budget.
        Expectation: Aliasing is checked on restore and replay.
        """
        item = [self.x]
        loaded = self._round_trip([item, item])
        current = self.x + 1.0
        shared = [current]
        loss, _ = loaded.forward_backward(x=current, padding=[shared, shared])
        torch.testing.assert_close(loss, loaded.model(current).sum())
        loaded.model.zero_grad(set_to_none=True)
        for changed in ([shared, [current]], [[current.clone()]] * 2):
            with self.assertRaisesRegex(ValueError, "inputs"):
                loaded.forward_backward(x=current, padding=changed)
        self.assertIsNone(loaded.model.layer.weight.grad)

    def test_padding_identity_selects_training_branch(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Branch on whether nested input lists are the same object.
        Expectation: Training preserves the intended branch and guards sharing on reuse.
        """
        def _loss(model, x, padding):
            scale = 1 if padding[0] is padding[1] else -1
            return (model(x) * padding[1][0]).sum() * scale

        def _sample(x, shared):
            child = [x]
            return {"x": x, "padding": [child, child if shared else [x]]}

        for shared in (True, False):
            with self.subTest(shared=shared):
                inputs = _sample(torch.tensor([1.0, 2.0]), shared)
                current = _sample(torch.tensor([2.0, 3.0]), shared)
                source = _compiler(_StaticLayer(2.0), _loss)
                source.compile_and_save(self.path, **inputs)
                loaded = _compiler(_StaticLayer(5.0), _loss)
                self.assertTrue(loaded.load(self.path, current, trusted=True).hit)
                for compiler, batch in ((source, inputs), (loaded, current)):
                    reference = deepcopy(compiler.model)
                    expected = _loss(reference, **batch)
                    expected.backward()
                    self.assertEqual(expected.item() > 0, shared)
                    self.assertEqual(reference.weight.grad.item() > 0, shared)
                    loss, _ = compiler.forward_backward(**batch)
                    torch.testing.assert_close(loss, expected)
                    torch.testing.assert_close(compiler.model.weight.grad, reference.weight.grad)
                    torch.optim.SGD(compiler.model.parameters(), lr=0.125).step()
                    torch.testing.assert_close(compiler.model.weight, reference.weight - 0.125 * reference.weight.grad)
                changed = _sample(current["x"], not shared)
                direct = _sample(current["x"] + 1, shared)
                direct_loss, _, _ = run_traced_graph(loaded.joint_graph, loaded.model, direct)
                torch.testing.assert_close(direct_loss, _loss(loaded.model, **direct))
                with patch.object(loaded.joint_graph.graph_module, "forward", side_effect=AssertionError):
                    with self.assertRaisesRegex(ValueError, "container sharing"):
                        run_traced_graph(loaded.joint_graph, loaded.model, changed)
                fresh = _compiler(_StaticLayer(5.0), _loss)
                miss = fresh.load(self.path, changed, trusted=True)
                self.assertFalse(miss.hit)
                self.assertIn("inputs", miss.reason)
                loaded.model.zero_grad(set_to_none=True)
                with patch.object(loaded.joint_graph.graph_module, "forward", side_effect=AssertionError):
                    with self.assertRaisesRegex(ValueError, "inputs"):
                        loaded.forward_backward(**changed)
                self.assertIsNone(loaded.model.weight.grad)
                fresh.compile(**changed)
                expected = _loss(fresh.model, **changed)
                grad, = torch.autograd.grad(expected, fresh.model.weight)
                loss, _ = fresh.forward_backward(**changed)
                torch.testing.assert_close(loss, expected)
                torch.testing.assert_close(fresh.model.weight.grad, grad)
                fresh.model.zero_grad(set_to_none=True)
                with patch.object(fresh.joint_graph.graph_module, "forward", side_effect=AssertionError):
                    with self.assertRaisesRegex(ValueError, "container sharing"):
                        fresh.forward_backward(**current)
                self.assertIsNone(fresh.model.weight.grad)

    def test_sharing_across_keyword_arguments(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Use one nested child in two keyword arguments.
        Expectation: The restored model observes the same sharing as direct training.
        """
        def _loss(model, x, first, second):
            scale = 2 if first["part"] is second[0] else 3
            return model(x + first["part"][0]).sum() * scale

        for wrap in (list, tuple):
            with self.subTest(container=wrap):
                child = wrap([self.x])
                inputs = {"x": self.x, "first": {"part": child}, "second": (child,)}
                _compiler(_StaticLayer(2.0), _loss).compile_and_save(self.path, **inputs)
                loaded = _compiler(_StaticLayer(3.0), _loss)
                self.assertTrue(loaded.load(self.path, inputs, trusted=True).hit)
                expected = _loss(loaded.model, **inputs)
                grad, = torch.autograd.grad(expected, loaded.model.weight)
                loss, _ = loaded.forward_backward(**inputs)
                torch.testing.assert_close(loss, expected)
                torch.testing.assert_close(loaded.model.weight.grad, grad)

    def test_input_container_shared_with_static_dependencies(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Tie an input container to a module or training dependency.
        Expectation: Unsafe cross-boundary sharing fails before tracing or execution.
        """
        closed = [7, 11]

        def _attribute(model, x, first, second):
            return model(x).sum() * (2 if first is second and first[0] is model.marker else -1)

        def _default(model, x, first, second, marker=(7, 11)):
            return model(x).sum() * (2 if first is second and first[0] is marker else -1)

        def _constant(model, x, first, second):
            marker = (7, 11)
            return model(x).sum() * (2 if first is second and first[0] is marker else -1)

        def _closure(model, x, first, second):
            return model(x).sum() * (2 if first is second and first[0] is closed else -1)

        token = next(item for item in _constant.__code__.co_consts if isinstance(item, tuple))
        for _loss, marker in ((_attribute, [7, 11]), (_attribute, {"left": 7, "right": 11}),
                              (_default, _default.__defaults__[0]), (_constant, token), (_closure, closed)):
            with self.subTest(dependency=_loss.__name__, container=type(marker).__name__):
                model = _StaticLayer(3.0)
                if _loss is _attribute:
                    model.marker = marker
                independent = tuple(list(marker)) if isinstance(marker, tuple) else marker.copy()
                self.assertEqual(independent, marker)
                self.assertIsNot(independent, marker)
                pair, linked = (independent,), (marker,)
                inputs = {"x": torch.ones(2), "first": pair, "second": pair}
                changed = {"x": inputs["x"], "first": linked, "second": linked}
                torch.testing.assert_close(_loss(model, **changed), -2 * _loss(model, **inputs))
                _compiler(model, _loss).compile_and_save(self.path, **inputs)
                original = self.path.read_bytes()
                loaded = _compiler(model, _loss)
                self.assertTrue(loaded.load(self.path, inputs, trusted=True).hit)
                with patch("hyper_parallel.compile.compiler.trace_model_graph", side_effect=AssertionError), \
                        patch("hyper_parallel.compile.artifact.load", side_effect=AssertionError), \
                        patch.object(loaded.joint_graph.graph_module, "forward", side_effect=AssertionError):
                    with self.assertRaisesRegex(ValueError, "input container.*static"):
                        _compiler(model, _loss).compile_and_save(self.path, **changed)
                    with self.assertRaisesRegex(ValueError, "input container.*static"):
                        _compiler(model, _loss).load(self.path, changed, trusted=True)
                    with self.assertRaisesRegex(ValueError, "input container.*static"):
                        loaded.forward_backward(**changed)
                self.assertEqual(self.path.read_bytes(), original)
                self.assertIsNone(model.weight.grad)
                loss, _ = loaded.forward_backward(**inputs)
                torch.testing.assert_close(loss, _loss(model, **inputs))

    def test_input_logical_bytes_include_state_and_repeated_views(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Count repeated expanded views and model state.
        Expectation: The logical byte limit applies before file access.
        """
        compiler = _compiler(train=_padded_loss)
        state = [*compiler.model.parameters(), *compiler.model.buffers()]
        available = (256 << 20) // self.x.element_size() - sum(t.numel() for t in state) - self.x.numel()
        # Back the entire sample with one scalar. A missing file stops the check before graph creation.
        base = self.x.new_ones(1)
        view = base.expand(8192, 4095)
        rest = available - 2 * view.numel()
        for delta in (-1, 0, 1):
            with self.subTest(elements_above_limit=delta):
                inputs = {"x": self.x, "padding": [view, view, base.expand(rest + delta)]}
                if delta > 0:
                    with self.assertRaisesRegex(ValueError, "input size limit"):
                        compiler.load(self.path, inputs, trusted=True)
                else:
                    miss = compiler.load(self.path, inputs, trusted=True)
                    self.assertFalse(miss.hit)
                    self.assertEqual(miss.reason, "missing artifact")
                self.assertFalse(compiler.is_compiled)


class TestArtifactRandomState(unittest.TestCase):
    """Artifact preparation and initialization share the ordinary compile RNG contract."""

    def setUp(self) -> None:
        """Keep each artifact isolated until the test and its subtests finish."""
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.path = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "graph.hpg"
        self.addCleanup(random.setstate, random.getstate())
        self.inputs = _batch()
        _compiler().compile_and_save(self.path, **self.inputs)
        self.calls = []

    def _with_callbacks(self, fail=None):
        compiler = _compiler()

        def _callback(name):
            self.calls.append(name)
            random.random()
            if name == fail:
                raise RuntimeError(f"{name} failed")

        compiler.set_pytree_pre_hook(lambda: _callback("prepare"))
        compiler.add_post_compile_hook(lambda: _callback("initialize"))
        compiler.add_post_compile_hook(lambda: _callback("last"))
        return compiler

    def _run(self, compiler, action):
        if action == "save":
            compiler.compile_and_save(self.path, **self.inputs)
        elif action == "hit":
            self.assertTrue(compiler.load(self.path, self.inputs, trusted=True).hit)
        else:
            compiler.compile(**self.inputs)

    def test_callbacks_preserve_rng(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Consume Python random numbers during initialization.
        Expectation: Both artifact operations preserve the caller's random state.
        """
        for action in ("compile", "save", "hit"):
            with self.subTest(action=action):
                self.calls.clear()
                compiler = self._with_callbacks()
                before = random.getstate()
                self._run(compiler, action)
                self.assertEqual(random.getstate(), before)
                self.assertEqual(self.calls, ["prepare", "initialize", "last"])
                compiler.forward_backward(**self.inputs)
                self.assertEqual(self.calls, ["prepare", "initialize", "last"])

    def test_miss_then_cold_compile_preserves_rng(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Recompile on a cache miss with callbacks.
        Expectation: The random state remains unchanged.
        """
        compiler = self._with_callbacks()
        compiler.model.scale = 0.125
        before = random.getstate()
        self.assertFalse(compiler.load(self.path, self.inputs, trusted=True).hit)
        self.assertEqual(random.getstate(), before)
        self.assertEqual(self.calls, ["prepare"])
        random.random()
        before = random.getstate()
        compiler.compile(**self.inputs)
        self.assertEqual(random.getstate(), before)
        self.assertEqual(self.calls, ["prepare", "initialize", "last"])
        compiler.forward_backward(**self.inputs)
        self.assertIsNotNone(compiler.model.layer.weight.grad)

    def test_callback_failure_restores_rng_and_blocks_execution(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Raise in a preparation or initialization callback.
        Expectation: Random state is restored and replay stays disabled.
        """
        for action in ("save", "hit"):
            callbacks = ["prepare", "initialize", "last"]
            for index, fail in enumerate(callbacks):
                with self.subTest(action=action, fail=fail):
                    self.calls.clear()
                    compiler = self._with_callbacks(fail)
                    before = random.getstate()
                    with self.assertRaisesRegex(RuntimeError, f"{fail} failed"):
                        self._run(compiler, action)
                    self.assertEqual(random.getstate(), before)
                    with patch.object(compiler, "_run_graph", side_effect=AssertionError) as run:
                        with self.assertRaisesRegex(RuntimeError, "initialization failed|only be called once"):
                            compiler.forward_backward(**self.inputs)
                        run.assert_not_called()
                    self.assertEqual(self.calls, callbacks[:index + 1])
                    self.assertIsNone(compiler.model.layer.weight.grad)
                    self.assertEqual(random.getstate(), before)

    def test_restore_rechecks_after_initialization(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Change a static dependency during initialization.
        Expectation: Restoration cannot report a usable graph.
        """
        for change, reason in (("scale", "model"), ("eval", "model"), ("overlap", "config")):
            with self.subTest(change=change):
                self.calls.clear()
                compiler = self._with_callbacks()

                def _mutate():
                    random.random()
                    self.calls.append(change)
                    if change == "scale":
                        compiler.model.scale = 3.0
                    elif change == "eval":
                        compiler.model.eval()
                    else:
                        compiler.pass_config.enable_overlap = False

                compiler.add_post_compile_hook(_mutate)
                before = random.getstate()
                with self.assertRaisesRegex(RuntimeError, f"initialization failed.*{reason}"):
                    compiler.load(self.path, self.inputs, trusted=True)
                self.assertEqual(random.getstate(), before)
                self.assertFalse(compiler.is_compiled)
                with patch.object(compiler, "_run_graph", side_effect=AssertionError):
                    with self.assertRaisesRegex(RuntimeError, "initialization failed"):
                        compiler.forward_backward(**self.inputs)
                with self.assertRaisesRegex(RuntimeError, "only be called once"):
                    compiler.compile(**self.inputs)
                self.assertEqual(self.calls, ["prepare", "initialize", "last", change])
                self.assertTrue(all(p.grad is None for p in compiler.model.parameters()))

    def test_restore_live_values_matches_independent_compile(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Restore live tensor values from an initialization hook.
        Expectation: The update matches an independently compiled model.
        """
        loaded = self._with_callbacks()
        cold = _compiler(deepcopy(loaded.model))
        current = loaded.model.layer.weight
        optimizer = torch.optim.SGD(loaded.model.parameters(), lr=0.1)
        reference = torch.optim.SGD(cold.model.parameters(), lr=0.1)
        with torch.no_grad():
            cold.model.layer.weight.fill_(0.125)
            cold.model.offset.fill_(1.25)

        def _restore():
            self.calls.append("restore")
            random.random()
            with torch.no_grad():
                current.copy_(cold.model.layer.weight)
                loaded.model.offset.copy_(cold.model.offset)

        loaded.add_post_compile_hook(_restore)
        before = random.getstate()
        self.assertTrue(loaded.load(self.path, self.inputs, trusted=True).hit)
        self.assertEqual(random.getstate(), before)
        self.assertIs(loaded.model.layer.weight, current)
        self.assertIsNone(current.grad)
        torch.testing.assert_close(loaded.model.offset, cold.model.offset)
        cold.compile(**self.inputs)
        expected, _ = cold.forward_backward(**self.inputs)
        loss, _ = loaded.forward_backward(**self.inputs)
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(current.grad, cold.model.layer.weight.grad)
        initial = current.detach().clone()
        reference.step()
        optimizer.step()
        self.assertFalse(torch.equal(current, initial))
        torch.testing.assert_close(current, cold.model.layer.weight)
        with self.assertRaisesRegex(RuntimeError, "only be called once"):
            loaded.compile(**self.inputs)
        self.assertEqual(self.calls, ["prepare", "initialize", "last", "restore"])


class TestArtifact(unittest.TestCase):
    """All tests use the final joint FX graph from the real CPU pipeline."""

    def setUp(self) -> None:
        """Keep each artifact isolated until the test and its subtests finish."""
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.path = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "train.hpg"
        self.inputs = _batch()

    def _save(self):
        compiler = _compiler()
        self.assertEqual(compiler.compile_and_save(self.path, **self.inputs), self.path)
        self.assertTrue(self.path.is_file())
        return compiler

    def test_load_live_state_and_accumulate(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Bind new parameters and buffers without tracing.
        Expectation: Gradients accumulate and optimizer steps update live weights.
        """
        source = self._save()
        compiler = _compiler()
        model = compiler.model
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        before = model.layer.weight.detach().clone()
        self.assertFalse(torch.equal(before, source.model.layer.weight))
        with patch("hyper_parallel.compile.compiler.trace_model_graph", side_effect=AssertionError), \
                patch.object(PassPipeline, "run", side_effect=AssertionError):
            self.assertTrue(compiler.load(self.path, self.inputs, trusted=True).hit)
            self.assertEqual(compiler.parameter_shapes, source.parameter_shapes)
            torch.testing.assert_close(model.layer.weight, before)
            for _ in range(2):
                inputs = _batch()
                expected, metrics = _train(model, **inputs)
                grads = torch.autograd.grad(expected, tuple(model.layer.parameters()))
                for count in (1, 2):
                    loss, result = compiler.forward_backward(**inputs)
                    torch.testing.assert_close(loss, expected)
                    torch.testing.assert_close(result["mse"], metrics["mse"])
                    for parameter, grad in zip(model.layer.parameters(), grads):
                        torch.testing.assert_close(parameter.grad, grad * count)
                    self.assertIsNone(model.frozen.grad)
                    self.assertIsNone(model.unused.grad)
                optimizer.step()
                optimizer.zero_grad()
                model.offset.add_(1)
            self.assertFalse(torch.equal(before, model.layer.weight))

    def test_restore_after_producer_exits(self) -> None:
        """Feature: Cross-process artifact reuse.
        Description: Create the file in an independent Python process, then bind a new model.
        Expectation: The restored graph updates live parameters without re-running the tracer or passes.
        """
        writer = """
import sys
import torch
from tests.ut.compile.test_artifact import _batch, _compiler

torch.manual_seed(1712)
compiler = _compiler()
with torch.no_grad():
    compiler.model.layer.weight.zero_()
compiler.compile_and_save(sys.argv[1], **_batch())
"""
        subprocess.run([sys.executable, "-B", "-c", writer, str(self.path)], check=True, timeout=180,
                       cwd=Path(__file__).resolve().parents[3])
        compiler = _compiler()
        layer = compiler.model.layer
        optimizer = torch.optim.SGD(layer.parameters(), lr=0.05)
        before = layer.weight.detach().clone()
        self.assertGreater(before.abs().max().item(), 0)
        expected, _ = _train(compiler.model, **self.inputs)
        grad, = torch.autograd.grad(expected, layer.weight)
        with patch("hyper_parallel.compile.compiler.trace_model_graph", side_effect=AssertionError), \
                patch.object(PassPipeline, "run", side_effect=AssertionError):
            result = compiler.load(self.path, self.inputs, trusted=True)
            self.assertTrue(result.hit, result.reason)
            loss, _ = compiler.forward_backward(**self.inputs)
            optimizer.step()
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(layer.weight.grad, grad)
        torch.testing.assert_close(layer.weight, before - 0.05 * grad)
        self.assertFalse(torch.equal(layer.weight, before))

    def test_miss_then_compile_once(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Rebuild a missing or incompatible graph.
        Expectation: One compilation succeeds and reuse of the same compiler is rejected.
        """
        compiler = _compiler()
        missing = compiler.load(self.path, self.inputs, trusted=True)
        self.assertFalse(missing.hit)
        self.assertIn("missing", missing.reason)
        self._save()
        compiler.model.scale = -1.0
        miss = compiler.load(self.path, self.inputs, trusted=True)
        self.assertFalse(miss.hit)
        self.assertIn("model", miss.reason)
        self.assertFalse(compiler.is_compiled)
        before = compiler.model.layer.weight.detach().clone()
        optimizer = torch.optim.SGD(compiler.model.parameters(), lr=0.1)
        expected, _ = _train(compiler.model, **self.inputs)
        compiler.compile(**self.inputs)
        loss, _ = compiler.forward_backward(**self.inputs)
        torch.testing.assert_close(loss, expected)
        optimizer.step()
        self.assertFalse(torch.equal(before, compiler.model.layer.weight))
        with self.assertRaisesRegex(RuntimeError, "only be called once"):
            compiler.load(self.path, self.inputs, trusted=True)
        with self.assertRaisesRegex(RuntimeError, "only be called once"):
            compiler.compile_and_save(self.path, **self.inputs)

    def test_tied_gradient_and_alias_change(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Save and restore a shared weight.
        Expectation: The gradient is counted once and untying the weight invalidates the graph.
        """
        _compiler(_Tied()).compile_and_save(self.path, **self.inputs)
        model = _Tied()
        compiler = _compiler(model)
        self.assertTrue(compiler.load(self.path, self.inputs, trusted=True).hit)
        self.assertEqual(compiler.joint_graph.state_fqns, ["left.weight"])
        expected, _ = _train(model, **self.inputs)
        grad, = torch.autograd.grad(expected, model.left.weight)
        compiler.forward_backward(**self.inputs)
        torch.testing.assert_close(model.left.weight.grad, grad)
        untied = _compiler(_Tied(tied=False))
        self.assertFalse(untied.load(self.path, self.inputs, trusted=True).hit)
        model.right.weight = nn.Parameter(model.left.weight.detach().clone())
        with self.assertRaisesRegex(ValueError, "state"):
            compiler.forward_backward(**self.inputs)

    def test_default_lazy_path_has_no_io(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Run the original lazy training path.
        Expectation: No artifact I/O occurs.
        """
        compiler = _compiler()
        with patch("hyper_parallel.compile.artifact.load", side_effect=AssertionError), \
                patch("hyper_parallel.compile.artifact.save", side_effect=AssertionError):
            compiler.forward_backward(**self.inputs)
            self.assertTrue(compiler.is_compiled)
            self.assertIsNotNone(compiler.model.layer.weight.grad)
            with self.assertRaisesRegex(RuntimeError, "only be called once"):
                compiler.load(self.path, self.inputs, trusted=True)
        self.assertFalse(self.path.exists())

    def test_function_dependencies(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Change default arguments, closures or referenced functions.
        Expectation: Stale computations cannot be restored.
        """
        factor = 0.75

        def _loss(model, x, batch, bias=1.0):
            return _train(model, x, batch)[0] * factor + bias

        _compiler(train=_loss).compile_and_save(self.path, **self.inputs)
        factor = -0.75
        self.assertIn("train_fn", _compiler(train=_loss).load(self.path, self.inputs, trusted=True).reason)
        factor = 0.75
        _loss.__defaults__ = (2.0,)
        self.assertFalse(_compiler(train=_loss).load(self.path, self.inputs, trusted=True).hit)
        _loss.__defaults__ = (1.0,)
        with patch(f"{__name__}._train", lambda model, x, batch: (model(x).sum(), {})):
            self.assertFalse(_compiler(train=_loss).load(self.path, self.inputs, trusted=True).hit)
        model = _Regressor()
        model.opaque = object()
        with self.assertRaisesRegex(ValueError, "static value"):
            _compiler(model).load(self.path, self.inputs, trusted=True)

        def _runtime_state(model, x, batch):
            return _train(model, x, batch)[0] * torch.initial_seed()

        with self.assertRaisesRegex(ValueError, "Torch dependency"):
            _compiler(train=_runtime_state).load(self.path, self.inputs, trusted=True)

    def test_dense_modules_and_functional_loss(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Replay a dense network with functional MSE.
        Expectation: Loss and gradients match eager execution.
        """
        def _loss(model, x, target):
            return torch.nn.functional.mse_loss(model(x), target)

        def _new_model():
            return nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 3))

        inputs = {"x": torch.randn(2, 3), "target": torch.randn(2, 3)}
        _compiler(_new_model(), _loss).compile_and_save(self.path, **inputs)
        model = _new_model()
        compiler = _compiler(model, _loss)
        self.assertTrue(compiler.load(self.path, inputs, trusted=True).hit)
        actual, metrics = compiler.forward_backward(**inputs)
        self.assertEqual(metrics, {})
        expected = _loss(model, **inputs)
        torch.testing.assert_close(actual, expected)
        for parameter, grad in zip(model.parameters(), torch.autograd.grad(expected, tuple(model.parameters()))):
            torch.testing.assert_close(parameter.grad, grad)

    def test_failed_pipeline_blocks_load(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Attempt to restore after a failing pass.
        Expectation: The potentially mutated compiler cannot be reused.
        """
        self._save()
        compiler = _compiler()
        with patch.object(PassPipeline, "run", side_effect=RuntimeError("pass failed")):
            with self.assertRaisesRegex(RuntimeError, "pass failed"):
                compiler.compile(**self.inputs)
        with self.assertRaisesRegex(RuntimeError, "only be called once"):
            compiler.load(self.path, self.inputs, trusted=True)
        self.assertFalse(compiler.is_compiled)

    def test_behavior_and_configuration_misses(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Vary model behavior, state or configuration.
        Expectation: The mismatch identifies the affected contract.
        """
        self._save()
        model = _Regressor()
        model.eval()
        frozen = _Regressor()
        frozen.layer.bias.requires_grad_(False)
        structural = _Regressor()
        structural.offset = torch.randn(1, 3)
        for compiler, key in (
            (_compiler(model), "model"),
            (_compiler(frozen), "state"),
            (_compiler(structural), "state"),
            (_compiler(train=lambda model, x, batch: -_train(model, x, batch)[0]), "train_fn"),
            (_compiler(pass_config=PassConfig(enable_overlap=False)), "config"),
        ):
            with self.subTest(key=key):
                result = compiler.load(self.path, self.inputs, trusted=True)
                self.assertFalse(result.hit)
                self.assertIn(key, result.reason)
                self.assertFalse(compiler.is_compiled)

        def _changed_forward(self, x):
            return self.layer(x) - self.offset

        for attr, value in (("factor", 3), ("forward", _changed_forward)):
            with patch.object(_Regressor, attr, value):
                self.assertFalse(_compiler().load(self.path, self.inputs, trusted=True).hit)
        reordered = _Regressor()
        frozen = reordered.frozen
        del reordered.frozen
        reordered.frozen = frozen
        self.assertFalse(_compiler(reordered).load(self.path, self.inputs, trusted=True).hit)

    def test_input_contract_at_load_and_replay(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Vary tensor metadata, constants and nested input structure.
        Expectation: Incompatible inputs fail before gradients change.
        """
        self._save()
        loaded = _compiler()
        self.assertTrue(loaded.load(self.path, self.inputs, trusted=True).hit)
        self.assertIsNotNone(loaded.joint_graph.input_guards)
        x, batch = self.inputs.values()
        target, weight = batch["target"]
        for inputs in (
            {"other": x, "batch": batch},
            {"batch": batch, "x": x},
            {"x": x.double(), "batch": batch},
            {"x": x[:1], "batch": batch},
            {"x": x.t().contiguous().t(), "batch": batch},
            {"x": torch.randn(3, 3)[1:], "batch": batch},
            {"x": x, "batch": {"target": (x, weight)}},
            {"x": x, "batch": {"target": (target, 1.0)}},
            {"x": x, "batch": {"target": [target, weight]}},
            {"x": x.clone().requires_grad_(), "batch": batch},
        ):
            with self.subTest(keys=list(inputs)):
                self.assertFalse(_compiler().load(self.path, inputs, trusted=True).hit)
                with self.assertRaisesRegex(ValueError, "input"):
                    loaded.forward_backward(**inputs)
        self.assertIsNone(loaded.model.layer.weight.grad)
        guards = loaded.joint_graph.input_guards
        with patch.object(guards, "validate", wraps=guards.validate) as validate:
            loaded.forward_backward(**_batch())
            validate.assert_called_once()
        self.assertIsNotNone(loaded.model.layer.weight.grad)
        loaded.model.eval()
        with self.assertRaisesRegex(ValueError, "model"):
            loaded.forward_backward(**self.inputs)

    def test_hooks_and_lifecycle(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Register initialization and failing restore hooks.
        Expectation: Each hook runs once and initialization failures prevent execution.
        """
        self._save()
        compiler = _compiler()
        calls = []
        compiler.set_pytree_pre_hook(lambda: calls.append("pre"))

        def _restore():
            self.assertTrue(compiler.is_compiled)
            calls.append("post")
            compiler.model.offset.fill_(5)

        compiler.add_post_compile_hook(_restore)
        self.assertTrue(compiler.load(self.path, self.inputs, trusted=True).hit)
        self.assertEqual(calls, ["pre", "post"])
        expected, _ = _train(compiler.model, **self.inputs)
        loss, _ = compiler.forward_backward(**self.inputs)
        torch.testing.assert_close(loss, expected)
        self.assertEqual(calls, ["pre", "post"])
        with self.assertRaisesRegex(RuntimeError, "only be called once"):
            compiler.compile(**self.inputs)

        def _broken():
            raise RuntimeError("restore failed")

        compiler = _compiler()
        compiler.add_post_compile_hook(_broken)
        with self.assertRaisesRegex(RuntimeError, "restore failed"):
            compiler.load(self.path, self.inputs, trusted=True)
        with self.assertRaisesRegex(RuntimeError, "initialization failed"):
            compiler.forward_backward(**self.inputs)
        with self.assertRaisesRegex(RuntimeError, "only be called once"):
            compiler.load(self.path, self.inputs, trusted=True)
        self.assertIsNone(compiler.model.layer.weight.grad)

    def test_reject_unsupported_context(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Request distributed, dynamic or backend-specific graphs.
        Expectation: Unsupported configurations cannot produce a hit.
        """
        self._save()
        for compiler, reason in (
            (_compiler(dynamic=True), "dynamic"),
            (_compiler(mesh_context=object()), "parallel"),
            (_compiler(pass_config=PassConfig(fsdp_degree=2)), "parallel"),
            (_compiler(pass_config=PassConfig(pp_enabled=True)), "parallel"),
            (_compiler(pass_config=PassConfig(inductor_mode="full")), "backend"),
            (_compiler(pass_config=PassConfig(aclgraph_mode="static")), "backend"),
        ):
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError, reason):
                    compiler.load(self.path, self.inputs, trusted=True)
                with self.assertRaisesRegex(ValueError, reason):
                    compiler.compile_and_save(self.path, **self.inputs)
                self.assertFalse(compiler.is_compiled)
        with patch("hyper_parallel.compile.compiler.dist.is_initialized", return_value=True):
            with self.assertRaisesRegex(ValueError, "distributed"):
                _compiler().load(self.path, self.inputs, trusted=True)
        torch._dynamo.mark_dynamic(self.inputs["x"], 0)
        with self.assertRaisesRegex(ValueError, "dynamic"):
            _compiler().load(self.path, self.inputs, trusted=True)
        with self.assertRaisesRegex(ValueError, "dynamic"):
            _compiler().compile_and_save(self.path, **self.inputs)

    def test_reject_unsupported_tensors_and_replay_context(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Change tensor flags or execution context.
        Expectation: Execution fails before any gradients are accumulated.
        """
        self._save()
        compiler = _compiler()
        self.assertTrue(compiler.load(self.path, self.inputs, trusted=True).hit)
        for value in (self.inputs["x"].to_sparse(), torch.empty(2, 3, device="meta")):
            bad = {**self.inputs, "x": value}
            with self.assertRaisesRegex(ValueError, "strided CPU"):
                _compiler().load(self.path, bad, trusted=True)
            with self.assertRaisesRegex(ValueError, "strided CPU"):
                compiler.forward_backward(**bad)
        with patch("hyper_parallel.compile.compiler.dist.is_initialized", return_value=True):
            with self.assertRaisesRegex(ValueError, "distributed"):
                compiler.forward_backward(**self.inputs)
        with self.assertRaisesRegex(ValueError, "aliases"):
            compiler.forward_backward(**{**self.inputs, "x": compiler.model.layer.weight[:2]})
        torch._dynamo.mark_dynamic(self.inputs["x"], 0)
        with self.assertRaisesRegex(ValueError, "dynamic"):
            compiler.forward_backward(**self.inputs)
        self.assertIsNone(compiler.model.layer.weight.grad)

    def test_environment_and_version_diagnostics(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Change the format or runtime signature.
        Expectation: The loader reports which component mismatched.
        """
        self._save()
        payload = json.loads(self.path.read_bytes().split(b"\n", 1)[1])
        for key in ("hardware", "torch", "python", "compiler", "format"):
            with self.subTest(component=key):
                changed = {"environment": {**payload["environment"], key: "other"}}
                if key == "format":
                    changed = {"format": "other"}
                _write_payload(self.path, {**payload, **changed})
                compiler = _compiler()
                result = compiler.load(self.path, self.inputs, trusted=True)
                self.assertFalse(result.hit)
                self.assertIn(key, result.reason)
                self.assertFalse(compiler.is_compiled)

    def test_io_errors_and_atomic_replace(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Simulate write failure and broken files.
        Expectation: Existing artifacts survive and damaged files are rejected.
        """
        self._save()
        data = self.path.read_bytes()
        writer = _compiler()
        with patch("os.replace", side_effect=OSError("disk failure")):
            with self.assertRaisesRegex(OSError, "disk failure"):
                writer.compile_and_save(self.path, **self.inputs)
        self.assertFalse(writer.is_compiled)
        with self.assertRaisesRegex(RuntimeError, "only be called once"):
            writer.forward_backward(**self.inputs)
        self.assertEqual(self.path.read_bytes(), data)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        compiler = _compiler()
        with self.assertRaisesRegex(ValueError, "trusted"):
            compiler.load(self.path, self.inputs)
        for damaged in (b"", data[:-8], data + b"X", b"bad format"):
            self.path.write_bytes(damaged)
            with self.assertRaises(ValueError):
                compiler.load(self.path, self.inputs, trusted=True)
            self.assertFalse(compiler.is_compiled)
        with self.path.open("wb") as handle:
            handle.truncate(1024 * 1024 + 1)
        with self.assertRaisesRegex(ValueError, "size"):
            compiler.load(self.path, self.inputs, trusted=True)
        self.assertIsNone(compiler.model.layer.weight.grad)

    def test_reject_large_intermediate_before_real_execution(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Expand an intermediate beyond the logical size limit.
        Expectation: Validation rejects it before materialization.
        """
        self._save()
        payload = json.loads(self.path.read_bytes().split(b"\n", 1)[1])
        # Expanding a 3-element vector has no physical allocation. The following
        # clone would allocate 768 MiB if replay were allowed to start.
        payload["calls"] = [
            ["expand.default", [{"ref": 0}, [8192, 8192, 3]], {}],
            ["clone.default", [{"ref": len(payload["state"]) + 3}], {}],
        ]
        _write_payload(self.path, payload)
        compiler = _compiler()
        with self.assertRaisesRegex(ValueError, "intermediate size limit"):
            compiler.load(self.path, self.inputs, trusted=True)
        self.assertFalse(compiler.is_compiled)

    def test_invalid_fields_even_with_valid_digest(self) -> None:
        """Feature: GraphCompiler artifact reuse.
        Description: Recompute the digest after modifying payload fields.
        Expectation: Structural checks reject invalid instructions and outputs.
        """
        self._save()
        payload = json.loads(self.path.read_bytes().split(b"\n", 1)[1])
        for change in (
            {"state": ["wrong"]},
            {"format": None},
            {"signature": {}},
            {"unused": ["invalid"]},
            {"unused": ["layer.weight"]},
            {"outputs": []},
            {"loss_keys": [1]},
            {"loss_keys": ["\ude00"]},
            {"loss_keys": ["\U0001f600", "\ud83d\ude00"]},
            {"calls": [["_unknown", [], {}]]},
            {"calls": [["relu.default", [{"ref": -1}], {}]]},
            {"calls": [["expand.default", [{"ref": 0}, [2 ** 40]], {}]]},
            {"calls": payload["calls"] * 128},
        ):
            with self.subTest(field=list(change)):
                _write_payload(self.path, {**payload, **change})
                compiler = _compiler()
                with self.assertRaises(ValueError):
                    compiler.load(self.path, self.inputs, trusted=True)
                self.assertFalse(compiler.is_compiled)
                self.assertIsNone(compiler.model.layer.weight.grad)
