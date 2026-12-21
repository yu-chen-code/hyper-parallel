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
"""Fail closed on incomplete ranks, mismatched runs and unverifiable speedups."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any, Iterable

from .profile import read_profile
from .recipe import (
    ALIGNED,
    BALANCED,
    BUCKET,
    DEEP,
    EXCHANGE,
    HYBRID,
    INTERLEAVE,
    LATE_READ,
    LOCAL_STREAM,
    LOOKAHEAD,
    PHASES,
    PIPELINED,
    PLANNED,
    POLICIES,
    REUSE,
    ROWS,
    STAGED,
    STATIC_PLAN,
    TIERS,
    VISION,
    WINDOW,
)


def require(ok: Any, message: str) -> None:
    """Reject missing, inconsistent or malformed evidence."""
    if not ok:
        raise ValueError(message)


def phase_identity(path: Path) -> tuple:
    """Fix code, device topology and initialization across all phase pairs."""
    source = json.loads((path / "contract.json").read_text()).get("source")
    require(source, "missing source signature")
    ranks = []
    for rank in range(8):
        with (path / f"rank{rank}.jsonl").open() as f:
            row = json.loads(f.readline())
        ranks.append((row["device"], row["initial"]))
    return source, tuple(ranks)


def read_fingerprints(path: Path, rank: int, rows: Iterable) -> None:
    """Check every digest against the corresponding named local tensor table."""
    lines = (path / f"tensors{rank}.jsonl").read_text().splitlines()
    require(len(lines) == 2 * len(rows), f"incomplete tensor evidence r{rank}")
    for index, line in enumerate(lines):
        item = json.loads(line)
        step = index // 2
        kind, field = ("grad", "gradient_hash") if index % 2 == 0 else ("param", "parameter_hash")
        tensors = item["tensors"]
        require(item["step"] == step + 1 and item["kind"] == kind, "tensor order mismatch")
        require(hashlib.sha256(line.encode()).hexdigest() == rows[step].get(field), "tensor digest mismatch")
        require(isinstance(tensors, dict) and any(tensors.values()), "empty tensor table")
        for name, entry in tensors.items():
            if entry is None and kind == "grad" and name.endswith((".mlp.gate.bias", ".mlp.gate.bias_vl")):
                continue
            require(
                entry and len(entry) == 3 and isinstance(entry[1], list) and re.fullmatch("[0-9a-f]{64}", entry[2]),
                f"invalid or absent tensor {name}",
            )
        rows[step][kind + "_table"] = tensors
        if kind == "param":
            require(tensors.keys() == rows[step]["grad_table"].keys(), "gradient key mismatch")


def load_run(path: Path, policy: str, tier: int, phase: str) -> tuple:
    """Validate request, recipe invariants and every step on all eight ranks."""
    request = json.loads((path / "request.json").read_text())
    require(request == dict(policy=policy, tier=tier, phase=phase), "wrong request")
    require((path / "rc").read_text().strip() == "0", "worker failed")
    contract = json.loads((path / "contract.json").read_text())
    seq, layers = TIERS[tier]
    prefetch, reduce = POLICIES[policy]
    expected = dict(
        seq=seq,
        layers=layers,
        ratios=[0, 0, 2, 2][:layers],
        ep=8,
        fsdp=8,
        vision=32,
        text_divisor=1,
        vision_divisor=1,
        bucket=4096,
        experts=8,
        swap=True,
        recompute="full",
        graph=policy != "eager",
        dynamic=True,
        prefetch=prefetch,
        reduce=reduce,
        seed=42,
        micro=1,
        batch=8,
    )
    require(contract["config"] == expected, "recipe drift")
    ranks = []
    for rank in range(8):
        lines = (path / f"rank{rank}.jsonl").read_text().splitlines()
        require(len(lines) == PHASES[phase] + 1, f"incomplete rank {rank}")
        header, *rows = map(json.loads, lines)
        require(
            header["rank"] == rank and header["world"] == 8 and "910B" in header["device"],
            f"wrong device/topology r{rank}",
        )
        require(header["engram"] and header["experts"] == layers, f"missing Engram/MegaMoE r{rank}")
        first = rows[0]
        if contract.get("affinity"):
            require(first.get("cpu_affinity") == contract["affinity"][rank], f"worker locality r{rank}")
        require(first["swap"] == [True, True], f"swap absent r{rank}")
        require(first["active_experts"] == layers, f"MegaMoE executor absent r{rank}")
        if policy != "eager":
            require(
                first["passes"]
                == dict(
                    bucket=policy in BUCKET,
                    limit=1.0 if policy in DEEP else 0.25,
                    prefetch=prefetch,
                    reduce=reduce,
                    recompute="full",
                ),
                "runtime compiler policy mismatch",
            )
            ops = " ".join(first["moe_ops"])
            if layers == 4:
                compiled = " ".join(first.get("dynamic_ops", ()))
                require(
                    "hp_rsi.select_" in compiled and "hp_rsi.kl_and_grads." in compiled,
                    f"incomplete symbolic indexer r{rank}",
                )
            require(
                first["nodes"] > 0 and "mega_moe_bf16_forward" in ops and "mega_moe_bf16_backward" in ops,
                "no compiled MegaMoE evidence",
            )
        for step, row in enumerate(rows, 1):
            tag = f"r{rank}/step{step}"
            require(row["step"] == step, f"nonconsecutive {tag}")
            if policy in PIPELINED:
                require(row.get("inputs_left") == PHASES[phase] - step, f"wrong input cursor {tag}")
            if policy in WINDOW:
                schedule = row.get("schedule", {})
                require(
                    schedule.get("gathers", 0) > 0
                    and schedule.get("reductions", 0) > 0
                    and schedule.get("early", 0) > 0,
                    f"missing window schedule {tag}",
                )
            if policy in REUSE:
                require(
                    row["schedule"].get("head_reused") == 1 and row["schedule"].get("late_prefetch") == 1,
                    f"missing head reuse or delayed swap {tag}",
                )
            if policy in HYBRID and step > 1:
                require(
                    row["mesh_cache"]["hits"] > rows[step - 2]["mesh_cache"]["hits"],
                    f"missing gradient layout reuse {tag}",
                )
            if policy in VISION:
                require(
                    row["schedule"].get("vision_packed") == 9 and row["schedule"].get("vision_original", 0) >= 288,
                    f"missing packed vision {tag}",
                )
            if policy in STAGED and step > 1:
                moves = row.get("swap_transfer", {})
                require(moves.get("h2d", 0) > 0 and moves["h2d"] == moves.get("d2h"), f"missing optimizer DMA {tag}")
                if policy in STATIC_PLAN:
                    require(row.get("plan_replays") == [step - 2, step - 2], f"incomplete swap schedule replay {tag}")
            if policy in LOOKAHEAD:
                require(row.get("lookahead") == [LOOKAHEAD[policy]] * 2, "lookahead not applied")
            if policy in EXCHANGE:
                counts = row.get("exchange", {})
                if policy in LATE_READ:
                    stamp = row.get("readback", {})
                    require(
                        stamp.get("step") == step
                        and 0 < stamp.get("tokens", 0) <= 8 * seq
                        and stamp.get("cross_checked") is (phase in ("check", "dynamic"))
                        and stamp.get("deferred_values", 0) >= 2,
                        f"incomplete deferred readout {tag}",
                    )
                if policy in LOCAL_STREAM:
                    require(counts.get("joined") == step, f"missing Muon stream join {tag}")
                if policy in ROWS:
                    require(counts.get("engram_rows") == step, f"missing Engram row computation {tag}")
                if policy in INTERLEAVE:
                    prior = rows[step - 2]["exchange"]["interleaved"] if step > 1 else 0
                    require(counts.get("interleaved", 0) > prior, f"no interleaving {tag}")
                    if step > 1:
                        require(row["swap_transfer"].get("stream_waits") == 2, f"missing DMA fence {tag}")
                if policy in PLANNED:
                    plan = row.get("placement", {})
                    require(
                        plan.get("replay") is (step > 1)
                        and plan["batches"] > 0
                        and 0 < plan["predicted_peak_after"] <= plan["predicted_peak_before"],
                        f"invalid Muon placement {tag}",
                    )
                if policy in BALANCED:
                    before = rows[step - 2]["exchange"]["deferred"] if step > 1 else 0
                    require(counts.get("deferred", 0) > before, f"missing deferred Muon {tag}")
                require(
                    counts.get("apply", 0) > (rows[step - 2]["exchange"]["apply"] if step > 1 else 0)
                    and counts.get("apply") == counts.get("gather") == counts.get("scatter"),
                    f"incomplete Muon exchange {tag}",
                )
            for field in ("seconds", "allocated", "reserved", "loss", "grad_norm"):
                require(math.isfinite(row[field]) and row[field] > 0, f"invalid {field} {tag}")
            shapes = row["shapes"]
            require(shapes["pixel_values"][0] > 0 and shapes["input_ids"][0] == 1, f"missing VLM {tag}")
            length = shapes["input_ids"][-1]
            require(length == seq or phase == "dynamic" and 0 < length < seq, f"wrong sequence {tag}")
            if policy != "eager" and step > 1:
                require(row["replay"], f"graph recaptured {tag}")
        if phase in ("check", "dynamic"):
            read_fingerprints(path, rank, rows)
            for field in ("vision", "head", "moe", "engram", "table"):
                require(len({row[field] for row in rows}) > 1, f"no {field} updates r{rank}")
        if phase == "dynamic":
            shapes = [(row["shapes"]["input_ids"][-1], row["shapes"]["pixel_values"][0]) for row in rows]
            require(
                shapes == [(seq, 1521), (seq, 1638), (seq // 2, 1521), (seq // 2, 1638), (seq, 1521), (seq // 2, 1638)],
                f"incomplete dynamic shape matrix r{rank}",
            )
        ranks.append((header, rows))
    require(contract.get("graph_protocol") == "symbolic-indexer-v1", "different graph protocol")
    return contract["identity"], ranks


def explain_difference(first: dict) -> dict:
    """Describe what the first divergent checkpoint does and does not establish."""
    order = ("loss", "grad", "grad_norm", "param")
    boundary = min(first, key=lambda key: (first[key]["step"], order.index(key)))
    messages = {
        "loss": "The loss already differs with matched inputs and previous parameters. "
        "Compare forward activations and loss reductions before attributing the drift.",
        "grad": "The gradient shards differ before clipping. Compare forward saved tensors, "
        "recomputed activations, backward kernels and FSDP reductions.",
        "grad_norm": "Pre-clip gradient shards agree. Check norm grouping, accumulation order "
        "and precision, including EP/FSDP reductions.",
        "param": "Pre-clip gradients and norm agree through this step. Compare clipping, optimizer "
        "state transfers and local updates on the first affected shard.",
    }
    return dict(boundary=boundary, evidence=first[boundary], cause_confirmed=False, investigation=messages[boundary])


def compare(a: Path, b: Path, policy: str, tier: int, phase: str) -> dict:
    """Compare an eager and graph pair for a single training phase."""
    left, eager = load_run(a, "eager", tier, phase)
    right, graph = load_run(b, policy, tier, phase)
    require(policy != "eager" and left and left == right, "unequal source, data or config")
    result = {}
    for rank, ((ha, _), (hb, _)) in enumerate(zip(eager, graph)):
        require(ha["device"] == hb["device"], f"device differs r{rank}")
        require(ha["initial"] and ha["initial"] == hb["initial"], f"init differs r{rank}")
        if phase in ("bench", "profile"):
            # Scalars are already logged. Check them offline without adding
            # tensor copies or barriers to the timed training path.
            for x, y in zip(eager[rank][1], graph[rank][1]):
                for key in ("loss", "grad_norm"):
                    require(
                        x[key] == y[key],
                        f"{key} differs {phase} r{rank}/step{x['step']}: "
                        f"{x[key]} vs {y[key]}. Replay with tensor checkpoints to isolate the cause.",
                    )
        if policy in ALIGNED:
            for x, y in zip(eager[rank][1], graph[rank][1]):
                require(x.get("norm_layout") and x["norm_layout"] == y.get("norm_layout"), f"norm plan differs r{rank}")
    if phase in ("check", "dynamic"):
        errors = {"loss": 0.0, "grad_norm": 0.0}
        absolute = dict(errors)
        first = {}
        count = {}

        def mismatch(key, step, rank, **detail):
            count[key] = count.get(key, 0) + 1
            if key not in first or step < first[key]["step"]:
                first[key] = dict(step=step, rank=rank, **detail)

        for rank, ((ha, ra), (hb, rb)) in enumerate(zip(eager, graph)):
            for x, y in zip(ra, rb):
                tag = f"r{rank}/step{x['step']}"
                require(x["batch"] and x["batch"] == y["batch"] and x["shapes"] == y["shapes"], f"input differs {tag}")
                for key in errors:
                    diff = abs(x[key] - y[key])
                    errors[key] = max(errors[key], diff / x[key])
                    absolute[key] = max(absolute[key], diff)
                    if diff:
                        mismatch(key, x["step"], rank, eager=x[key], graph=y[key], absolute=diff)
                for key in ("grad", "param"):
                    ta, tb = x[key + "_table"], y[key + "_table"]
                    require(ta.keys() == tb.keys(), f"{key} tensor set differs {tag}")
                    different = sorted(k for k in ta if ta[k] != tb[k])
                    if different:
                        mismatch(key, x["step"], rank, tensor=different[0], tensors=len(different))
        result.update(
            max_relative_error=errors,
            max_absolute_error=absolute,
            exact=not first,
            first_difference=first,
            mismatched_rank_steps=count,
        )
        if first:
            result["diagnosis"] = explain_difference(first)
    if phase == "bench":
        for mode, ranks in (("eager", eager), ("graph", graph)):
            steps = [max(row["seconds"] for row in rows) for rows in zip(*(r for _, r in ranks))]
            steady = steps[3:]
            result[mode] = dict(
                first_s=steps[0],
                mean_s=mean(steady),
                p50_s=median(steady),
                p90_s=sorted(steady)[math.ceil(0.9 * len(steady)) - 1],
                cv=pstdev(steady) / mean(steady),
                steady_s=steady,
                **{key: max(r[key] for _, rows in ranks for r in rows) for key in ("allocated", "reserved")},
            )
        g, e = result["graph"], result["eager"]
        result["speedup"] = e["mean_s"] / g["mean_s"]
        result["memory_saved"] = 1 - g["allocated"] / e["allocated"]
    if phase == "profile":
        for mode, root in (("eager", a), ("graph", b)):
            traces = [read_profile(root / "profile" / str(i)) for i in range(8)]
            require([x["rank"] for x in traces] == list(range(8)), "profile rank mismatch")
            result[mode] = {key: max(x[key] for x in traces) for key in ("free_pct", "exposed_pct")}
    return result


def gates(results: dict) -> list[str]:
    """List every unsatisfied numerical, memory and performance criterion."""
    issues = [f"missing {phase}" for phase in PHASES if phase not in results]
    for phase in ("check", "dynamic"):
        if phase in results and results[phase].get("exact") is not True:
            issues.append(f"nonzero {phase}")
    if "bench" in results:
        b = results["bench"]
        if not b["speedup"] > 1:
            issues.append("speed")
        if not b["memory_saved"] > 0:
            issues.append("memory")
    if "profile" in results:
        p = results["profile"]["graph"]
        if not 0 <= p["free_pct"] < 2:
            issues.append("free")
        if not 0 <= p["exposed_pct"] < 5:
            issues.append("communication")
    return issues
