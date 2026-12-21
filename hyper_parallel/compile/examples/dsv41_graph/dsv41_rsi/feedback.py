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
"""Compute rank-specific residuals independently of the acceptance decision."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .profile import read_profile


def residuals(ranks: list) -> dict:
    """Necessary reductions at constant computing time, not forecasts.

    T = C + F + E. To satisfy the two strict limits simultaneously, T < C/.93,
    F < .02*C/.93 and E < .05*C/.93. The critical ranks need not be equal.
    """
    if sorted(row["rank"] for row in ranks) != list(range(8)):
        raise ValueError("expected one profile per rank")
    result = {}
    for field, target in (("free", 0.02), ("exposed", 0.05)):
        worst = max(ranks, key=lambda row: row[field + "_pct"])
        result[field] = dict(
            rank=worst["rank"],
            observed_pct=worst[field + "_pct"],
            target_pct=100 * target,
            duration_ms=worst[field + "_us"] / 1000,
        )
        gap, rank = max(
            ((row[field + "_us"] - target * row["computing_us"] / 0.93) / 1000, row["rank"]) for row in ranks
        )
        result[field]["largest_minimum_cut_ms"] = max(0.0, gap)
        result[field]["cut_rank"] = rank
    return result


def hotspots(ranks: list, traces: list) -> dict:
    """Expose only allowlisted families and duration estimates in aggregate diagnostics."""
    if len(traces) != 8:
        raise ValueError("missing rank attribution")
    keys = {"hcom_allGather", "hcom_allReduce", "hcom_alltoallv", "hcom_reduceScatter", "hcom_broadcast"}
    for row, trace in zip(ranks, traces):
        if trace["step_hash"] != row["file_hashes"]["ASCEND_PROFILER_OUTPUT/step_trace_time.csv"]:
            raise ValueError("attribution from another step")
        values = list(trace["exposed_us"].values()) + list(trace["final_30pct_us"].values())
        if not all(math.isfinite(v) and 0 <= v <= row["step_us"] for v in values):
            raise ValueError("invalid attributed duration")
        if (
            abs(sum(trace["exposed_us"].values()) - row["exposed_us"]) > 1000
            or abs(trace["totals_us"]["free"] - row["free_us"]) > 1000
        ):
            raise ValueError("kernel attribution and step table disagree by over one millisecond")
    exposed = max(ranks, key=lambda row: row["exposed_pct"])["rank"]
    free = max(ranks, key=lambda row: row["free_pct"])["rank"]
    families = {}
    for name, value in traces[exposed]["exposed_us"].items():
        family = name if name in keys else "other_or_concurrent"
        families[family] = families.get(family, 0) + value
    result = dict(
        exposed_rank=exposed,
        uncovered_ms={k: round(v / 1000, 3) for k, v in families.items()},
        free_rank=free,
        free_final_30pct_ms=round(traces[free]["final_30pct_us"].get("free", 0) / 1000, 3),
    )
    # Windows are offsets from first/last kernel, not semantic phase markers.
    # Old attribution files contain no windows. Never infer their distribution.
    for kind, rank in (("free", free), ("exposed", exposed)):
        trace = traces[rank]
        if "windows_us" in trace:
            windows = trace["windows_us"]
            span = trace["span_us"]
            limits = {"first_100ms": 100000, "middle": span - 400000, "last_300ms": 300000}
            parts = {}
            for name, limit in limits.items():
                window = windows[name]
                values = [window.get(field, 0.0) for field in ("compute", "exposed", "free")]
                if (
                    not math.isfinite(limit)
                    or limit < 0
                    or not all(math.isfinite(x) and x >= 0 for x in values)
                    or abs(sum(values) - limit) > 0.01
                ):
                    raise ValueError("inconsistent kernel window")
                parts[name] = window.get(kind, 0.0)
            if abs(sum(parts.values()) - trace["totals_us"].get(kind, 0.0)) > 0.01:
                raise ValueError("incomplete kernel windows")
            result[kind + "_by_window_ms"] = {name: round(x / 1000, 3) for name, x in parts.items()}
    return result


def profile_feedback(root: Path) -> dict:
    """Calculate per-rank deficits and verified kernel timing estimates."""
    ranks = [read_profile(root / "profile" / str(rank)) for rank in range(8)]
    result = residuals(ranks)
    hints = root / "attribution.json"
    if hints.is_file():
        try:
            result["kernel_estimate"] = hotspots(ranks, json.loads(hints.read_text()))
        except (OSError, AttributeError, KeyError, TypeError, ValueError, OverflowError):
            result["kernel_estimate"] = {"available": False}
    return result
