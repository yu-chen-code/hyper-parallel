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
"""Attribute non-overlapped HCCL intervals in a one-step Ascend kernel export."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable


def _ns(value):
    """Ascend tables store epoch microseconds, usually with nanosecond fractions."""
    try:
        number = Decimal(str(value)) * 1000
        if not number.is_finite() or number != number.to_integral_value() or abs(number) > 2**64:
            raise ValueError("invalid kernel timestamp or precision")
        return int(number)
    except (InvalidOperation, OverflowError) as exc:
        raise ValueError("invalid kernel timestamp") from exc


def _us(counter):
    return {name: value / 1000 for name, value in counter.items() if value}


def attribute(rows: Iterable) -> dict:
    """Sweep interval endpoints once. Concurrent HCCL kernels share one label."""
    events = defaultdict(list)
    for row in rows:
        start, duration = _ns(row["Start Time(us)"]), _ns(row["Duration(us)"])
        if duration < 0:
            raise ValueError("invalid kernel timestamp or duration")
        if not duration:
            continue
        name = row["Name"].split("__", 1)[0]
        key = name if name.lower().startswith("hcom_") else "compute"
        events[start].append((key, 1))
        events[start + duration].append((key, -1))
    if len(events) < 2:
        raise ValueError("missing kernel span")
    active, exposed, total, tail = Counter(), Counter(), Counter(), Counter()
    first = previous = min(events)
    end = max(events)
    # Subtract the epoch before converting any duration to floating point.
    span = end - first
    last_thirty = 0.7 * span
    windows = None
    if span >= 400_000_000:
        windows = {"first_100ms": Counter(), "middle": Counter(), "last_300ms": Counter()}
    for timestamp in sorted(events):
        elapsed = timestamp - previous
        if active["compute"]:
            label = "compute"
        elif any(active.values()):
            label = "exposed"
            exposed["+".join(sorted(k for k, n in active.items() if n))] += elapsed
        else:
            label = "free"
        total[label] += elapsed
        tail[label] += max(0, timestamp - first - max(previous - first, last_thirty))
        if windows is not None:
            front = max(0, min(timestamp, first + 100_000_000) - previous)
            final = max(0, timestamp - max(previous, end - 300_000_000))
            windows["first_100ms"][label] += front
            windows["middle"][label] += elapsed - front - final
            windows["last_300ms"][label] += final
        for name, sign in events[timestamp]:
            active[name] += sign
        previous = timestamp
    result = dict(span_us=span / 1000, totals_us=_us(total), exposed_us=_us(exposed), final_30pct_us=_us(tail))
    if windows is not None:
        result["windows_us"] = {name: _us(items) for name, items in windows.items()}
    return result


def analyze(path: Path) -> dict:
    """Reconcile the kernel trace with the profiler step table."""
    with (path / "kernel_details.csv").open(encoding="utf-8-sig", newline="") as file:
        stats = attribute(csv.DictReader(file))
    with (path / "step_trace_time.csv").open(encoding="utf-8-sig", newline="") as file:
        (step,) = csv.DictReader(file)
    stats["delta_us"] = {
        field: stats["totals_us"].get(field, 0) - float(step[column])
        for field, column in (("free", "Free"), ("exposed", "Communication(Not Overlapped)"))
    }
    stats["step_hash"] = hashlib.sha256((path / "step_trace_time.csv").read_bytes()).hexdigest()
    return stats


def collect(root: Path) -> None:
    """Summarize only after the timed worker has exited."""
    result = []
    for rank in range(8):
        (trace,) = (root / "profile" / str(rank)).rglob("ASCEND_PROFILER_OUTPUT")
        result.append(analyze(trace))
    (root / "attribution.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="ASCEND_PROFILER_OUTPUT for one rank and step")
    parser.add_argument("--run", action="store_true", help="process an entire trial directory")
    args = parser.parse_args()
    if args.run:
        collect(args.path)
    else:
        print(json.dumps(analyze(args.path), indent=2, allow_nan=False))
