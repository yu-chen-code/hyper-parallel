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
"""Read one caller-selected steady step from a torch_npu export."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path


def _one(paths, label):
    paths = list(paths)
    if len(paths) != 1:
        raise ValueError(f"expected one {label}, found {len(paths)}")
    return paths[0]


def _column(name):
    name = "".join(name.casefold().split())
    return re.sub(r"\((?:u|μ)s\)$", "", name)


def _step(data):
    rows = csv.reader(io.StringIO(data, newline=""), strict=True)
    header = next(rows, [])
    names = [_column(h) for h in header]
    row = _one((r for r in rows if r), "step row")

    if not names or "" in names or len(set(names)) != len(names) or len(row) != len(names):
        raise ValueError("missing, duplicate or mismatched CSV columns")

    fields = dict(zip(names, row))

    def duration(label):
        value = float(fields[_column(label)])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid {label}")
        return value

    def check(label, actual, expected):
        # On A2 the Stage column has float32 precision (0.25 us near 3 s).
        if not math.isclose(actual, expected, abs_tol=0.003, rel_tol=1.2e-7):
            raise ValueError(f"inconsistent {label} accounting")

    compute = duration("Computing")
    exposed = duration("Communication(Not Overlapped)")
    comm = duration("Communication")
    overlap = duration("Overlapped")
    free = duration("Free")
    stage = duration("Stage")
    bubble = duration("Bubble") if "bubble" in fields else 0.0
    total = compute + exposed + free

    if not math.isfinite(total) or min(compute, comm, stage) <= 0:
        raise ValueError("expected positive compute, communication and stage")
    if exposed > comm or overlap > compute + 0.003 or bubble > total:
        raise ValueError("impossible communication or bubble duration")

    check("Communication", comm, exposed + overlap)
    check("Stage + Bubble", stage + bubble, total)

    for label in ("Step Time", "Step Duration", "Duration", "Total Time"):
        if _column(label) in fields:
            check(label, duration(label), total)

    if "starttime" in fields or "endtime" in fields:
        check("time range", duration("End Time") - duration("Start Time"), total)

    if "preparing" in fields:
        duration("Preparing")

    exclude = "Communication(Not Overlapped and Exclude Receive)"
    if _column(exclude) in fields and duration(exclude) > exposed + 0.003:
        raise ValueError("communication excluding receive exceeds exposed time")

    return {
        "step": fields["step"].strip(),
        "step_us": total,
        "computing_us": compute,
        "communication_us": comm,
        "overlapped_us": overlap,
        "exposed_us": exposed,
        "free_us": free,
        "stage_us": stage,
        "bubble_us": bubble,
        "free_pct": free / total * 100,
        "exposed_pct": exposed / total * 100,
        "raw": dict(zip(header, row)),
    }


def read_profile(directory: Path) -> dict:
    """Require one NPU-only export selected for steady-state measurement."""
    name = "ASCEND_PROFILER_OUTPUT"
    output = directory if directory.name == name else _one(directory.rglob(name), name)
    root = output.parent
    info = _one(root.glob("profiler_info*.json"), "profiler_info file")
    hashes = {}

    def read(path):
        data = path.read_bytes()
        hashes[path.relative_to(root).as_posix()] = hashlib.sha256(data).hexdigest()
        return data.decode("utf-8-sig")

    try:
        meta = json.loads(read(info))
        config = meta["config"]["common_config"]
        activities = config["activities"]
        if activities not in (["ProfilerActivity.NPU"], ["NPU"]):
            raise ValueError("expected NPU-only activities")

        match = re.fullmatch(r"profiler_info_(\d+)\.json", info.name)
        rank = str(meta.get("rank_id", match[1] if match else ""))
        if not rank.isdecimal() or (match and int(match[1]) != int(rank)):
            raise ValueError("missing or conflicting rank")

        result = _step(read(output / "step_trace_time.csv"))
        active = (config.get("schedule") or {}).get("active")

        if active is not None and (type(active) is not int or active != 1):
            raise ValueError("expected one active step")

        step = result["step"]
        if not step.isdecimal() and not (step in ("", "-", "N/A") and active == 1):
            raise ValueError("ambiguous or aggregate step")

    except (KeyError, TypeError, AttributeError, csv.Error, OSError) as exc:
        raise ValueError(f"incomplete or invalid profiler evidence: {exc}") from exc

    return dict(result, rank=int(rank), activities=activities, active=active, file_hashes=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(read_profile(args.directory), allow_nan=False))
    except (ValueError, OSError) as error:
        parser.error(str(error))
