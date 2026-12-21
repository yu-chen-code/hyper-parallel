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
"""Build matched eager and compiled configurations from this checkout."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
from importlib.metadata import version
from pathlib import Path

import yaml
from PIL import Image, ImageDraw

from .host import affinity_plan

TIERS = ((4096, 4), (2048, 4), (2048, 2))
POLICIES = {
    "eager": (False, False),
    "joint": (False, False),
    "prefetch": (True, False),
    "reduce": (False, True),
    "overlap": (True, True),
    "bucket": (True, True),
    "deep": (True, True),
    "bucket_deep": (True, True),
    "aligned_exchange": (True, True),
    "ahead": (True, True),
    "staged": (True, True),
    "streaming": (True, True),
    "balanced": (True, True),
    "window": (True, True),
    "blocks": (True, True),
    "vision": (True, True),
    "global_plan": (True, True),
    "global_vision": (True, True),
    "cached": (True, True),
    "reuse": (True, True),
    "rows": (True, True),
    "hybrid": (True, True),
    "interleave": (True, True),
    "late_read": (True, True),
    "local_stream": (True, True),
}
LOCAL_STREAM = {"local_stream"}
LATE_READ = {"late_read", *LOCAL_STREAM}
INTERLEAVE = {"interleave", *LATE_READ}
HYBRID = {"hybrid", *INTERLEAVE}
ROWS = {"rows", *HYBRID}
REUSE = {"reuse", *HYBRID}
STATIC_PLAN = {"cached", *REUSE, *ROWS}
PLANNED = {"global_plan", "global_vision"}
VISION = {"vision", "global_vision", *STATIC_PLAN}
WINDOW = {"window", "blocks", *VISION, *PLANNED}
BALANCED = {"balanced", "window", *VISION, *PLANNED}
PIPELINED = {"streaming", *BALANCED, *WINDOW}
STAGED = {"staged", *PIPELINED}
LOOKAHEAD = {"ahead": 8, **dict.fromkeys(STAGED, 8)}
EXCHANGE = {"aligned_exchange", *LOOKAHEAD}
ALIGNED = set(POLICIES) - {"eager"}
BUCKET = {"bucket", "bucket_deep", *EXCHANGE}
DEEP = {"deep", "bucket_deep", *EXCHANGE}
PHASES = {"check": 10, "bench": 12, "dynamic": 6, "profile": 6}


def prepare(assets: Path, out: Path, seq: int, dynamic: bool) -> tuple[Path, Path]:
    """Create an isolated asset view and deterministic image-caption samples."""

    config = json.loads((assets / "config.json").read_text())
    vision = config["vision_config"]
    text = config["text_config"]
    if (
        vision["num_hidden_layers"] != 32
        or text["hidden_size"] != 5120
        or text["num_experts_per_tok"] != 6
        or text["compress_ratios"][:4] != [0, 0, 2, 2]
    ):
        raise ValueError("expected full-width DSV4.1-Flash assets")
    engram = json.loads((assets / "engram-b4096.json").read_text())
    if engram["bucket_base"] != 4096 or 1 not in engram["layer_ids"] or engram["head_dim"] != 256:
        raise ValueError("incompatible Engram assets")
    metadata = dict(
        vision_n_layers=32,
        vision_patch_size=vision["patch_size"],
        vision_min_pixels=vision["min_pixels"],
        image_token_id=config["image_token_id"],
        vision_downsample_ratio=vision["downsample_ratio"],
        vision_max_n_token=vision["max_image_tokens"],
    )
    model = out / "assets"
    (model / "inference").mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "engram-b4096.json"):
        shutil.copyfile(assets / name, model / name)
    (model / "inference/config.json").write_text(json.dumps(metadata))
    data = out / "captions.jsonl"
    with data.open("w") as f:
        for i in range(256):
            w = 588 if dynamic and i // 8 % 2 else 546
            path = out / f"img-{i}.png"
            img = Image.new("RGB", (546, w), (i, 160, 210))
            draw = ImageDraw.Draw(img)
            draw.ellipse((i, 88, i + 184, 272), fill=(210, i, 48))
            img.save(path)
            # Leave room for the vision tokens, BOS, EOS and delimiters.
            words = (
                " red green blue black white yellow orange small large circle light dark left right top bottom".split()
            )
            suffix = random.Random(42 + i).choices(words, k=seq - (240 if dynamic else 210))
            caption = f"Image {i} shows a circle. " + " ".join(suffix)
            print(json.dumps(dict(image=str(path), caption=caption)), file=f)
    return model, data


def recipe(hp: Path, out: Path, policy: str, tier: int, phase: str) -> dict:
    """Derive the model and training settings from the existing V4.1 recipes."""

    seq, layers = TIERS[tier]
    assets, data = prepare(Path(os.environ["RSI_ASSETS"]).resolve(), out, seq, phase == "dynamic")
    cfg = yaml.safe_load((hp / "hyper_parallel/compile/examples/dsv41_graph/train_demo_graph_muon.yaml").read_text())
    vl = yaml.safe_load((hp / "examples/training_demo/deepseek_v41/train_deepseek_v41_vlm_online.yaml").read_text())
    cfg["model"].update(
        enable_vision=True,
        vision_parameter_divisor=1,
        text_parameter_divisor=1,
        num_routed_experts=8,
        num_hidden_layers=layers,
        vision_num_hidden_layers=32,
        config_path=str(assets),
        engram_assets_path=str(assets / "engram-b4096.json"),
    )
    cfg["training"].update(max_steps=PHASES[phase], global_batch_size=8, enable_full_determinism=True)
    cfg["accelerator"].update(tp_size=1, ep_size=8, vp_size=1, sequence_parallel=False)
    cfg["fsdp_config"].update(dp_shard_size=8, edp_shard_size=1, vdp_shard_size=1)
    cfg["optimizer"]["swap"] = {"enabled": True}
    cfg["optimizer"]["muon_config"]["muon_overlap_shard_comm"] = True
    cfg["activation_checkpoint"]["mode"] = "full"
    cfg["dataset"], cfg["dataloader"] = vl["dataset"], vl["dataloader"]
    cfg["dataset"]["model_assets"]["config_path"] = str(assets)
    cfg["dataset"]["data_path"] = str(data)
    cfg["dataset"]["data_config"]["max_seq_len"] = seq
    cfg["dataset"]["data_transform"]["sample_alignment_size"] = 2
    cfg["dataloader"]["get_batch"]["runtime_input_adapter"]["compress_ratios"] = [2] if layers == 4 else []
    plan = cfg["plan_overrides"]
    prefix = "hyper_parallel.models.deepseek_v41.adapter.distributed."
    rule = next(item for item in plan if item["match"] == "model.layers.*.mlp.forward")
    rule["replace"]["implementation"] = {
        "_target_": prefix + "moe_engram_expert_parallel.deepseek_v41_megamoe_compute_fn"
    }
    plan.append(
        dict(
            match="model.layers.*.mlp.experts",
            replace=dict(
                kind="module",
                implementation={
                    "_target_": "dsv41_rsi.megamoe.AlignedDeepseekV41MegaMoeExperts",
                    "dispatch_mode": "push",
                },
            ),
        )
    )
    plan.extend(item for item in vl["plan_overrides"] if item["match"] == "model")
    prefetch, reduce = POLICIES[policy]
    cfg["compile"].update(
        enabled=policy != "eager",
        use_joint_graph=policy != "eager",
        dynamic=True,
        fsdp_allgather_prefetch=prefetch,
        fsdp_overlap_grad_reduce=reduce,
        max_in_flight_gb=1.0 if policy in DEEP else 0.25,
    )
    cfg["profiler"]["enable"] = False  # NPU-only trace around a single step in train.py
    return cfg


def contract(cfg: dict, out: Path) -> dict:
    """Fingerprint the source, workload and inputs shared by both modes."""
    affinity = affinity_plan()
    model, trainer, comp = cfg["model"], cfg["training"], cfg["compile"]
    assets = Path(model["config_path"])
    layers = model["num_hidden_layers"]
    text = json.loads((assets / "config.json").read_text())["text_config"]
    bucket = json.loads((assets / "engram-b4096.json").read_text())["bucket_base"]
    fields = dict(
        seq=cfg["dataset"]["data_config"]["max_seq_len"],
        layers=layers,
        ratios=text["compress_ratios"][:layers],
        ep=cfg["accelerator"]["ep_size"],
        fsdp=cfg["fsdp_config"]["dp_shard_size"],
        vision=model["vision_num_hidden_layers"],
        text_divisor=model["text_parameter_divisor"],
        vision_divisor=model["vision_parameter_divisor"],
        bucket=bucket,
        experts=model["num_routed_experts"],
        swap=cfg["optimizer"]["swap"]["enabled"],
        recompute=cfg["activation_checkpoint"]["mode"],
        graph=comp["enabled"] and comp["use_joint_graph"],
        dynamic=comp["dynamic"],
        prefetch=comp["fsdp_allgather_prefetch"],
        reduce=comp["fsdp_overlap_grad_reduce"],
        seed=trainer["seed"],
        micro=trainer["micro_batch_size"],
        batch=trainer["global_batch_size"],
    )
    same = {k: v for k, v in cfg.items() if k != "compile"}
    prefix = json.dumps(str(out))[1:-1]
    identity = hashlib.sha256(json.dumps(same, sort_keys=True).replace(prefix, "@run").encode())
    identity.update((out / "captions.jsonl").read_text().replace(prefix, "@run").encode())
    for file in sorted(assets.rglob("*.json")) + sorted(out.glob("img-*.png")):
        identity.update(file.read_bytes())
    source = hashlib.sha256()
    runtime = {pkg: version(pkg) for pkg in ("torch", "torch_npu", "transformers")}
    source.update(json.dumps(runtime, sort_keys=True).encode())
    source.update(json.dumps(affinity).encode())
    folder = Path(os.environ["HP_ROOT"]) / "hyper_parallel"
    for file in sorted(folder.rglob("*.py")):
        source.update(file.relative_to(folder).as_posix().encode())
        source.update(file.read_bytes())
    identity.update(source.digest())
    return dict(
        config=fields,
        identity=identity.hexdigest(),
        source=source.hexdigest(),
        versions=runtime,
        graph_protocol="symbolic-indexer-v1",
        affinity=affinity,
    )


def main() -> None:
    """Run this entry point for one isolated experiment."""

    parser = argparse.ArgumentParser()
    parser.add_argument("policy", choices=POLICIES)
    parser.add_argument("tier", type=int, choices=range(len(TIERS)))
    parser.add_argument("phase", choices=PHASES)
    args = parser.parse_args()
    cfg = recipe(Path(os.environ["HP_ROOT"]), Path.cwd(), **vars(args))
    Path("recipe.yaml").write_text(yaml.safe_dump(cfg))
    Path("request.json").write_text(json.dumps(vars(args)))
    Path("contract.json").write_text(json.dumps(contract(cfg, Path.cwd())))


if __name__ == "__main__":
    main()
