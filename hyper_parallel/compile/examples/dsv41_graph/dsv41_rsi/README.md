# DeepSeek V4.1 multimodal graph training on Ascend

[run_rsi.py](../run_rsi.py) pairs eager training with one graph policy. Each
phase starts a fresh eight-rank process group. The example uses the native
VLMTrainer and GraphCompiler. Forward, loss, full recomputation and backward
share a joint FX graph. Gradient clipping, optimizer updates and callbacks
remain outside the graph. The example does not require a separate scheduler.

## Requirements

Use a Linux host with eight idle Ascend 910B devices, a compatible CANN/HCCL
environment, PyTorch and torch_npu. Install this checkout in editable mode
with the VLM dependencies, Pillow and PyYAML. Load a matching HyperMulticore
build with BF16 MegaMoE, SHMEM and the graph executor `MegaMoeExperts.forward_fx`.
Use local DeepSeek-V4.1-Flash assets with `config.json`, `tokenizer.json`
and `tokenizer_config.json`. Generate the Engram metadata in a dedicated
writable asset directory. No pretrained weights or real training data are used.

Run these commands from the repository root after loading the Ascend environment.

```bash
python -m pip install -e .
python -c 'import hyper_parallel; print(hyper_parallel.__file__)'
export ASSETS=/path/to/prepared-v41-assets
python -m hyper_parallel.models.deepseek_v41.tools.prepare_deepseek_v41_assets \
  --model-dir "$ASSETS" --output "$ASSETS/engram-b4096.json" \
  --bucket-base 4096 --parameter-divisor 1 --table-pad-multiple 8
```

## Run a comparison

Choose a new output directory with room for eight initial shards, generated
samples and profiler traces. Use a different directory for every invocation.
The launcher never overwrites an existing run. It places both modes in a
common directory and gives them the same initial parameter values.

```bash
example=hyper_parallel/compile/examples/dsv41_graph
python "$example/run_rsi.py" /path/to/new-run \
  --assets "$ASSETS" --policy late_read --affinity
```

The default tests 4096 tokens, four text layers with compression ratios
`[0, 0, 2, 2]`, hidden size 5120, 32 vision blocks, eight routed experts,
EP8, FSDP8, TP1 and VP1. Both modes use batch size 8 with one sample per rank,
BF16 MegaMoE with router probabilities applied before FC2, full recomputation
and state swapping for AdamW and Muon. Set `--tier 1` for 2048 tokens and four
layers or `--tier 2` for 2048 tokens and two layers. The runner keeps the
requested tier throughout the comparison. Omit `--affinity` on systems without
the expected one-to-one physical device numbering and CPU topology.

| Policy | Changes relative to the joint graph |
| --- | --- |
| `joint` | Use a symbolic image layout and indexer, and preserve eager gradient norm grouping. |
| `vision` | Add parameter prefetch, overlapped gradient reduction, batched vision weight collection, CPU input lookahead, staged swap and Muon exchanges. |
| `hybrid` | Also reuse the output projection through backward, delay optimizer prefetch, cache layout metadata and partition the BF16 Engram update by output rows. |
| `interleave` | Submit independent Muon work while the Engram matrix rows are in flight. |
| `late_read` | Reduce this step's valid token count early and read loss scalars after the optimizer update. |
| `local_stream` | Schedule independent Muon products on a separate device stream with explicit joins. |

See [recipe.py](recipe.py) for the complete policy list. Transformations use
internal interfaces of this checkout. Install them only in dedicated workers.
Their lifetime ends when the worker exits. The graph passes check shape,
ownership and release patterns before rewriting. Changing the underlying
model, sharding layout or optimizer can invalidate these assumptions.

## Read the result

The launcher writes `result.json` at the run root. Per-phase subdirectories
contain the recipe, input contract, logs, per-rank measurements and exit code.
Recheck an existing run without launching any training with the same policy
and tier used to create it.

```bash
python "$example/run_rsi.py" /path/to/new-run --policy late_read --verify-only
```

| Phase | What is checked |
| --- | --- |
| `check` | Ten fixed steps. Verify inputs, scalar equality, and exact digests of logical pre-clip gradients and updated parameter shards. |
| `dynamic` | Six steps combining full and half lengths with one image, 39×39 and 42×39 patch grids. Verify graph reuse and exact parity on every rank. |
| `bench` | Twelve unprofiled steps. Compare the mean slowest-rank time for steps 4–12, report the cold first step separately, and check peak allocated memory over all steps. |
| `profile` | Profile step 5 separately. Compare the maximum Free and non-overlapped communication percentages over the eight ranks. |

Full acceptance requires exact parity, graph reuse, higher steady throughput,
lower peak allocation, Free below 2% and exposed communication below 5%.
Reserved memory is reported separately. Correctness failures stop training
before the benchmark. An unmet criterion returns exit code 2. For a single
diagnostic pair use `--phase check`, `--phase dynamic`, `--phase bench` or
`--phase profile`. Its exit status covers that phase alone. A partial run
always has `passed: false` in the full-gate report.

The input matrix covers one synthetic image and two decoder lengths. It does
not establish parity for arbitrary shapes or long-term optimizer state.
