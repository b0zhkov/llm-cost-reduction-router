# QLoRA on 8 GB VRAM

This guide post-trains a 3B–4B local model (Gemma / Qwen / BgGPT class) on a consumer 8 GB GPU. Decision record: [ADR-007](adr/ADR-007-qlora-observability-load-testing.md).

The supported path is **SFT → DPO** with:

- 4-bit **NF4** weights and **double quantization**
- LoRA adapters (`r=16`, `alpha=32`) on attention and MLP projections
- **paged AdamW 8-bit** so optimizer spikes can leave VRAM
- **gradient checkpointing**, batch size 1, sequence length 1024

Always start with a dry-run. It checks the YAML, the JSONL schema, and the analytical VRAM budget without installing CUDA packages.

## Dry-run (no GPU)

```bash
pip install -e ".[dev]"
llm-router-qlora --config configs/qlora_8gb.yaml --dry-run
```

The planner prints a JSON summary with `weights_gb`, `lora_adapters_gb`, `optimizer_gb`, `activations_gb`, `kv_and_overhead_gb`, `total_gb`, and `fits_budget`. If `fits_budget` is false, the command exits non-zero.

fp16 LoRA of a 3.8B model already stores ~7.1 GiB of frozen weights. Full fine-tuning needs tens of GiB for gradients and AdamW moments. QLoRA keeps the frozen base near 1.8 GiB so activations and logits still fit.

## One-command verified 8 GB run

`--dry-run` only prints the analytical budget (about `3.44 GiB` SFT / `4.59 GiB` DPO on the default config). To record a **real** peak from your GPU:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[qlora]"
./scripts/run-qlora-8gb-verified.sh
```

The helper runs a short SFT job (`MAX_STEPS=8` by default) and writes
`docs/qlora-8gb-run-report.md` plus a JSON sidecar. The report includes GPU
model, driver/CUDA version, `torch.cuda.max_memory_allocated()`, an
`nvidia-smi` memory sample, the step-by-step loss curve, tokens/sec, and
elapsed time. Those files are produced only by a live CUDA run; this
repository does not commit invented `nvidia-smi` numbers.

Equivalent CLI:

```bash
llm-router-qlora --config configs/qlora_8gb.yaml --stage sft \
  --dataset data/sft_sample.jsonl --max-steps 8 \
  --record-report docs/qlora-8gb-run-report.md
```

`--record-report` is rejected on CPU-only machines and together with `--dry-run`.

## Live training

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[qlora]"

# Stage 1: supervised fine-tuning on bilingual rewrite / RAG samples
llm-router-qlora --config configs/qlora_8gb.yaml --stage sft \
  --dataset data/sft_sample.jsonl --output-dir models/qlora-sft

# Stage 2: preference alignment. Point dataset_path at DPO pairs.
llm-router-qlora --config configs/qlora_8gb.yaml --stage dpo \
  --dataset data/dpo_sample.jsonl --output-dir models/qlora-dpo
```

SFT rows are either `messages` (chat turns) or `prompt` + `completion`. DPO rows are `prompt`, `chosen`, and `rejected`. The sample files include English and Bulgarian sanitizer-style rewrites.

`[qlora]` is separate from `[train]` and `[serve]` so the gateway and ONNX router images stay slim.

## Why NF4 and double quantization

NF4 stores each frozen weight in 4 bits (0.5 bytes). bitsandbytes also stores a scale per block of 64 weights. Without double quantization those scales are fp32 (`4/64 = 0.0625` extra bytes per parameter). Double quantization compresses the scales to 8-bit and keeps a second-level fp32 scale, dropping the overhead to roughly `0.016` bytes per parameter. On a 3.8B model that is the difference between a comfortable 8 GB fit and an OOM once logits are allocated.

Compute stays in bf16 (`bnb_4bit_compute_dtype`). The frozen base is never materialized as a full fp16 checkpoint during training.

## Why paged AdamW 8-bit

AdamW keeps two moments per **trainable** parameter. LoRA already limits that set to the adapters (~0.04 GiB in fp16). 8-bit moments cut the optimizer footprint again. Paging moves optimizer state to CPU RAM when the CUDA allocator spikes, which is common on the first DPO step (chosen and rejected forwards).

Do not switch this config to `adamw_torch` on an 8 GB card unless the dry-run still reports `fits_budget: true`.

## OOM debugging

1. Re-run `llm-router-qlora --dry-run` and read `total_gb` versus `vram_limit_gb`.
2. Keep `quantization_bits: 4`, `quant_type: nf4`, and `double_quant: true`.
3. Keep `per_device_train_batch_size: 1` and raise `gradient_accumulation_steps` if you need a larger effective batch.
4. Cut `max_seq_len` from 1024 to 768 or 512. Sanitizer rewrites are the usual culprit.
5. Leave `gradient_checkpointing: true`. Disabling it stores every layer's activations.
6. Close other GPU processes (`nvidia-smi`). A desktop compositor can consume several hundred MiB.
7. For DPO, lower sequence length first. The estimator already multiplies activations because chosen and rejected sequences both run.
8. If the live trainer raises CUDA OOM, the CLI points back to this guide.

After adapters are trained, merge or export them for the local llama.cpp tier separately. Serving still goes through the gateway; QLoRA does not replace the ONNX router.
