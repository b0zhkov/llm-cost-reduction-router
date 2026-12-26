# ADR-004: Cost-sensitive routing loss, temperature scaling, and leakage-free splits

- Status: Accepted
- Date: 2026-12-26
- Deciders: Georgi Bozhkov

## Context

ADR-001 requires a calibrated `p_local` and an explicit Pareto threshold `tau`. A vanilla encoder trained with unweighted binary cross-entropy does not match the economics of this gateway:

- A **false positive** (route local when the local tier is not good enough) is a silent quality miss. Sanitizer rewrites and bilingual legal answers are exactly the traffic where that miss is expensive.
- A **false negative** (route frontier when local would have sufficed) only spends extra tokens. That cost is real, and it is smaller than a quality incident.

Softmax / sigmoid scores from DeBERTa, ModernBERT, or the CI `tiny` backbone are also not probabilities. Without a post-hoc map, `tau` cannot be moved when the cost of a miss changes, and reliability diagrams from two model versions are not comparable.

A third failure mode is **data leakage**. Sanitizer and RAG traffic produce paraphrases, translations, and lightly edited variants of the same underlying task. A random row split puts near-duplicates in train and test, inflates AUROC, and ships a `tau` that collapses on the first unseen prompt family.

## Decision

Train the router as a binary classifier of `local_sufficient` with three coupled choices.

### 1. Asymmetric `CostSensitiveBCELoss`

Let `z` be the router logit, `p = σ(z)`, and `y ∈ {0, 1}` the label (`1` means the local tier is sufficient). The per-example loss is class-weighted binary cross-entropy:

```text
L(z, y) = -[ w_fn * y * log σ(z) + w_fp * (1 - y) * log(1 - σ(z)) ]
```

Defaults are `w_fp = 2.0` and `w_fn = 1.0`. Raising `w_fp` makes the optimizer pay more when it assigns high `p` to a prompt that needed the frontier tier. The operating point can still be moved later with `tau`; the loss only biases learning toward the cheaper mistake.

This is ordinary weighted BCE, not a custom surrogate. It stays compatible with `BCEWithLogitsLoss`, ONNX export (the loss is training-only), and later cost matrices if product data revises the 2:1 ratio.

### 2. Post-hoc `TemperatureScaler`

After training, freeze the encoder and fit a single scalar `T > 0` on **validation** logits by minimizing negative log-likelihood with L-BFGS:

```text
p_calibrated = σ(z / T)
T* = argmin_T  NLL(σ(z_val / T), y_val)
```

Temperature scaling does not change ranking (AUROC is invariant) and does change ECE, Brier score, and the meaning of `tau`. Fit on validation only. Test data is reserved for the Pareto report and the CI regression gate.

Report `ece_before`, `ece_after`, Brier score, and reliability bins in `router_metadata.json` and the evaluation report.

### 3. Group-aware, leakage-free splits

Every benchmark row carries a `group_id`. Paraphrases, Bulgarian translations, and lightly edited variants of the same task share that id. `split_by_group()` assigns whole groups to train, validation, or test, stratified by the group's majority label (and language / domain when the stratum is large enough). An explicit assertion fails the run if any `group_id` appears in more than one split.

The CI `tiny` backbone and the production HuggingFace backbones (`microsoft/deberta-v3-small`, `answerdotai/ModernBERT-base`, `xlm-roberta-base`) share this dataset contract, loss, calibration, and split logic. Only the encoder changes.

## Alternatives considered

| Alternative | Why it was rejected |
| --- | --- |
| Unweighted BCE | Treats a quality miss and an extra frontier call as equal. The gateway's cost matrix is not symmetric. |
| Focal loss only | Down-weights easy examples; it does not encode that FP local routing is the expensive error. |
| Platt scaling / isotonic regression | More flexible, easier to overfit on a few hundred validation rows. Temperature scaling is the standard one-parameter map for neural logits. |
| Calibrate on the test split | Leaks the operating-point evaluation into the calibrator and invalidates the CI gate. |
| Random row-level train/test split | Paraphrase leakage; reported AUROC would not survive contact with new prompt families. |
| Argmax / uncalibrated `p > 0.5` | Repeats the Phase 0 rejection in ADR-001: no Pareto knob, scores are not probabilities. |

## Consequences

- Training code must expose `CostSensitiveBCELoss(fp_weight=2.0, fn_weight=1.0)` and persist the weights with the run.
- Serving uses `σ(z / T)` from `router_metadata.json`, never the raw sigmoid, before comparing with `tau`.
- Dataset loaders must refuse a split that shares `group_id` values across train, validation, and test.
- CI trains the `tiny` backbone on CPU, fits `T` on validation, and fails the Pareto regression gate if quality retention or ONNX parity regresses.
- HuggingFace weights stay in the optional `hf` extra so the default test job does not pull CUDA wheels.
