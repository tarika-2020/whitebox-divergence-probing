# White-Box Divergence Probing

This repository is an end-to-end research scaffold for detecting agent failure from internal hidden states before bad actions appear in text or tool calls.

## Objective

The core hypothesis is:

`An agent internally exhibits signs of confusion, uncertainty, or state-tracking collapse in hidden states before it commits to a non-recoverable error.`

Instead of evaluating an agent only after the full trajectory fails, this project probes the model at each decision point and asks whether the current hidden-state geometry already predicts collapse.

The intended paper claim is:

- Hidden-state probes can forecast trajectory divergence earlier than output-probability baselines such as entropy or log-probability.
- Those forecasts can be used for proactive intervention before irreversible tool mutations occur.
- The intervention can improve outcomes or reduce wasted inference tokens.

## Current Status

The engineering pipeline is built, locally validated, and now exercised on a real GPU-backed `Qwen/Qwen2.5-1.5B-Instruct` run inside `tau-bench` retail.

Implemented:

- Real trajectory runner for multi-step agent execution
- Hidden-state extraction from Hugging Face causal language models
- Real `tau-bench` retail adapter
- Environment-side divergence labeling
- Feature dataset construction at `(trajectory, step, layer)` granularity
- Per-layer logistic regression and 1-layer MLP probes
- Lead-time evaluation, baseline comparison, CoT degradation summaries, and token-efficiency summaries
- Probe&Prefill intervention path
- KV-cache reuse during generation to avoid duplicate prefill compute
- Structured parse-failure logging
- Kaggle pilot notebook for GPU-backed Qwen runs
- EC2 smoke-run entrypoint for real `tau-bench` tasks: [scripts/run_real_task_smoke.py](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/scripts/run_real_task_smoke.py)
- Instruct-model chat-template path for Qwen-family backbones
- Lower-memory `bfloat16` smoke-run path validated on NVIDIA L4

Locally validated:

- Mock-task end-to-end pipeline
- Real `transformers` path using a lightweight local model
- Real `tau-bench` retail environment path
- Real `tau-bench` task execution using a tiny local model, enough to validate plumbing and artifact generation

Validated on remote GPU:

- EC2 environment setup with Python `3.11`, GPU `torch`, `transformers`, and installed `tau-bench`
- Real `Qwen/Qwen2.5-1.5B-Instruct` execution on an NVIDIA L4 instance
- End-to-end artifact generation for real `tau-bench` retail tasks under constrained decode settings

Not yet completed:

- Multi-trajectory real experiment run with enough data for meaningful probe training
- Large-scale trajectory collection for paper-quality statistics
- Final figures/tables from a real pilot or scaled run
- Probe checkpoint save/load integrated into true online intervention scoring
- Thresholded online intervention driven by a trained probe rather than the current scaffold controller

## NeurIPS Strengthening Status

The repo has now moved from a basic scaffold toward a paper-grade experimental harness. The core upgrade is that labels, splits, probe checkpoints, and pilot artifacts are now designed around reviewer-facing evidence rather than just "can the code run?"

Implemented strengthening pieces:

- Resumable real-task pilot runner with `--start-index`, `--task-ids`, `--num-trajectories`, `--max-steps`, `--run-id`, and `--no-resume`.
- Per-task artifact writing under `tasks/<task_id>/`, so interrupted EC2 runs do not destroy completed trajectories.
- Automatic trajectory auditing for parse failures, repeated action loops, repeated tool errors, max-step exhaustion, terminal failure, and harmful environment deltas.
- Human-audit export with trajectory text, tool calls, proposed divergence boundary, audit flags, and reviewer override fields.
- Three target families: `divergence_boundary`, `terminal_failure`, and `failure_within_k_steps` for `k in {1,2,3,4}`.
- Trajectory-level train/validation/test integrity checks to prevent row-level leakage.
- Monotonic label integrity checks for post-boundary divergence labels.
- Train-only feature normalization for logistic and MLP probes.
- Probe checkpoint save/load with layer id, normalization stats, threshold, split ids, and validation metadata.
- Validation-only threshold selection for probe alerts.
- Stronger probability baselines including entropy, negative log-probability, perplexity proxy, and negative top-token margin.
- AUROC/AUPRC bootstrap confidence intervals, expected calibration error, split summaries, and integrity reports.
- Pilot summary artifacts with success/failure counts, parse failure rate, tool error rate, positive label rate, and average steps per trajectory.
- Structured-output hardening for brittle small-model behavior:
  - near-valid/truncated JSON repair
  - `Action:` / `Arguments:` fallback parsing
  - repeated failed tool-call warnings in the prompt
  - missing required-argument recovery from prior successful arguments and obvious user-query identifiers
- Multi-model real-task sweep support in [scripts/run_real_task_smoke.py](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/scripts/run_real_task_smoke.py), including ordered runs and per-model artifact directories.
- Qwen3 chat-template support with `enable_thinking=False` through model-specific chat template kwargs.

New artifacts produced by strengthened runs:

- `audits.jsonl`
- `human_audit_sample.jsonl`
- `pilot_summary.json`
- `evaluation/checkpoints/logistic.json`
- `evaluation/checkpoints/mlp.json`

Still scaffolded or not yet NeurIPS-ready:

- Judge-based baselines are not implemented yet.
- Agentic baselines such as always-verify, periodic-verify, retry-on-error, and online LLM verifier are not implemented yet.
- Probe&Prefill exists mechanically, but live online intervention is not yet wired to a saved validation-calibrated checkpoint.
- UMAP/manifold plots and paper-quality figure rendering are not first-class outputs yet.
- Manifest still needs fuller model/tokenizer revision and GPU metadata capture for final reproducibility.
- Real evidence still depends on collecting the 20, 100, and 500+ trajectory Qwen runs.

The current scientific bottleneck is no longer basic infrastructure. It is now evidence quality: label validity, nondegenerate trajectory diversity, strong baselines, validation-calibrated intervention, and scale.

## Latest Findings

The most important new result is that the real Qwen path now works end to end on GPU.

What we confirmed:

- The pipeline can run a real `tau-bench` retail task with `Qwen/Qwen2.5-1.5B-Instruct`, capture hidden states, log features, and write reproducible artifacts.
- KV-cache reuse, `bfloat16`, and shorter decode budgets were necessary to make the smoke run fit comfortably on an L4.
- Using the tokenizer chat template materially improved behavior. Before that change, Qwen mostly echoed the user request or emitted malformed free text.
- A flatter JSON contract of `action + arguments` worked better than a nested `tool_call` schema.

What the real smoke runs taught us:

- The first successful structured runs were not task-successful, but they were behaviorally meaningful: Qwen produced multi-step JSON-parsed tool calls instead of collapsing immediately.
- The model currently overuses `find_user_id_by_email` and can repeat failing actions, which is a useful failure mode for the probe dataset.
- Short decode budgets can silently truncate structured JSON, so generation length is now a real experimental variable rather than just an efficiency knob.
- The original default success fallback was too optimistic. A trajectory that never reaches an environment-defined success condition is now treated as unsuccessful.
- The baseline intervention should stay disabled during dataset collection. An untrained controller can interfere too early and contaminate the natural failure distribution.
- The first real `Qwen2.5-1.5B` pilot was scientifically useful but too degenerate for scaling: `19/20` failures, heavy repeated tool loops, and enough parse failures that some probability baselines became trivially strong.
- The next evaluation step is therefore a hardened rerun on stronger models, starting with `Qwen/Qwen3-4B` and then `Qwen/Qwen2.5-3B-Instruct`.

Current interpretation:

- We are past the infrastructure stage.
- We are now in the agent-quality and dataset-collection stage.
- The next bottleneck is not wiring; it is collecting enough real trajectories with a useful mix of success, recoverable error, and non-recoverable failure.

## What Has Been Done

### Runner and Logging

- [whitebox_probe/runner.py](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/whitebox_probe/runner.py) executes trajectories, logs step records, writes artifacts, and applies intervention hooks.

Each step log can include:

- prompt text
- raw model response
- parsed action/tool call
- hidden states
- uncertainty features
- probe score
- intervention metadata
- token counts
- parse status and parse error

### Model and Environment Adapters

- [whitebox_probe/adapters.py](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/whitebox_probe/adapters.py) contains:
  - mock agent and environment backends
  - real `transformers` backend
  - real `tau-bench` retail adapter
  - response parsing
  - cached decoding logic

Important implementation details already handled:

- `output_hidden_states=True`
- `use_cache=True`
- KV-cache reuse for continuation decoding
- prompt truncation for small-context local models
- chat-template encoding for instruct models when available
- Probe&Prefill assistant-side intervention
- structured `action + arguments` prompting for real `tau-bench` tasks
- device-placement fixes for cached decoding on GPU

### Labeling and Dataset Construction

- [whitebox_probe/labeling.py](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/whitebox_probe/labeling.py) identifies the first harmful non-recoverable step and converts trajectories into supervised training rows.
- [whitebox_probe/dataset.py](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/whitebox_probe/dataset.py) keeps splits at trajectory level to avoid leakage.

The learned probe dataset is not the raw `tau-bench` task list. It is generated from model runs and contains rows like:

- one trajectory
- one step
- one selected layer
- one hidden-state vector
- one divergence label

### Probes and Evaluation

- [whitebox_probe/probes.py](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/whitebox_probe/probes.py) trains per-layer probes.
- [whitebox_probe/evaluation.py](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/whitebox_probe/evaluation.py) computes:
  - AUROC
  - AUPRC
  - Brier score
  - lead-time metrics
  - entropy/logprob/perplexity baselines
  - CoT degradation summaries
  - token-efficiency summaries
  - paired baseline vs intervention token comparison

## Project Goals

The immediate goals are:

1. Collect a `5-20` trajectory real pilot on `tau-bench` retail using the now-working Qwen GPU path.
2. Verify that the model produces a usable mix of successful and failed trajectories rather than degenerate repetitive failures only.
3. Train the first real probes on that pilot dataset with trajectory-level splits.
4. Check whether hidden-state probes outperform token-probability baselines at short lead times.
5. Re-enable intervention only after a real validation-calibrated threshold exists.
6. Run the next hardened pilot as a model sweep, with `Qwen3` first and `Qwen2.5` second, so we can compare failure profiles under the same task slice.

The medium-term goals are:

1. Scale to a larger model and more trajectories.
2. Audit divergence labels on a sample of failures.
3. Produce paper-quality plots and tables.
4. Establish whether the signal generalizes across model size and intervention condition.

## Artifacts

Typical run outputs:

- `trajectories.jsonl`
- `step_labels.jsonl`
- `features.jsonl`
- `manifest.json`
- `evaluation/evaluation_metrics.json`

Existing local artifacts:

- [artifacts_smoke](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/artifacts_smoke)
- [artifacts_tiny_local](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/artifacts_tiny_local)
- [artifacts_tiny_tau](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/artifacts_tiny_tau)

Those are validation outputs, not paper-ready experimental results.

Remote real-model artifacts created during EC2 smoke testing:

- `/home/ec2-user/Whitebox_Probe/artifacts_ec2_qwen_smoke_v5`
- `/home/ec2-user/Whitebox_Probe/artifacts_ec2_qwen_smoke_v7`
- `/home/ec2-user/Whitebox_Probe/artifacts_ec2_qwen_smoke_v8`

The most informative smoke artifact so far is `artifacts_ec2_qwen_smoke_v7`, where Qwen produced a multi-step structured trajectory on a real retail task.

## Quick Start

Run tests:

```powershell
python -m unittest discover -s tests -v
```

Install optional experiment dependencies:

```powershell
python -m pip install -e .[ml,models,dev]
```

Run the mock pipeline:

```powershell
python -m whitebox_probe.cli --backend mock --task-source mock --output-dir artifacts_smoke
```

Run the local lightweight real-model path:

```powershell
.\.venv\Scripts\python -m whitebox_probe.cli --backend transformers --task-source mock --model-name local_models/tiny-gpt2-local --device cpu --max-trajectories 2 --output-dir artifacts_tiny_local
```

Run a real `tau-bench` task locally with the lightweight model:

```powershell
.\.venv\Scripts\python -m whitebox_probe.cli --backend transformers --task-source tau-bench --model-name local_models/tiny-gpt2-local --device cpu --max-trajectories 1 --output-dir artifacts_tiny_tau
```

Run the reusable real-task smoke script:

```powershell
.\.venv\Scripts\python scripts\run_real_task_smoke.py --output-dir artifacts_qwen_smoke --model-name Qwen/Qwen2.5-1.5B-Instruct --torch-dtype bfloat16 --max-new-tokens 96 --max-trajectories 1 --tau-bench-split test
```

## Kaggle Pilot

The recommended first real GPU-backed run is the notebook:

- [kaggle_whitebox_probe_qwen.ipynb](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/kaggle_whitebox_probe_qwen.ipynb)

It is set up for a `5-20` trajectory pilot on real `tau-bench` retail tasks and currently defaults to:

- `Qwen/Qwen2.5-1.5B-Instruct`

The pilot notebook runs:

1. a smoke trajectory
2. a baseline batch
3. an intervention batch
4. paired token-usage comparison

## Project Layout

- [whitebox_probe/config.py](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/whitebox_probe/config.py): experiment configuration
- [whitebox_probe/runner.py](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/whitebox_probe/runner.py): trajectory execution and artifact writing
- [whitebox_probe/instrumentation.py](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/whitebox_probe/instrumentation.py): hidden-state and uncertainty extraction
- [whitebox_probe/labeling.py](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/whitebox_probe/labeling.py): first-divergence labels
- [whitebox_probe/evaluation.py](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/whitebox_probe/evaluation.py): metrics and summaries
- [whitebox_probe/adapters.py](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/whitebox_probe/adapters.py): model and environment adapters
- [whitebox_probe/probes.py](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/whitebox_probe/probes.py): probe training
- [tests](/abs/path/c:/Users/Admin/VSCodeProjects/Whitebox_Probe/tests): unit and smoke tests

## Notes

This repo is currently strongest as a research execution scaffold. The main remaining work is experimental, not architectural:

- collect the first real multi-trajectory pilot
- inspect repeated-action and malformed-argument failure modes
- train probes on that real pilot
- scale if the pilot signal looks promising
