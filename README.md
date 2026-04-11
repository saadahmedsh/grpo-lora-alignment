# Zero-Critic RAG Alignment

## Overview

This repository provides a modular, PyTorch-based framework for "Zero-Critic RAG Alignment via LoRA-GRPO".
The primary objective is to align a Small Language Model (SLM) to generate accurately formatted JSON responses
and correctly cite contextual information from dense, industry-level financial reports. The framework utilizes
Low-Rank Adaptation (LoRA) and a custom implementation of Group Relative Policy Optimization (GRPO).

## Project Requirements and Architecture

- **Package Management:** The project uses `uv` exclusively. The structure conforms to standard Python
  packaging practices.
- **Custom GRPO Training:** Includes a ground-up GRPO implementation, eliminating dependencies on high-level
  wrappers like TRL.
- **Core Modules:**
  - **Policy Model (`src/zero_critic_rag_alignment/policy.py`):** Configures an SLM (such as Qwen-2.5-0.5B)
    with LoRA (`peft`), applying bfloat16 precision and gradient checkpointing for memory efficiency.
  - **Rule-Based Verifier (`src/zero_critic_rag_alignment/verifier.py`):** A deterministic Python scoring
    engine validating JSON schema adherence and citation accuracy against provided contexts.
  - **Math Operations (`src/zero_critic_rag_alignment/math_ops.py`):** Provides functions for calculating
    an approximate KL-divergence term applied to generated tokens, and implements advantage normalization
    across rollout groups.
  - **Data Pipeline (`src/zero_critic_rag_alignment/data_pipeline.py`):** Ingests and processes chunked
    financial document data into structured RAG prompt templates.
  - **GRPO Trainer (`src/zero_critic_rag_alignment/trainer.py`):** Orchestrates the forward pass, score
    calculation, KL penalty computation, and optimization steps over the policy model.
- **Hardware Optimization:** Designed to run on a single consumer GPU by utilizing mixed precision and
  gradient checkpointing, while maintaining an architecture suitable for simulated multi-GPU Distributed
  Data Parallel (DDP) scaling.

## Project Structure

```text
zero-critic-rag-alignment/
├── README.md
├── pyproject.toml
├── uv.lock
├── configs/
├── tests/
│   └── test_imports.py
└── src/
    └── zero_critic_rag_alignment/
        ├── __init__.py
        ├── data_pipeline.py
        ├── math_ops.py
        ├── policy.py
        ├── trainer.py
        └── verifier.py
```

## Setup Instructions

Bootstrap the development environment using `uv` with the following commands:

```bash
uv init zero_critic_rag_alignment --lib
cd zero_critic_rag_alignment
uv add torch transformers peft accelerate datasets pydantic
uv add pytest --dev
```

## Running Tests

To verify that the environment is configured correctly and modules are importing successfully, execute the test suite:

```bash
uv run pytest tests/
```

## Running RL Training

The repository now includes a runnable GRPO entrypoint.

Smallest practical non-finance baseline (default settings):

```bash
uv run zcrag-train
```

This uses:

- Model: `HuggingFaceTB/SmolLM2-135M-Instruct`
- Dataset: `google/boolq` (non-finance)
- Steps: `50`
- Max samples: `256`

You can override all values from the CLI:

```bash
uv run zcrag-train \
  --model-name HuggingFaceTB/SmolLM2-135M-Instruct \
  --dataset google/boolq \
  --dataset-split train \
  --max-steps 50 \
  --max-samples 256 \
  --rollout-group-size 4 \
  --learning-rate 1e-5 \
  --beta 0.1 \
  --clip-ratio 0.2 \
  --save-dir artifacts/lora-grpo
```

You can also point `--dataset` to a local JSON/JSONL file.

### Required Dataset Schema

Training data must contain these columns (or mappable equivalents):

- `question`: User question.
- `context`: Context chunk used for citation verification.

The loader also auto-maps common names such as `passage`, `document`, or `text` into `context`.

For a local JSONL file, each line should look like:

```json
{"question":"What was 2024 revenue?","context":"Revenue for 2024 was $1.2B. Gross margin improved by 3 points."}
```

### Notes Before First Run

- Start with a small model and small `--max-steps` to validate your pipeline.
- The verifier currently gives binary reward (`1.0` or `0.0`) based on strict JSON+citation checks, so reward sparsity is expected.
- This script saves the LoRA adapter and tokenizer to `--save-dir`.

## Running With Slurm (sbatch)

A ready-to-use Slurm script is provided at `train.sbatch`, based on your A100 template.

Submit directly:

```bash
sbatch train.sbatch
```

The script:

- Uses `A100:1` on partition `grete`
- Creates `slurm_files`, `logs`, `checkpoints`, `mlruns`, and `artifacts`
- Activates `.venv`
- Runs `uv run zcrag-train` with the smallest non-finance defaults

## Makefile Shortcuts

Use the included `Makefile` for common workflows:

```bash
make sync        # install/update dependencies
make test        # run tests
make train       # run default training locally
make train-small # explicit tiny local run
make train-mlflow # run tiny training with explicit MLflow URI support
make mlflow-ui   # launch MLflow UI on port 5000
make sbatch      # submit train.sbatch
make logs        # list logs/slurm outputs
```

## MLflow Tracking

MLflow support is built into the training CLI.

Default behavior:

- If `mlflow` is installed, each run logs params, periodic loss metrics, model artifacts, and log files.
- If no tracking URI is provided, MLflow uses the default local store (`./mlruns`).

Examples:

```bash
# Local tracking (writes to ./mlruns)
uv run zcrag-train --run-name local-mlflow

# Remote tracking server
uv run zcrag-train \
  --run-name remote-mlflow \
  --mlflow-tracking-uri http://your-mlflow-server:5000

# Disable MLflow
uv run zcrag-train --no-mlflow
```

To view local runs:

```bash
make mlflow-ui
```

For sbatch runs, set the tracking URI before submission if needed:

```bash
export MLFLOW_TRACKING_URI=http://your-mlflow-server:5000
make sbatch
```
