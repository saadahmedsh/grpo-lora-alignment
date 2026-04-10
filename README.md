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
    an unbiased KL-divergence estimator applied to generated tokens, and implements advantage normalization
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
