SHELL := /bin/bash
PROJECT_ROOT := /user/saad.ahmad/u18313/grpo/grpo-lora-alignment

.PHONY: sync test train train-small sbatch submit logs clean

sync:
	cd $(PROJECT_ROOT) && uv sync

test:
	cd $(PROJECT_ROOT) && uv run pytest -q

train:
	cd $(PROJECT_ROOT) && uv run zcrag-train

train-small:
	cd $(PROJECT_ROOT) && uv run zcrag-train \
		--model-name HuggingFaceTB/SmolLM2-135M-Instruct \
		--dataset google/boolq \
		--dataset-split train \
		--max-steps 50 \
		--max-samples 256 \
		--save-dir artifacts/lora-grpo \
		--log-dir logs \
		--run-name local-small

sbatch:
	cd $(PROJECT_ROOT) && sbatch train.sbatch

submit: sbatch

logs:
	cd $(PROJECT_ROOT) && ls -lah logs slurm_files 2>/dev/null || true

clean:
	cd $(PROJECT_ROOT) && rm -rf .pytest_cache
