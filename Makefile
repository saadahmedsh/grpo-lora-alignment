SHELL := /bin/bash
PROJECT_ROOT := /user/saad.ahmad/u18313/grpo/grpo-lora-alignment

.PHONY: sync test train train-small train-mlflow mlflow-ui sbatch submit logs clean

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

train-mlflow:
	cd $(PROJECT_ROOT) && uv run zcrag-train \
		--model-name HuggingFaceTB/SmolLM2-135M-Instruct \
		--dataset google/boolq \
		--dataset-split train \
		--max-steps 50 \
		--max-samples 256 \
		--save-dir artifacts/lora-grpo \
		--log-dir logs \
		--run-name local-mlflow \
		--mlflow-tracking-uri "$(MLFLOW_TRACKING_URI)"

mlflow-ui:
	cd $(PROJECT_ROOT) && uv run mlflow ui --backend-store-uri ./mlruns --host 0.0.0.0 --port 5000

sbatch:
	cd $(PROJECT_ROOT) && sbatch train.sbatch

submit: sbatch

logs:
	cd $(PROJECT_ROOT) && ls -lah logs slurm_files 2>/dev/null || true

clean:
	cd $(PROJECT_ROOT) && rm -rf .pytest_cache
