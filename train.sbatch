#!/bin/bash
#SBATCH --job-name=zcrag_training
#SBATCH -t 20:00:00
#SBATCH -p grete
#SBATCH -G A100:1
#SBATCH --mem-per-gpu=32G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mail-type=all
#SBATCH --mail-user=saadahmadsh321@gmail.com
#SBATCH --output=./slurm_files/slurm-%x-%j.out
#SBATCH --error=./slurm_files/slurm-%x-%j.err

set -euo pipefail

# Ensure directories exist
mkdir -p slurm_files
mkdir -p checkpoints
mkdir -p mlruns
mkdir -p logs
mkdir -p artifacts

# Run from repository root
cd /user/saad.ahmad/u18313/grpo/grpo-lora-alignment

# Activate environment
source .venv/bin/activate

echo "Starting GRPO training at $(date)"
echo "Running on $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'No GPU found')"
echo "Model: HuggingFaceTB/SmolLM2-135M-Instruct | Dataset: google/boolq | Steps: 50"
echo "MLflow tracking URI: ${MLFLOW_TRACKING_URI:-local-default}"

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
  --save-dir artifacts/lora-grpo \
  --log-dir logs \
  --run-name sbatch-a100 \
  --mlflow-tracking-uri "${MLFLOW_TRACKING_URI:-}"

echo "Training finished at $(date)"
