"""Command-line entrypoint for running a GRPO training loop."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Any

try:
    import mlflow
except ImportError:
    mlflow = None

from datasets import Dataset, load_dataset

from .data_pipeline import DataPipeline
from .policy import PolicyModel
from .trainer import GRPOTrainer
from .verifier import RuleBasedVerifier


def _load_training_dataset(source: str, split: str) -> Dataset:
    """Load a dataset from either a local JSON/JSONL file or a HF dataset name."""
    source_path = Path(source)
    if source_path.exists():
        dataset = load_dataset("json", data_files=str(source_path), split="train")
    else:
        dataset = load_dataset(source, split=split)

    question_candidates = ["question", "query"]
    context_candidates = ["context", "passage", "document", "text"]

    question_column = next((name for name in question_candidates if name in dataset.column_names), None)
    context_column = next((name for name in context_candidates if name in dataset.column_names), None)

    if question_column is None or context_column is None:
        required_columns = {"question", "context"}
        missing = required_columns.difference(dataset.column_names)
        missing_text = ", ".join(sorted(missing))
        available_columns = ", ".join(dataset.column_names)
        raise ValueError(
            "Dataset could not be mapped to required columns. "
            f"Missing: {missing_text}. Available: {available_columns}"
        )

    if question_column != "question" or context_column != "context":
        dataset = dataset.rename_columns(
            {
                question_column: "question",
                context_column: "context",
            }
        )

    missing = {"question", "context"}.difference(dataset.column_names)
    if missing:
        missing_text = ", ".join(sorted(missing))
        raise ValueError(f"Dataset is missing required columns: {missing_text}")

    return dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LoRA-GRPO training.")
    parser.add_argument(
        "--model-name",
        default="HuggingFaceTB/SmolLM2-135M-Instruct",
        help="Base model name/path.",
    )
    parser.add_argument(
        "--dataset",
        default="google/boolq",
        help="HF dataset name or local JSON/JSONL file path.",
    )
    parser.add_argument("--dataset-split", default="train", help="HF split name if --dataset is a remote dataset.")
    parser.add_argument("--max-steps", type=int, default=50, help="Number of optimization steps.")
    parser.add_argument("--max-samples", type=int, default=256, help="Cap dataset size for quick runs.")
    parser.add_argument("--rollout-group-size", type=int, default=4, help="Number of sampled completions per prompt.")
    parser.add_argument("--learning-rate", type=float, default=1e-5, help="Optimizer learning rate.")
    parser.add_argument("--beta", type=float, default=0.1, help="KL penalty coefficient.")
    parser.add_argument("--clip-ratio", type=float, default=0.2, help="PPO clipping ratio.")
    parser.add_argument("--log-every", type=int, default=10, help="Print loss every N steps.")
    parser.add_argument("--save-dir", default="artifacts/lora-grpo", help="Directory for saving LoRA adapter + tokenizer.")
    parser.add_argument("--log-dir", default="logs", help="Directory for run logs.")
    parser.add_argument("--run-name", default="", help="Optional run name used in log filename.")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow tracking.")
    parser.add_argument("--mlflow-tracking-uri", default="", help="MLflow tracking URI. Uses local ./mlruns if omitted.")
    parser.add_argument("--mlflow-experiment", default="zero-critic-rag-alignment", help="MLflow experiment name.")
    parser.add_argument("--mlflow-run-name", default="", help="Optional MLflow run name.")
    return parser.parse_args()


def _setup_logging(log_dir: str, run_name: str) -> Path:
    """Configure console and file logging for training runs."""
    log_directory = Path(log_dir)
    log_directory.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    safe_run_name = run_name.strip().replace(" ", "-") if run_name else "train"
    log_path = log_directory / f"{safe_run_name}-{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
    )
    return log_path


def _start_mlflow_run(args: argparse.Namespace, dataset_size: int) -> bool:
    """Initialize MLflow run and log static parameters."""
    if args.no_mlflow:
        logging.info("MLflow disabled by --no-mlflow")
        return False

    if mlflow is None:
        logging.warning("MLflow is not available. Install dependencies or run with --no-mlflow.")
        return False

    if args.mlflow_tracking_uri:
        mlflow.set_tracking_uri(args.mlflow_tracking_uri)

    mlflow.set_experiment(args.mlflow_experiment)
    run_name = args.mlflow_run_name or args.run_name or None
    mlflow.start_run(run_name=run_name)

    params: dict[str, Any] = {
        "model_name": args.model_name,
        "dataset": args.dataset,
        "dataset_split": args.dataset_split,
        "dataset_size": dataset_size,
        "max_steps": args.max_steps,
        "max_samples": args.max_samples,
        "rollout_group_size": args.rollout_group_size,
        "learning_rate": args.learning_rate,
        "beta": args.beta,
        "clip_ratio": args.clip_ratio,
        "save_dir": args.save_dir,
    }
    mlflow.log_params(params)
    logging.info("MLflow run started (experiment=%s)", args.mlflow_experiment)
    return True


def main() -> None:
    args = parse_args()
    log_path = _setup_logging(args.log_dir, args.run_name)
    logging.info("Starting GRPO training")
    logging.info("Log file: %s", log_path)
    logging.info("model=%s dataset=%s split=%s", args.model_name, args.dataset, args.dataset_split)

    dataset = _load_training_dataset(args.dataset, args.dataset_split)
    if args.max_samples > 0 and len(dataset) > args.max_samples:
        dataset = dataset.select(range(args.max_samples))
    dataset_size = len(dataset)
    logging.info("Loaded dataset with %d samples", dataset_size)
    mlflow_enabled = _start_mlflow_run(args, dataset_size)
    formatted_dataset = DataPipeline(dataset).prepare_dataset()

    policy = PolicyModel(model_name_or_path=args.model_name)
    reference_policy = PolicyModel(model_name_or_path=args.model_name)
    verifier = RuleBasedVerifier()

    trainer = GRPOTrainer(
        policy=policy,
        reference_policy=reference_policy,
        verifier=verifier,
        learning_rate=args.learning_rate,
        beta=args.beta,
        clip_ratio=args.clip_ratio,
        rollout_group_size=args.rollout_group_size,
    )

    prepared_dataset_size = len(formatted_dataset)
    if prepared_dataset_size == 0:
        raise ValueError("Dataset is empty.")

    try:
        for step in range(args.max_steps):
            row = formatted_dataset[step % prepared_dataset_size]
            loss = trainer.train_step(prompt_text=row["prompt"], context_text=row["context"])
            if step % args.log_every == 0:
                logging.info("step=%d loss=%.6f", step, loss)
                if mlflow_enabled:
                    mlflow.log_metric("loss", loss, step=step)

        save_dir = Path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        policy.model.save_pretrained(save_dir)
        policy.tokenizer.save_pretrained(save_dir)
        logging.info("Saved adapter and tokenizer to: %s", save_dir)

        if mlflow_enabled:
            mlflow.log_artifacts(str(save_dir), artifact_path="model")
            mlflow.log_artifact(str(log_path), artifact_path="logs")
    finally:
        if mlflow_enabled:
            mlflow.end_run()
            logging.info("MLflow run ended")

    logging.info("Training completed")


if __name__ == "__main__":
    main()
