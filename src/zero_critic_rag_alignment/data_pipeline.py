"""
Module defining the DataPipeline for Zero-Critic RAG Alignment.
This module provides a loader designed to ingest chunked financial documents and
format them using a standard RAG prompt template.
"""

from typing import Any, Dict, List

from datasets import Dataset


class DataPipeline:
    """
    A data processing pipeline for preparing chunked documents and prompts.

    This class wraps a HuggingFace Dataset, formatting input questions and corresponding
    context chunks into standardized prompt structures suitable for language model generation.
    """

    def __init__(self, dataset: Dataset) -> None:
        """
        Initializes the DataPipeline with a raw dataset.

        Args:
            dataset: A HuggingFace Dataset containing raw question and context data.
        """
        self.dataset: Dataset = dataset

    def format_prompt(self, question: str, context: str) -> str:
        """
        Formats a question and context into a standard RAG prompt.

        Args:
            question: The user query.
            context: The chunked financial document text.

        Returns:
            A formatted string ready for tokenization.
        """
        prompt: str = (
            "You are a financial analysis assistant. Provide a highly accurate answer "
            "to the following question using only the provided context. Your response "
            "MUST be a valid JSON object containing exactly two keys: 'answer' (a string) "
            "and 'citations' (a list of strings containing exact sentences from the context).\n\n"
            f"Context: {context}\n\n"
            f"Question: {question}\n\n"
            "Response:"
        )
        return prompt

    def prepare_dataset(self) -> Dataset:
        """
        Processes the entire dataset by formatting each row with the RAG prompt.

        Returns:
            A new Dataset with a 'prompt' column added.
        """
        def apply_format(row: Dict[str, Any]) -> Dict[str, Any]:
            prompt: str = self.format_prompt(row["question"], row["context"])
            row["prompt"] = prompt
            return row

        formatted_dataset: Dataset = self.dataset.map(apply_format)
        return formatted_dataset
