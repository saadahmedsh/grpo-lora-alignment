"""
Module defining the PolicyModel for Zero-Critic RAG Alignment.
This module sets up a Small Language Model (SLM) with Low-Rank Adaptation (LoRA),
configured for bfloat16 mixed precision and gradient checkpointing to optimize
memory usage on a single consumer GPU, while supporting simulated DDP execution.
"""

from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer


class PolicyModel(nn.Module):
    """
    A wrapper class for configuring a Small Language Model with LoRA and memory optimizations.

    This class loads a pre-trained causal language model, applies LoRA configuration via the peft library,
    and sets up gradient checkpointing for memory-efficient training.
    """

    def __init__(self, model_name_or_path: str, lora_r: int = 16, lora_alpha: int = 32, lora_dropout: float = 0.05, device_map: str = "auto") -> None:
        """
        Initializes the PolicyModel.

        Args:
            model_name_or_path: The HuggingFace model identifier or local path.
            lora_r: The rank of the LoRA update matrices.
            lora_alpha: The alpha scaling parameter for LoRA.
            lora_dropout: The dropout probability for LoRA layers.
            device_map: The device map strategy for model loading.
        """
        super().__init__()

        self.model_name_or_path: str = model_name_or_path
        self.tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path, trust_remote_code=True)

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.base_model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            self.model_name_or_path,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            trust_remote_code=True
        )

        self.base_model.gradient_checkpointing_enable()

        self.lora_config: LoraConfig = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM"
        )

        self.model: PeftModel = get_peft_model(self.base_model, self.lora_config)
        self.model.print_trainable_parameters()

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, labels: Optional[torch.Tensor] = None) -> Any:
        """
        Performs a forward pass through the LoRA-adapted model.

        Args:
            input_ids: A tensor of input token IDs.
            attention_mask: An optional tensor of attention masks.
            labels: An optional tensor of target token IDs.

        Returns:
            The output from the underlying model, which includes logits and optionally loss.
        """
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

    def generate(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, max_new_tokens: int = 512, **kwargs: Any) -> torch.Tensor:
        """
        Generates text sequences given input prompt tokens.

        Args:
            input_ids: A tensor of input token IDs.
            attention_mask: An optional tensor of attention masks.
            max_new_tokens: The maximum number of new tokens to generate.
            **kwargs: Additional generation parameters.

        Returns:
            A tensor containing the generated token IDs.
        """
        with torch.no_grad():
            output: torch.Tensor = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                **kwargs
            )
        return output
