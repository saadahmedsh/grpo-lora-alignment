"""
Module defining the GRPOTrainer for Zero-Critic RAG Alignment.
This module implements a custom Group Relative Policy Optimization training loop
from scratch, bypassing high-level wrappers. It integrates the policy model, verifier,
and custom mathematical operations to update the SLM weights.
"""

from typing import Any, Dict, List, Optional

import torch
from torch.optim import AdamW

from .math_ops import compute_advantages, compute_unbiased_kl_divergence
from .policy import PolicyModel
from .verifier import RuleBasedVerifier


class GRPOTrainer:
    """
    Custom Group Relative Policy Optimization (GRPO) training loop.

    This trainer orchestrates the generation of rollouts, scores them using a rule-based
    verifier, computes advantages, and performs policy gradient updates using a clipped
    surrogate objective and an unbiased KL divergence penalty.
    """

    def __init__(
        self,
        policy: PolicyModel,
        reference_policy: PolicyModel,
        verifier: RuleBasedVerifier,
        learning_rate: float = 1e-5,
        beta: float = 0.1,
        clip_ratio: float = 0.2,
        rollout_group_size: int = 4
    ) -> None:
        """
        Initializes the GRPOTrainer.

        Args:
            policy: The active policy model to be trained.
            reference_policy: The frozen reference model used for KL penalty.
            verifier: The scoring engine for generated responses.
            learning_rate: The learning rate for the optimizer.
            beta: The coefficient for the KL divergence penalty.
            clip_ratio: The clipping parameter for the PPO objective.
            rollout_group_size: The number of responses to generate per prompt.
        """
        self.policy: PolicyModel = policy
        self.reference_policy: PolicyModel = reference_policy
        self.verifier: RuleBasedVerifier = verifier
        self.learning_rate: float = learning_rate
        self.beta: float = beta
        self.clip_ratio: float = clip_ratio
        self.rollout_group_size: int = rollout_group_size

        # Reference policy must remain fixed and deterministic for a stable KL target.
        self.reference_policy.eval()
        for parameter in self.reference_policy.parameters():
            parameter.requires_grad_(False)

        self.optimizer: AdamW = AdamW(self.policy.parameters(), lr=self.learning_rate)

    def train_step(self, prompt_text: str, context_text: str) -> float:
        """
        Executes a single GRPO training step.

        Args:
            prompt_text: The formatted input string.
            context_text: The dense context for citation verification.

        Returns:
            The computed loss value for the step.
        """
        self.policy.train()

        device: torch.device = self.policy.base_model.device

        inputs: Dict[str, torch.Tensor] = self.policy.tokenizer(
            prompt_text, return_tensors="pt", padding=True, truncation=True
        ).to(device)

        input_ids: torch.Tensor = inputs["input_ids"]
        attention_mask: torch.Tensor = inputs["attention_mask"]

        group_input_ids: torch.Tensor = input_ids.repeat(self.rollout_group_size, 1)
        group_attention_mask: torch.Tensor = attention_mask.repeat(self.rollout_group_size, 1)

        generated_sequences: torch.Tensor = self.policy.generate(
            input_ids=group_input_ids,
            attention_mask=group_attention_mask,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7
        )

        prompt_length: int = input_ids.shape[1]
        completion_ids: torch.Tensor = generated_sequences[:, prompt_length:]

        eos_token_id: Optional[int] = self.policy.tokenizer.eos_token_id
        if eos_token_id is not None and completion_ids.shape[1] > 0:
            eos_mask: torch.Tensor = completion_ids.eq(eos_token_id)
            has_eos: torch.Tensor = eos_mask.any(dim=1, keepdim=True)
            first_eos_index: torch.Tensor = eos_mask.long().argmax(dim=1, keepdim=True)
            completion_positions: torch.Tensor = torch.arange(
                completion_ids.shape[1], device=device
            ).unsqueeze(0)
            completion_attention_mask: torch.Tensor = (
                (completion_positions <= first_eos_index) | (~has_eos)
            ).long()
        else:
            completion_attention_mask = (
                completion_ids != self.policy.tokenizer.pad_token_id
            ).long()

        generated_attention_mask: torch.Tensor = torch.cat(
            [group_attention_mask, completion_attention_mask], dim=1
        )
        decoded_responses: List[str] = self.policy.tokenizer.batch_decode(completion_ids, skip_special_tokens=True)

        raw_scores: List[float] = []
        for response in decoded_responses:
            score: float = self.verifier.verify(response, context_text)
            raw_scores.append(score)

        scores_tensor: torch.Tensor = torch.tensor(raw_scores, device=device, dtype=torch.float32)

        advantages: torch.Tensor = compute_advantages(scores_tensor)

        policy_outputs: Any = self.policy(input_ids=generated_sequences, attention_mask=generated_attention_mask)
        policy_logits: torch.Tensor = policy_outputs.logits

        with torch.no_grad():
            ref_outputs: Any = self.reference_policy(input_ids=generated_sequences, attention_mask=generated_attention_mask)
            ref_logits: torch.Tensor = ref_outputs.logits

        policy_log_probs: torch.Tensor = torch.log_softmax(policy_logits, dim=-1)
        ref_log_probs: torch.Tensor = torch.log_softmax(ref_logits, dim=-1)

        completion_policy_log_probs: torch.Tensor = policy_log_probs[:, prompt_length - 1 : -1, :]
        completion_ref_log_probs: torch.Tensor = ref_log_probs[:, prompt_length - 1 : -1, :]

        token_policy_log_probs: torch.Tensor = torch.gather(
            completion_policy_log_probs, dim=2, index=completion_ids.unsqueeze(2)
        ).squeeze(2)

        token_ref_log_probs: torch.Tensor = torch.gather(
            completion_ref_log_probs, dim=2, index=completion_ids.unsqueeze(2)
        ).squeeze(2)

        completion_mask: torch.Tensor = generated_attention_mask[:, prompt_length:].to(token_policy_log_probs.dtype)

        log_ratio: torch.Tensor = token_policy_log_probs - token_ref_log_probs.detach()
        ratio: torch.Tensor = torch.exp(log_ratio)

        unclipped_loss: torch.Tensor = ratio * advantages.unsqueeze(1)
        clipped_ratio: torch.Tensor = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio)
        clipped_loss: torch.Tensor = clipped_ratio * advantages.unsqueeze(1)

        pg_loss: torch.Tensor = - torch.min(unclipped_loss, clipped_loss)

        kl_div: torch.Tensor = compute_unbiased_kl_divergence(token_policy_log_probs, token_ref_log_probs)

        token_counts: torch.Tensor = completion_mask.sum(dim=1).clamp_min(1.0)
        masked_pg_loss: torch.Tensor = (pg_loss * completion_mask).sum(dim=1) / token_counts
        masked_kl_loss: torch.Tensor = (kl_div * completion_mask).sum(dim=1) / token_counts

        total_loss: torch.Tensor = masked_pg_loss.mean() + self.beta * masked_kl_loss.mean()

        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return float(total_loss.item())
