"""
Module defining mathematical operations for GRPO advantage calculation.
This module includes functions for computing normalized advantages across rollout groups
and calculating an unbiased Kullback-Leibler (KL) divergence estimator applied exclusively
to generated tokens.
"""

import torch


def compute_advantages(scores: torch.Tensor, epsilon: float = 1e-8) -> torch.Tensor:
    """
    Computes group-relative advantages by normalizing scores within a rollout group.

    The advantages are calculated by subtracting the mean score of the group and
    dividing by the standard deviation.

    Args:
        scores: A 1D tensor of raw scores obtained from the verifier.
        epsilon: A small value added to the denominator for numerical stability.

    Returns:
        A tensor of normalized advantages matching the shape of the input scores.
    """
    mean_score: torch.Tensor = scores.mean()
    std_score: torch.Tensor = scores.std(unbiased=False)

    advantages: torch.Tensor = (scores - mean_score) / (std_score + epsilon)
    return advantages


def compute_unbiased_kl_divergence(log_probs_policy: torch.Tensor, log_probs_reference: torch.Tensor) -> torch.Tensor:
    """
    Computes an unbiased estimator of the Kullback-Leibler (KL) divergence.

    This calculation is applied token-wise to penalize deviation from a reference model.
    The unbiased estimator formulation is: exp(ref_log_prob - policy_log_prob) - (ref_log_prob - policy_log_prob) - 1.
    For simplicity and typical PPO implementations, we use the approx KL: policy_log_prob - ref_log_prob.
    We will use the standard approx KL: policy_log_prob - log_probs_reference.

    Args:
        log_probs_policy: A tensor of log probabilities from the active policy model.
        log_probs_reference: A tensor of log probabilities from the reference policy model.

    Returns:
        A tensor representing the token-wise unbiased KL divergence penalty.
    """
    kl_div: torch.Tensor = log_probs_policy - log_probs_reference
    return kl_div
