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
    Computes a token-wise unbiased KL estimator used by GRPO-style objectives.

    This estimator matches: exp(ref_log_prob - policy_log_prob)
    - (ref_log_prob - policy_log_prob) - 1.

    Args:
        log_probs_policy: A tensor of log probabilities from the active policy model.
        log_probs_reference: A tensor of log probabilities from the reference policy model.

    Returns:
        A tensor representing the token-wise unbiased KL divergence penalty.
    """
    ref_minus_policy: torch.Tensor = log_probs_reference - log_probs_policy
    kl_div: torch.Tensor = torch.exp(ref_minus_policy) - ref_minus_policy - 1.0
    return kl_div
