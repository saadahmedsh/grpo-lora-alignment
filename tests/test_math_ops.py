import torch

from zero_critic_rag_alignment.math_ops import (
    compute_advantages,
    compute_unbiased_kl_divergence,
)


def test_compute_advantages_normalizes_group() -> None:
    scores = torch.tensor([0.0, 1.0, 2.0, 3.0], dtype=torch.float32)

    advantages = compute_advantages(scores)

    assert torch.isclose(advantages.mean(), torch.tensor(0.0), atol=1e-6)
    assert torch.isclose(advantages.std(unbiased=False), torch.tensor(1.0), atol=1e-6)


def test_compute_advantages_constant_scores_returns_zero_vector() -> None:
    scores = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)

    advantages = compute_advantages(scores)

    assert torch.allclose(advantages, torch.zeros_like(scores))


def test_unbiased_kl_matches_closed_form() -> None:
    policy = torch.tensor([-1.2, -0.8, -0.4], dtype=torch.float32)
    reference = torch.tensor([-1.0, -1.0, -1.0], dtype=torch.float32)

    result = compute_unbiased_kl_divergence(policy, reference)
    expected = torch.exp(reference - policy) - (reference - policy) - 1.0

    assert torch.allclose(result, expected, atol=1e-6)


def test_unbiased_kl_is_zero_when_log_probs_match() -> None:
    values = torch.tensor([-0.5, -0.2, -0.1], dtype=torch.float32)

    result = compute_unbiased_kl_divergence(values, values)

    assert torch.allclose(result, torch.zeros_like(values), atol=1e-7)
