import pytest
import torch
import torch.nn.functional as F

from training.losses import circle_loss, info_nce


def _normalized(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(x, dim=-1)


def test_info_nce_lower_for_aligned_pairs():
    torch.manual_seed(0)
    anchor = _normalized(torch.randn(16, 32))
    aligned_positive = anchor.clone()  # perfect positives
    random_positive = _normalized(torch.randn(16, 32))  # unrelated

    aligned_loss = info_nce(anchor, aligned_positive)
    random_loss = info_nce(anchor, random_positive)

    assert aligned_loss.item() < random_loss.item()


def test_info_nce_is_finite_and_scalar():
    torch.manual_seed(1)
    anchor = _normalized(torch.randn(8, 16))
    positive = _normalized(torch.randn(8, 16))
    loss = info_nce(anchor, positive)
    assert loss.dim() == 0
    assert torch.isfinite(loss)


def test_circle_loss_lower_for_aligned_pairs():
    torch.manual_seed(2)
    anchor = _normalized(torch.randn(16, 32))
    aligned_positive = anchor.clone()
    random_positive = _normalized(torch.randn(16, 32))

    aligned_loss = circle_loss(anchor, aligned_positive)
    random_loss = circle_loss(anchor, random_positive)

    assert aligned_loss.item() < random_loss.item()


def test_circle_loss_rejects_batch_size_under_2():
    anchor = _normalized(torch.randn(1, 8))
    positive = _normalized(torch.randn(1, 8))
    with pytest.raises(ValueError, match="batch size >= 2"):
        circle_loss(anchor, positive)


def test_circle_loss_detaches_weighting_alphas():
    torch.manual_seed(3)
    a = _normalized(torch.randn(4, 8)).detach().requires_grad_(True)
    p = _normalized(torch.randn(4, 8)).detach().requires_grad_(True)

    loss = circle_loss(a, p, margin=0.25, gamma=64.0)
    loss.backward()
    grad_a_actual = a.grad.clone()

    a_ref = a.detach().requires_grad_(True)
    p_ref = p.detach().requires_grad_(True)
    sim = a_ref @ p_ref.T
    B = a_ref.shape[0]
    pos_mask = torch.eye(B, dtype=torch.bool)
    sim_det = sim.detach()
    alpha_p = torch.clamp(1.25 - sim_det, min=0.0)
    alpha_n = torch.clamp(sim_det + 0.25, min=0.0)
    logit_p = (-64.0 * alpha_p * (sim - 0.75)).masked_fill(~pos_mask, float("-inf"))
    logit_n = (64.0 * alpha_n * (sim - 0.25)).masked_fill(pos_mask, float("-inf"))
    ref_loss = F.softplus(torch.logsumexp(logit_n, dim=1) + torch.logsumexp(logit_p, dim=1)).mean()
    ref_loss.backward()

    assert torch.allclose(grad_a_actual, a_ref.grad, atol=1e-6)
