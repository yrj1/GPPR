"""Parameter-free alternating position/heading refinement for V5.4 outputs.

This module deliberately contains no trainable layers.  It consumes the
predictions already produced by a frozen V5.4 grid checkpoint and alternates:

1. estimate heading from local map points around the current centre;
2. optionally mix a weak heading-head prior;
3. convert every local map point into a centre vote;
4. update the centre with the learned (pre-Huber) gate weights.

No ground-truth value is accepted by the API, which makes accidental test-time
label use impossible inside the refinement routine.
"""
from __future__ import annotations

import torch

from gppr.geometry import rotate_image_offsets_to_map


def _unit(vector: torch.Tensor, fallback: torch.Tensor, eps: float = 1e-8):
    """Normalize 2-D vectors, using an already valid fallback near zero."""
    norm = vector.float().norm(dim=-1, keepdim=True)
    normalized = vector.float() / norm.clamp_min(eps)
    return torch.where((norm <= eps).expand_as(normalized), fallback.float(), normalized)


def fixed_center_direction(
    image_offsets: torch.Tensor,
    local_positions: torch.Tensor,
    center: torch.Tensor,
    local_weights: torch.Tensor,
    fallback_direction: torch.Tensor,
    eps: float = 1e-8,
):
    """Solve the weighted 2-D rotation while holding translation fixed.

    The sign convention matches Bearing-UAV and
    ``rotate_image_offsets_to_map``.
    """
    if image_offsets.ndim != 2 or image_offsets.shape[-1] != 2:
        raise ValueError("image_offsets must be [N,2]")
    if local_positions.ndim != 3 or local_positions.shape[-1] != 2:
        raise ValueError("local_positions must be [B,N,2]")
    if center.shape != (local_positions.shape[0], 2):
        raise ValueError("center must be [B,2]")
    if local_weights.shape != local_positions.shape[:2]:
        raise ValueError("local_weights must be [B,N]")

    weights = local_weights.float().clamp_min(0)
    weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(eps)
    displacement = local_positions.float() - center.float().unsqueeze(1)
    offsets = image_offsets.float().unsqueeze(0)
    dot = (displacement * offsets).sum(dim=-1)
    cross = (
        displacement[..., 0] * offsets[..., 1]
        - displacement[..., 1] * offsets[..., 0]
    )
    cosine_score = (weights * dot).sum(dim=1)
    sine_score = (weights * cross).sum(dim=1)
    score = torch.stack([cosine_score, sine_score], dim=-1)
    strength = score.norm(dim=-1)
    direction = _unit(score, fallback_direction, eps=eps)
    degenerate = strength <= eps
    return direction, strength, degenerate


def moment_matched_covariance(
    votes: torch.Tensor,
    observation_covariances: torch.Tensor,
    weights: torch.Tensor,
    center: torch.Tensor,
    jitter: float = 1e-6,
):
    """Return mixture covariance without treating correlated experts as IID."""
    covariances = observation_covariances.float()
    votes = votes.float()
    weights = weights.float()
    residual = votes - center.float().unsqueeze(1)
    between = residual.unsqueeze(-1) * residual.unsqueeze(-2)
    covariance = torch.einsum(
        "bn,bnxy->bxy", weights, covariances + between
    )
    eye = torch.eye(2, dtype=covariance.dtype, device=covariance.device)
    return covariance + jitter * eye.unsqueeze(0)


def cycle_refine_v52_output(
    output: dict[str, torch.Tensor],
    iterations: int = 2,
    heading_prior_weight: float = 0.0,
    position_damping: float = 1.0,
):
    """Refine a V5.4 output without adding parameters or using labels.

    ``iterations=0`` exactly returns the learned-gate centre
    (``initial_position``) and its puzzle direction.
    """
    if iterations < 0:
        raise ValueError("iterations must be non-negative")
    if not 0.0 <= heading_prior_weight <= 1.0:
        raise ValueError("heading_prior_weight must be in [0,1]")
    if not 0.0 < position_damping <= 1.0:
        raise ValueError("position_damping must be in (0,1]")

    required = (
        "initial_position",
        "puzzle_direction",
        "direction",
        "global_position",
        "local_positions",
        "canonical_image_offsets",
        "base_weights",
        "observation_covariances",
    )
    missing = [name for name in required if name not in output]
    if missing:
        raise KeyError(f"V5.4 output is missing: {missing}")

    center = output["initial_position"].float()
    direction = _unit(
        output["puzzle_direction"].float(),
        torch.tensor([1.0, 0.0], device=center.device).expand_as(center),
    )
    heading_head = _unit(output["direction"].float(), direction)
    local_positions = output["local_positions"].float()
    canonical = output["canonical_image_offsets"].float()
    base_weights = output["base_weights"].float()
    base_weights = base_weights / base_weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
    local_weights = base_weights[:, 1:]

    position_history = [center]
    direction_history = [direction]
    strength_history = []
    degenerate_history = []

    for _ in range(iterations):
        geometric_direction, strength, degenerate = fixed_center_direction(
            canonical,
            local_positions,
            center,
            local_weights,
            direction,
        )
        mixed_direction = (
            (1.0 - heading_prior_weight) * geometric_direction
            + heading_prior_weight * heading_head
        )
        direction = _unit(mixed_direction, geometric_direction)
        rotated_offsets = rotate_image_offsets_to_map(canonical, direction)
        offsets = torch.cat(
            [rotated_offsets.new_zeros(rotated_offsets.shape[0], 1, 2), rotated_offsets],
            dim=1,
        )
        observations = torch.cat(
            [output["global_position"].float().unsqueeze(1), local_positions], dim=1
        )
        votes = observations - offsets
        proposal = torch.einsum("bn,bni->bi", base_weights, votes)
        center = (1.0 - position_damping) * center + position_damping * proposal
        position_history.append(center)
        direction_history.append(direction)
        strength_history.append(strength)
        degenerate_history.append(degenerate)

    rotated_offsets = rotate_image_offsets_to_map(canonical, direction)
    offsets = torch.cat(
        [rotated_offsets.new_zeros(rotated_offsets.shape[0], 1, 2), rotated_offsets],
        dim=1,
    )
    observations = torch.cat(
        [output["global_position"].float().unsqueeze(1), local_positions], dim=1
    )
    votes = observations - offsets
    covariance = moment_matched_covariance(
        votes,
        output["observation_covariances"],
        base_weights,
        center,
    )
    local_fitted = center.unsqueeze(1) + rotated_offsets
    fit_rmse = (
        (local_positions - local_fitted).square().sum(dim=-1).mean(dim=1).sqrt()
    )
    constrained = center.unsqueeze(1) + offsets

    return {
        "position": center,
        "direction": direction,
        "covariance": covariance,
        "weights": base_weights,
        "center_votes": votes,
        "offsets": offsets,
        "constrained_coordinates": constrained,
        "local_fit_rmse_norm": fit_rmse,
        "position_history": torch.stack(position_history, dim=1),
        "direction_history": torch.stack(direction_history, dim=1),
        "strength_history": (
            torch.stack(strength_history, dim=1)
            if strength_history
            else center.new_empty(center.shape[0], 0)
        ),
        "degenerate_history": (
            torch.stack(degenerate_history, dim=1)
            if degenerate_history
            else torch.empty(
                center.shape[0], 0, dtype=torch.bool, device=center.device
            )
        ),
    }
