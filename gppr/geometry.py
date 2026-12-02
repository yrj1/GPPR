"""Joint single-view puzzle model with rigid geometry and mixture uncertainty."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# Bearing-UAV normalized coordinates use x right and image-y down. UAV target
# patches are rotated by -theta before cropping, so image-frame quadrant
# offsets must be rotated back into the map frame for every sample.
QUADRANT_OFFSETS_NORM = (
    (-0.5, -0.5),  # top left in the UAV image
    (0.5, -0.5),   # top right
    (-0.5, 0.5),   # bottom left
    (0.5, 0.5),    # bottom right
)


def _inverse_softplus(value: float) -> float:
    if value <= 0:
        raise ValueError("inverse-softplus input must be positive")
    return math.log(math.expm1(value))


def covariance_from_raw(raw: torch.Tensor, min_std: float = 1e-3) -> torch.Tensor:
    """Map [...,3] to a positive-definite full 2D covariance matrix."""
    if raw.shape[-1] != 3:
        raise ValueError(f"Expected covariance parameters [...,3], got {tuple(raw.shape)}")
    working = raw.float()
    sigma_x = F.softplus(working[..., 0]) + min_std
    sigma_y = F.softplus(working[..., 1]) + min_std
    rho = 0.95 * torch.tanh(working[..., 2])
    covariance = working.new_empty((*working.shape[:-1], 2, 2))
    covariance[..., 0, 0] = sigma_x.square()
    covariance[..., 1, 1] = sigma_y.square()
    covariance[..., 0, 1] = rho * sigma_x * sigma_y
    covariance[..., 1, 0] = covariance[..., 0, 1]
    return covariance


def rotate_image_offsets_to_map(
    image_offsets: torch.Tensor,
    direction: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Rotate image-frame offsets into Bearing-UAV map coordinates.

    `direction` stores [cos(theta), sin(theta)]. Dataset generation rotates the
    source map by -theta and then crops the UAV image. Its inverse mapping is:
      map_x = cos(theta) * image_x + sin(theta) * image_y
      map_y = -sin(theta) * image_x + cos(theta) * image_y
    Both image_y and Bearing-UAV y_norm point downward.
    """
    if image_offsets.ndim != 2 or image_offsets.shape[-1] != 2:
        raise ValueError("image_offsets must be [N,2]")
    if direction.ndim != 2 or direction.shape[-1] != 2:
        raise ValueError("direction must be [B,2]")
    working = direction.float()
    norm = working.norm(dim=-1, keepdim=True)
    unit = working / norm.clamp_min(eps)
    fallback = torch.zeros_like(unit)
    fallback[:, 0] = 1.0
    unit = torch.where(norm > eps, unit, fallback)
    cosine, sine = unit[:, 0], unit[:, 1]
    dx = image_offsets[:, 0].float().unsqueeze(0)
    dy = image_offsets[:, 1].float().unsqueeze(0)
    map_x = cosine.unsqueeze(1) * dx + sine.unsqueeze(1) * dy
    map_y = -sine.unsqueeze(1) * dx + cosine.unsqueeze(1) * dy
    return torch.stack([map_x, map_y], dim=-1)


@torch.cuda.amp.autocast(enabled=False)
def weighted_rigid_alignment_2d(
    image_offsets: torch.Tensor,
    map_points: torch.Tensor,
    weights: torch.Tensor,
    eps: float = 1e-6,
):
    """Estimate a 2D rigid puzzle pose without using a heading prediction.

    The rotation follows Bearing-UAV's image-y-down convention:
      map_x = cos(theta) * image_x + sin(theta) * image_y
      map_y = -sin(theta) * image_x + cos(theta) * image_y

    Returns the local puzzle centre, rotated offsets, [cos, sin], and a
    degeneracy flag. The closed-form solution is differentiable away from the
    degenerate case and adds no trainable parameters.
    """
    if image_offsets.ndim != 2 or image_offsets.shape[-1] != 2:
        raise ValueError("image_offsets must be [N,2]")
    if map_points.ndim != 3 or map_points.shape[-1] != 2:
        raise ValueError("map_points must be [B,N,2]")
    if weights.shape != map_points.shape[:2]:
        raise ValueError("weights must be [B,N]")
    if image_offsets.shape[0] != map_points.shape[1]:
        raise ValueError("image_offsets and map_points must contain the same N")

    points = map_points.float()
    offsets = image_offsets.float().unsqueeze(0).expand(points.shape[0], -1, -1)
    normalized = weights.float().clamp_min(0)
    normalized = normalized / normalized.sum(dim=1, keepdim=True).clamp_min(eps)
    point_mean = torch.einsum("bn,bni->bi", normalized, points)
    offset_mean = torch.einsum("bn,bni->bi", normalized, offsets)
    point_centered = points - point_mean.unsqueeze(1)
    offset_centered = offsets - offset_mean.unsqueeze(1)

    dot = (point_centered * offset_centered).sum(dim=-1)
    cross = (
        point_centered[..., 0] * offset_centered[..., 1]
        - point_centered[..., 1] * offset_centered[..., 0]
    )
    cosine_score = (normalized * dot).sum(dim=1)
    sine_score = (normalized * cross).sum(dim=1)
    strength = torch.sqrt(cosine_score.square() + sine_score.square())
    cosine = cosine_score / strength.clamp_min(eps)
    sine = sine_score / strength.clamp_min(eps)
    degenerate = strength <= eps
    cosine = torch.where(degenerate, torch.ones_like(cosine), cosine)
    sine = torch.where(degenerate, torch.zeros_like(sine), sine)
    direction = torch.stack([cosine, sine], dim=-1)
    rotated_offsets = rotate_image_offsets_to_map(image_offsets, direction)
    rotated_mean = torch.einsum("bn,bni->bi", normalized, rotated_offsets)
    center = point_mean - rotated_mean
    return center, rotated_offsets, direction, degenerate


def rigid_puzzle_fusion(
    global_position: torch.Tensor,
    local_positions: torch.Tensor,
    image_offsets: torch.Tensor,
    covariance: torch.Tensor,
    logits: torch.Tensor,
    huber_delta: float = 2.5,
    pose_iterations: int = 3,
    robust_iterations: int = 3,
):
    """Jointly estimate puzzle rotation and centre, then robustly fuse evidence."""
    if local_positions.ndim != 3 or local_positions.shape[-1] != 2:
        raise ValueError("local_positions must be [B,N,2]")
    if logits.shape != (local_positions.shape[0], local_positions.shape[1] + 1):
        raise ValueError("logits must contain one global and N local entries")
    if pose_iterations < 1:
        raise ValueError("pose_iterations must be positive")

    local_rotation_weights = torch.softmax(logits[:, 1:].float(), dim=1)
    pose = weighted_rigid_alignment_2d(
        image_offsets, local_positions, local_rotation_weights
    )
    local_center, rotated_offsets, puzzle_direction, degenerate = pose
    fused = None
    for _ in range(pose_iterations):
        offsets = torch.cat(
            [rotated_offsets.new_zeros(rotated_offsets.shape[0], 1, 2), rotated_offsets],
            dim=1,
        )
        observations = torch.cat([global_position.unsqueeze(1), local_positions], dim=1)
        center_votes = observations.float() - offsets
        fused = robust_mixture_fusion(
            center_votes,
            covariance,
            logits,
            huber_delta=huber_delta,
            iterations=robust_iterations,
        )
        # Re-estimate the rigid rotation from the robust local weights. A small
        # base-weight contribution prevents one surviving point from making
        # the rotation numerically undefined.
        robust_weights = fused[2][:, 1:]
        local_rotation_weights = robust_weights + 0.05 * torch.softmax(
            logits[:, 1:].float(), dim=1
        )
        pose = weighted_rigid_alignment_2d(
            image_offsets, local_positions, local_rotation_weights
        )
        local_center, rotated_offsets, puzzle_direction, degenerate = pose

    offsets = torch.cat(
        [rotated_offsets.new_zeros(rotated_offsets.shape[0], 1, 2), rotated_offsets],
        dim=1,
    )
    observations = torch.cat([global_position.unsqueeze(1), local_positions], dim=1)
    center_votes = observations.float() - offsets
    fused = robust_mixture_fusion(
        center_votes,
        covariance,
        logits,
        huber_delta=huber_delta,
        iterations=robust_iterations,
    )
    return {
        "center": fused[0],
        "covariance": fused[1],
        "weights": fused[2],
        "base_weights": fused[3],
        "robust_factor": fused[4],
        "local_center": local_center,
        "offsets": offsets,
        "observations": observations,
        "center_votes": center_votes,
        "puzzle_direction": puzzle_direction,
        "pose_degenerate": degenerate,
    }


@torch.cuda.amp.autocast(enabled=False)
def gaussian_nll_full(
    prediction: torch.Tensor,
    target: torch.Tensor,
    covariance: torch.Tensor,
) -> torch.Tensor:
    """Return one full-covariance Gaussian NLL value per sample."""
    if prediction.shape != target.shape or prediction.shape[-1] != 2:
        raise ValueError("prediction and target must have the same [...,2] shape")
    if covariance.shape != (*prediction.shape, 2):
        raise ValueError("covariance must have shape [...,2,2] matching prediction")
    prediction = prediction.to(covariance.dtype)
    target = target.to(covariance.dtype)
    error = prediction - target
    precision = torch.linalg.inv(covariance)
    mahalanobis = torch.einsum("...i,...ij,...j->...", error, precision, error)
    logdet = torch.linalg.slogdet(covariance).logabsdet
    return 0.5 * (logdet + mahalanobis)


class LocalEvidenceHead(nn.Module):
    """Shared local coordinate residual, covariance and reliability logit."""

    def __init__(self, hidden_dim: int, initial_sigma_norm: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 6),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        diagonal_bias = _inverse_softplus(initial_sigma_norm - 1e-3)
        with torch.no_grad():
            self.net[-1].bias[2] = diagonal_bias
            self.net[-1].bias[3] = diagonal_bias
            # Begin conservatively: the randomly initialized local branches
            # must earn weight instead of immediately damaging the global path.
            self.net[-1].bias[5] = -2.0

    def forward(self, hidden: torch.Tensor):
        output = self.net(hidden)
        residual = output[..., :2]
        covariance = covariance_from_raw(output[..., [2, 3, 4]])
        return residual, covariance, output[..., 5]


class GlobalEvidenceHead(nn.Module):
    """Global covariance and reliability logit."""

    def __init__(self, hidden_dim: int, initial_sigma_norm: float):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, 4)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        diagonal_bias = _inverse_softplus(initial_sigma_norm - 1e-3)
        with torch.no_grad():
            self.linear.bias[0] = diagonal_bias
            self.linear.bias[1] = diagonal_bias
            self.linear.bias[3] = 2.0

    def forward(self, hidden: torch.Tensor):
        output = self.linear(hidden)
        return covariance_from_raw(output[..., :3]), output[..., 3]


@torch.cuda.amp.autocast(enabled=False)
def robust_mixture_fusion(
    center_votes: torch.Tensor,
    covariance: torch.Tensor,
    logits: torch.Tensor,
    huber_delta: float = 2.5,
    iterations: int = 3,
    jitter: float = 1e-6,
):
    """Fuse alternative, correlated centre estimates with robust mixture moments.

    Unlike a product of independent Gaussian observations, mixture moment
    matching retains between-branch disagreement in the final covariance.
    """
    if center_votes.ndim != 3 or center_votes.shape[-1] != 2:
        raise ValueError("center_votes must be [B,N,2]")
    if covariance.shape != (*center_votes.shape, 2):
        raise ValueError("covariance must be [B,N,2,2]")
    if logits.shape != center_votes.shape[:2]:
        raise ValueError("logits must be [B,N]")
    if huber_delta <= 0 or iterations < 0:
        raise ValueError("huber_delta must be positive and iterations non-negative")

    votes = center_votes.to(covariance.dtype)
    logits_working = logits.to(covariance.dtype)
    base_weights = torch.softmax(logits_working, dim=1)
    weights = base_weights
    center = torch.einsum("bn,bni->bi", weights, votes)
    precision = torch.linalg.inv(covariance)
    robust_factor = torch.ones_like(weights)
    for _ in range(iterations):
        residual = votes - center.unsqueeze(1)
        mahalanobis = torch.einsum(
            "bni,bnij,bnj->bn", residual, precision, residual
        ).clamp_min(1e-12).sqrt()
        robust_factor = torch.clamp(huber_delta / mahalanobis, max=1.0)
        weights = base_weights * robust_factor
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        center = torch.einsum("bn,bni->bi", weights, votes)

    residual = votes - center.unsqueeze(1)
    between = residual.unsqueeze(-1) * residual.unsqueeze(-2)
    fused_covariance = torch.einsum(
        "bn,bnxy->bxy", weights, covariance + between
    )
    eye = torch.eye(2, dtype=fused_covariance.dtype, device=fused_covariance.device)
    fused_covariance = fused_covariance + jitter * eye.unsqueeze(0)
    return center, fused_covariance, weights, base_weights, robust_factor
