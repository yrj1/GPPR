"""Grid-generalized single-view rigid-puzzle model for V5.4.

The local task branch and evidence head are shared by every cell.  Changing
``grid_size`` therefore changes computation and the number of observations,
but does not add trainable parameters.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from gppr.geometry import (
    GlobalEvidenceHead,
    LocalEvidenceHead,
    rigid_puzzle_fusion,
    robust_mixture_fusion,
)


SUPPORTED_GRID_SIZES = (2, 3, 4, 5)


def _partition_bounds(length: int, parts: int) -> list[tuple[int, int]]:
    """Return non-empty near-equal integer intervals covering ``length``."""
    if parts < 1 or length < parts:
        raise ValueError(f"Cannot split length {length} into {parts} non-empty parts")
    quotient, remainder = divmod(length, parts)
    sizes = [quotient + (index < remainder) for index in range(parts)]
    bounds = []
    start = 0
    for size in sizes:
        bounds.append((start, start + size))
        start += size
    if start != length:
        raise AssertionError("Grid partition does not cover the feature map")
    return bounds


def grid_regions_and_offsets(feature_map: torch.Tensor, grid_size: int):
    """Split ``[B,C,H,W]`` row-major and return padded cells plus true centres.

    When H or W is not divisible by the grid size, the first cells receive one
    extra feature location. Smaller cells are near-symmetrically
    replicate-padded only so all cells can share one batched local branch.
    Offsets are calculated
    from the actual integer cell boundaries in the original feature map.
    """
    if feature_map.ndim != 4:
        raise ValueError("feature_map must be [B,C,H,W]")
    if grid_size not in SUPPORTED_GRID_SIZES:
        raise ValueError(f"grid_size must be one of {SUPPORTED_GRID_SIZES}")
    height, width = feature_map.shape[-2:]
    row_bounds = _partition_bounds(height, grid_size)
    col_bounds = _partition_bounds(width, grid_size)
    max_h = max(end - start for start, end in row_bounds)
    max_w = max(end - start for start, end in col_bounds)
    cells = []
    offsets = []
    for row_start, row_end in row_bounds:
        for col_start, col_end in col_bounds:
            cell = feature_map[..., row_start:row_end, col_start:col_end]
            pad_h = max_h - cell.shape[-2]
            pad_w = max_w - cell.shape[-1]
            pad_top = pad_h // 2
            pad_left = pad_w // 2
            cell = F.pad(
                cell,
                (pad_left, pad_w - pad_left, pad_top, pad_h - pad_top),
                mode="replicate",
            )
            cells.append(cell)
            # Feature-map boundaries span normalized UAV coordinates [-1, 1].
            center_x = -1.0 + (col_start + col_end) / float(width)
            center_y = -1.0 + (row_start + row_end) / float(height)
            offsets.append((center_x, center_y))
    return torch.stack(cells, dim=1), feature_map.new_tensor(offsets).float()


class SingleViewGridV54(nn.Module):
    """Original global task path plus a shared g-by-g local puzzle branch."""

    def __init__(
        self,
        base_model: nn.Module,
        grid_size: int,
        initial_sigma_m: float = 8.0,
        meters_per_norm: float = 32.0,
        huber_delta: float = 2.5,
        robust_iterations: int = 3,
        pose_iterations: int = 3,
    ):
        super().__init__()
        if grid_size not in SUPPORTED_GRID_SIZES:
            raise ValueError(f"grid_size must be one of {SUPPORTED_GRID_SIZES}")
        self.grid_size = int(grid_size)
        self.num_regions = self.grid_size ** 2
        self.backbone = base_model.backbone
        self.csmg = base_model.csmg
        self.coord_encoder = base_model.coord_encoder
        self.cross_attn = base_model.neighbors_cross_attn
        self.sim_pos_prior = base_model.sim_pos_prior
        self.dir_regressor = base_model.dir_regressor
        self.add_patch_coord = bool(base_model.add_patch_coord)

        position_layers = list(base_model.pos_regressor.children())
        if not position_layers or not isinstance(position_layers[-1], nn.Linear):
            raise ValueError("Expected a sequential position regressor ending in Linear")
        if position_layers[-1].out_features != 2:
            raise ValueError("Expected the position regressor to output two coordinates")
        self.pos_body = nn.Sequential(*position_layers[:-1])
        self.pos_out = position_layers[-1]
        hidden_dim = self.pos_out.in_features

        self.local_csmg = copy.deepcopy(base_model.csmg)
        self.local_cross_attn = copy.deepcopy(base_model.neighbors_cross_attn)
        self.local_sim_pos_prior = copy.deepcopy(base_model.sim_pos_prior)
        local_regressor = copy.deepcopy(base_model.pos_regressor)
        local_position_layers = list(local_regressor.children())
        self.local_pos_body = nn.Sequential(*local_position_layers[:-1])
        self.local_pos_out = local_position_layers[-1]

        initial_sigma_norm = initial_sigma_m / meters_per_norm
        self.local_head = LocalEvidenceHead(hidden_dim, initial_sigma_norm)
        self.global_head = GlobalEvidenceHead(hidden_dim, initial_sigma_norm)
        # Preserve the same *total* initial local prior mass used by 2x2.
        # Four locals at logit -2 are the reference used in V5.2.
        local_logit_bias = -2.0 + math.log(4.0 / self.num_regions)
        with torch.no_grad():
            self.local_head.net[-1].bias[5] = local_logit_bias
        self.initial_local_logit_bias = float(local_logit_bias)
        self.huber_delta = float(huber_delta)
        self.robust_iterations = int(robust_iterations)
        self.pose_iterations = int(pose_iterations)
        self.configure_training()

    def configure_training(self):
        for parameter in self.parameters():
            parameter.requires_grad = True
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

    def _descriptor(self, feature_map: torch.Tensor) -> torch.Tensor:
        return self.csmg(feature_map)[2]

    def _position_channel(self, uav_descriptor, satellite_raw, satellite_context):
        prior = self.sim_pos_prior(uav_descriptor, satellite_raw)
        context = self.cross_attn(uav_descriptor, satellite_context)
        combined = torch.cat([uav_descriptor, context], dim=-1)
        hidden = self.pos_body(torch.cat([combined, prior], dim=-1))
        return self.pos_out(hidden), hidden, combined

    def _local_position_channel(self, descriptor, satellite_raw, satellite_context):
        prior = self.local_sim_pos_prior(descriptor, satellite_raw)
        context = self.local_cross_attn(descriptor, satellite_context)
        combined = torch.cat([descriptor, context], dim=-1)
        hidden = self.local_pos_body(torch.cat([combined, prior], dim=-1))
        return self.local_pos_out(hidden), hidden

    def forward(self, patches: torch.Tensor, return_aux: bool = False):
        if patches.ndim != 5 or patches.shape[1] != 5:
            raise ValueError("Expected patches [B,5,C,H,W]")
        batch = patches.shape[0]
        flat_patches = patches.reshape(batch * 5, *patches.shape[2:])
        flat_features = self.backbone(flat_patches)
        feature_maps = flat_features.reshape(batch, 5, *flat_features.shape[1:])
        satellite_raw = torch.stack(
            [self._descriptor(feature_maps[:, index]) for index in range(4)], dim=1
        )
        uav_map = feature_maps[:, 4]
        uav_global = self._descriptor(uav_map)

        if self.add_patch_coord:
            satellite_coords = torch.tensor(
                [[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]],
                dtype=patches.dtype,
                device=patches.device,
            )
            satellite_context = satellite_raw + self.coord_encoder(
                satellite_coords
            ).unsqueeze(0).expand(batch, -1, -1)
        else:
            satellite_context = satellite_raw

        global_position, global_hidden, global_combined = self._position_channel(
            uav_global, satellite_raw, satellite_context
        )
        direction = self.dir_regressor(global_combined)
        global_covariance, global_logit = self.global_head(global_hidden)

        regions, canonical_offsets = grid_regions_and_offsets(uav_map, self.grid_size)
        flat_regions = regions.reshape(batch * self.num_regions, *regions.shape[2:])
        local_descriptor = self.local_csmg(flat_regions)[2]
        repeated_satellite_raw = satellite_raw.unsqueeze(1).expand(
            -1, self.num_regions, -1, -1
        ).reshape(batch * self.num_regions, *satellite_raw.shape[1:])
        repeated_satellite_context = satellite_context.unsqueeze(1).expand(
            -1, self.num_regions, -1, -1
        ).reshape(batch * self.num_regions, *satellite_context.shape[1:])
        raw_position, hidden = self._local_position_channel(
            local_descriptor, repeated_satellite_raw, repeated_satellite_context
        )
        residual, local_covariances, local_logits = self.local_head(hidden)
        local_positions = (raw_position + residual).reshape(batch, self.num_regions, 2)
        local_covariances = local_covariances.reshape(
            batch, self.num_regions, 2, 2
        )
        local_logits = local_logits.reshape(batch, self.num_regions)

        observation_covariances = torch.cat(
            [global_covariance.unsqueeze(1), local_covariances], dim=1
        )
        gate_logits = torch.cat([global_logit.unsqueeze(1), local_logits], dim=1)
        puzzle = rigid_puzzle_fusion(
            global_position,
            local_positions,
            canonical_offsets,
            observation_covariances,
            gate_logits,
            huber_delta=self.huber_delta,
            pose_iterations=self.pose_iterations,
            robust_iterations=self.robust_iterations,
        )
        # The pre-Huber learned gate is the official V5.4 output.  V5.2 showed
        # that the extra Huber pass systematically moved weight back to the
        # weaker global expert, so it is retained only as a diagnostic.
        learned = robust_mixture_fusion(
            puzzle["center_votes"], observation_covariances, gate_logits, iterations=0
        )
        center, learned_covariance, base_weights = learned[:3]
        offsets = puzzle["offsets"]
        constrained = center.unsqueeze(1) + offsets
        if return_aux:
            return {
                "position": center,
                "initial_position": center,
                "fused_covariance": learned_covariance,
                "direction": direction,
                "puzzle_direction": puzzle["puzzle_direction"],
                "puzzle_pose_degenerate": puzzle["pose_degenerate"],
                "puzzle_local_center": puzzle["local_center"],
                "global_position": global_position,
                "global_covariance": global_covariance,
                "local_positions": local_positions,
                "local_covariances": local_covariances,
                "observations": puzzle["observations"],
                "center_votes": puzzle["center_votes"],
                "observation_covariances": observation_covariances,
                "gate_logits": gate_logits,
                "base_weights": base_weights,
                "observation_weights": base_weights,
                "robust_position": puzzle["center"],
                "robust_covariance": puzzle["covariance"],
                "robust_weights": puzzle["weights"],
                "robust_factors": puzzle["robust_factor"],
                "constrained_coordinates": constrained,
                "offsets": offsets,
                "canonical_image_offsets": canonical_offsets,
                "grid_size": self.grid_size,
                "num_regions": self.num_regions,
            }
        return center, direction


def build_single_view_grid_v54(base_model, grid_size: int, **kwargs):
    return SingleViewGridV54(base_model, grid_size=grid_size, **kwargs)
