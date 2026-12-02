"""Train one V5.4 grid model from task scratch on the frame protocol."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import shutil
import sys
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

SCRIPT = pathlib.Path(__file__).resolve()
ROOT = SCRIPT.parent.parent
sys.path.insert(0, str(ROOT))
UPSTREAM = pathlib.Path(os.environ.get("GPPR_BEARINGUAV_DIR", ROOT / "bearinguav")).resolve()
if not (UPSTREAM / "cvphr" / "models" / "posaglreg" / "models.py").is_file():
    raise FileNotFoundError(f"Bearing-UAV source not found at {UPSTREAM}; see README.md")
sys.path.insert(0, str(UPSTREAM))

from cvphr.models.posaglreg.models import load_config_and_model  # noqa: E402
from gppr.geometry import (  # noqa: E402
    gaussian_nll_full,
    rotate_image_offsets_to_map,
)
from gppr.model import (  # noqa: E402
    build_single_view_grid_v54,
)
from gppr.cycle import (  # noqa: E402
    cycle_refine_v52_output,
)
from gppr.protocol import (  # noqa: E402
    METERS_PER_NORM,
    atomic_json_dump,
    load_frames,
    load_protocol,
    seed_everything,
    sha256_file,
)
from gppr.data import GPPRDataset  # noqa: E402


LOSS_NAMES = (
    "total", "global", "direction", "local", "fused", "nll", "calibration", "gate"
)


def compute_losses(output, target, direction_target, args):
    ground_truth_offsets = rotate_image_offsets_to_map(
        output["canonical_image_offsets"], direction_target
    )
    local_targets = target.unsqueeze(1) + ground_truth_offsets
    global_loss = F.smooth_l1_loss(output["global_position"], target)
    direction_loss = F.smooth_l1_loss(output["direction"], direction_target)
    local_loss = F.smooth_l1_loss(output["local_positions"], local_targets)
    fused_loss = F.smooth_l1_loss(output["position"], target)
    nll = gaussian_nll_full(
        output["position"], target, output["fused_covariance"]
    ).mean()

    squared_error = (output["position"].float() - target.float()).square().sum(-1)
    radial_variance = torch.diagonal(
        output["fused_covariance"], dim1=-2, dim2=-1
    ).sum(-1)
    calibration = F.smooth_l1_loss(
        torch.log(radial_variance.clamp_min(1e-8)),
        torch.log(squared_error.detach().clamp_min(1e-8)),
    )

    expert_errors = (
        output["center_votes"].float() - target.float().unsqueeze(1)
    ).norm(dim=-1)
    best_expert = expert_errors.detach().argmin(dim=1)
    raw_gate_loss = F.cross_entropy(output["gate_logits"].float(), best_expert)
    # Random-classification CE grows as log(number of experts).  Normalize to
    # the 2x2 reference (five experts) so finer grids do not receive a larger
    # gate gradient merely because they contain more classes.
    num_experts = output["gate_logits"].shape[1]
    gate_loss = raw_gate_loss * (math.log(5.0) / math.log(float(num_experts)))

    total = (
        args.global_loss_weight * global_loss
        + args.direction_loss_weight * direction_loss
        + args.local_loss_weight * local_loss
        + args.fused_loss_weight * fused_loss
        + args.nll_weight * nll
        + args.calibration_loss_weight * calibration
        + args.gate_loss_weight * gate_loss
    )
    return (
        total, global_loss, direction_loss, local_loss, fused_loss, nll, calibration, gate_loss
    )


def evaluate(model, loader, device, args):
    totals = torch.zeros(len(LOSS_NAMES), dtype=torch.float64)
    seen = 0
    global_error_sum = 0.0
    local_equal_error_sum = 0.0
    fused_error_sum = 0.0
    cycle_error_sum = 0.0
    oracle_error_sum = 0.0
    with torch.no_grad():
        for batch in loader:
            patches = batch["patches"].to(device, non_blocking=True)
            target = batch["coords"].to(device, non_blocking=True)
            direction = batch["agl_coords"].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                output = model(patches, return_aux=True)
                losses = compute_losses(output, target, direction, args)
            cycle = cycle_refine_v52_output(
                output,
                iterations=3,
                heading_prior_weight=0.3,
                position_damping=0.5,
            )
            batch_size = patches.shape[0]
            totals += torch.tensor([item.item() for item in losses]) * batch_size
            seen += batch_size
            global_error_sum += float(
                ((output["global_position"] - target).norm(dim=-1) * METERS_PER_NORM).sum()
            )
            local_equal = output["center_votes"][:, 1:].mean(dim=1)
            local_equal_error_sum += float(
                ((local_equal - target).norm(dim=-1) * METERS_PER_NORM).sum()
            )
            fused_error_sum += float(
                ((output["position"] - target).norm(dim=-1) * METERS_PER_NORM).sum()
            )
            cycle_error_sum += float(
                ((cycle["position"] - target).norm(dim=-1) * METERS_PER_NORM).sum()
            )
            candidate_errors = (
                output["center_votes"] - target.unsqueeze(1)
            ).norm(dim=-1) * METERS_PER_NORM
            oracle_error_sum += float(candidate_errors.min(dim=1).values.sum())
    if seen == 0:
        raise RuntimeError("Validation loader is empty")
    return {
        **{name: value for name, value in zip(LOSS_NAMES, (totals / seen).tolist())},
        "global_mle_m": global_error_sum / seen,
        "local_equal_mle_m": local_equal_error_sum / seen,
        "fused_mle_m": fused_error_sum / seen,
        "cycle_mle_m": cycle_error_sum / seen,
        "oracle_mle_m": oracle_error_sum / seen,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata_csv", required=True)
    ap.add_argument("--protocol_dir", required=True)
    ap.add_argument("--model_config_dir", default=str(ROOT / "config"))
    ap.add_argument("--data_root", required=True, help="Directory containing Bearing_UAV_90K")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--grid_size", type=int, choices=(2,), default=2)
    ap.add_argument(
        "--resume_checkpoint",
        default=None,
        help="Best/last checkpoint to continue in a new output directory",
    )
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5,
                    help="Matches the original task-training learning rate")
    ap.add_argument("--head_lr", type=float, default=1e-4,
                    help="Learning rate for newly initialized V5 evidence heads")
    ap.add_argument("--device_id", type=int, default=0)
    # Two workers avoid the severe GPU starvation seen with zero while keeping
    # process pressure far below the previous unstable eight-worker run.
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--initial_sigma_m", type=float, default=8.0)
    ap.add_argument("--huber_delta", type=float, default=2.5)
    ap.add_argument("--robust_iterations", type=int, default=3)
    ap.add_argument("--pose_iterations", type=int, default=3)
    ap.add_argument("--global_loss_weight", type=float, default=0.8)
    ap.add_argument("--direction_loss_weight", type=float, default=0.2)
    ap.add_argument("--local_loss_weight", type=float, default=1.0)
    ap.add_argument("--fused_loss_weight", type=float, default=1.0)
    ap.add_argument("--nll_weight", type=float, default=0.05)
    ap.add_argument("--calibration_loss_weight", type=float, default=0.05)
    ap.add_argument("--gate_loss_weight", type=float, default=0.1)
    ap.add_argument("--max_grad_norm", type=float, default=5.0)
    ap.add_argument("--early_stop_patience", type=int, default=12)
    ap.add_argument("--early_stop_min_epochs", type=int, default=20)
    ap.add_argument("--early_stop_min_delta_m", type=float, default=0.01)
    args = ap.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.head_lr <= 0:
        raise ValueError("epochs/batch_size/lr/head_lr must be positive")
    if args.early_stop_patience < 0 or args.early_stop_min_epochs < 1:
        raise ValueError("Invalid early-stopping arguments")
    if args.early_stop_min_delta_m < 0 or args.max_grad_norm <= 0:
        raise ValueError("min delta must be non-negative and max_grad_norm positive")
    if args.robust_iterations < 0 or args.pose_iterations < 1:
        raise ValueError("Invalid robust/pose iteration count")
    loss_weights = (
        args.global_loss_weight, args.direction_loss_weight, args.local_loss_weight,
        args.fused_loss_weight, args.nll_weight, args.calibration_loss_weight,
        args.gate_loss_weight,
    )
    if any(weight < 0 for weight in loss_weights):
        raise ValueError("Loss weights must be non-negative")

    seed_everything(args.seed)
    device = torch.device(f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu")
    protocol_dir, manifest, manifest_hash = load_protocol(args.protocol_dir, args.metadata_csv)
    if manifest["protocol"] != "frame":
        raise ValueError("GPPR training requires the original frame protocol")
    if args.seed != manifest["seed"]:
        raise ValueError("Training seed must match the protocol seed")
    train_ids = load_frames(protocol_dir, "train")
    val_ids = load_frames(protocol_dir, "val")
    test_ids = load_frames(protocol_dir, "test")
    split_sets = {
        "train": set(train_ids),
        "val": set(val_ids),
        "test": set(test_ids),
    }
    for split, ids in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
        if len(ids) != len(split_sets[split]):
            raise RuntimeError(f"Protocol contains duplicate {split} frame ids")
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = split_sets[left] & split_sets[right]
        if overlap:
            raise RuntimeError(
                f"Protocol frame leakage detected between {left}/{right}: "
                f"{len(overlap)} shared ids"
            )

    model_class, model_kwargs = load_config_and_model(args.model_config_dir)
    model_kwargs = dict(model_kwargs)
    model_kwargs["freeze_backbone"] = True
    model_kwargs["partial_unfreeze"] = False
    original = model_class(**model_kwargs).to(device)
    model = build_single_view_grid_v54(
        original,
        grid_size=args.grid_size,
        initial_sigma_m=args.initial_sigma_m,
        meters_per_norm=METERS_PER_NORM,
        huber_delta=args.huber_delta,
        robust_iterations=args.robust_iterations,
        pose_iterations=args.pose_iterations,
    ).to(device)
    resume_checkpoint = None
    resume_path = None
    resume_epoch = 0
    if args.resume_checkpoint:
        resume_path = pathlib.Path(args.resume_checkpoint).resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        resume_checkpoint = torch.load(resume_path, map_location="cpu")
        if resume_checkpoint.get("protocol_manifest_sha256") != manifest_hash:
            raise ValueError("Resume checkpoint protocol mismatch")
        checkpoint_grid = int(resume_checkpoint.get("arguments", {}).get("grid_size", -1))
        if checkpoint_grid != args.grid_size:
            raise ValueError(
                f"Resume grid mismatch: checkpoint={checkpoint_grid}, requested={args.grid_size}"
            )
        source_config_path = pathlib.Path(args.model_config_dir) / "training_configure.json"
        checkpoint_architecture = resume_checkpoint.get("architecture_config_sha256")
        if checkpoint_architecture and checkpoint_architecture != sha256_file(source_config_path):
            raise ValueError("Resume checkpoint architecture mismatch")
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        resume_epoch = int(resume_checkpoint.get("epoch", 0))
        if resume_epoch < 1 or resume_epoch >= args.epochs:
            raise ValueError(
                f"Resume epoch {resume_epoch} must be below total epochs {args.epochs}"
            )
    if any(parameter.requires_grad for parameter in model.backbone.parameters()):
        raise RuntimeError("VGG backbone must remain frozen")
    non_backbone_trainable = [
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad and not name.startswith("backbone.")
    ]
    if not non_backbone_trainable:
        raise RuntimeError("No task-level parameter is trainable")
    accidentally_frozen = [
        name for name, parameter in model.named_parameters()
        if not parameter.requires_grad and not name.startswith("backbone.")
    ]
    if accidentally_frozen:
        raise RuntimeError(f"Task parameters unexpectedly frozen: {accidentally_frozen[:5]}")

    train_dataset = GPPRDataset(args.metadata_csv, is_train=True, data_root=args.data_root)
    val_dataset = GPPRDataset(args.metadata_csv, is_train=False, data_root=args.data_root)
    train_loader = DataLoader(
        Subset(train_dataset, train_ids), batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
        persistent_workers=False,
    )
    val_loader = DataLoader(
        Subset(val_dataset, val_ids), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    # Prove that the wrapper preserves the original global path at initialization.
    original.eval()
    model.eval()
    preflight = next(iter(val_loader))
    preflight_patches = preflight["patches"].to(device, non_blocking=True)
    with torch.no_grad():
        original_position, original_direction = original(preflight_patches)
        wrapped = model(preflight_patches, return_aux=True)
    initial_global_difference = max(
        float((original_position - wrapped["global_position"]).abs().max().cpu()),
        float((original_direction - wrapped["direction"]).abs().max().cpu()),
    )
    expected = wrapped["position"].unsqueeze(1) + wrapped["offsets"]
    constraint_residual = float(
        (wrapped["constrained_coordinates"] - expected).abs().max().cpu()
    )
    # A trained regressor can amplify the harmless floating-point difference
    # between the baseline's per-image VGG calls and V5.2's batched VGG call.
    # Keep the strict construction check for a fresh run; for resume, 1e-3 in
    # normalized coordinates is still below 3.2 cm at 32 m/norm.
    global_equivalence_tolerance = 1e-3 if resume_checkpoint is not None else 1e-5
    if initial_global_difference > global_equivalence_tolerance:
        raise RuntimeError(
            f"Original global path mismatch: {initial_global_difference:.8g} "
            f"> {global_equivalence_tolerance:.8g}"
        )
    if constraint_residual > 1e-7:
        raise RuntimeError(f"Hard geometry mismatch: {constraint_residual:.8g}")
    print(
        f"PREFLIGHT PASSED: initial global difference={initial_global_difference:.3g}, "
        f"constraint residual={constraint_residual:.3g}"
    )
    del original

    head_prefixes = ("local_head.", "global_head.")
    task_parameters = [
        parameter for name, parameter in model.named_parameters()
        if parameter.requires_grad and not name.startswith(head_prefixes)
    ]
    head_parameters = [
        parameter for name, parameter in model.named_parameters()
        if parameter.requires_grad and name.startswith(head_prefixes)
    ]
    if not task_parameters or not head_parameters:
        raise RuntimeError("Expected both task-level and new-head optimizer groups")

    output_dir = pathlib.Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    source_config_path = pathlib.Path(args.model_config_dir) / "training_configure.json"
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_count = sum(p.numel() for p in model.parameters())
    run_config = {
        "version": 5.4,
        "file_name": SCRIPT.name,
        "model_name": "SingleViewGridAblationV5.4",
        "grid_size": args.grid_size,
        "num_regions": args.grid_size ** 2,
        "num_experts": 1 + args.grid_size ** 2,
        "official_output": "fixed cycle over learned pre-Huber gate",
        "cycle_config": {
            "iterations": 3,
            "heading_prior_weight": 0.3,
            "position_damping": 0.5,
        },
        "loss_normalization": {
            "gate_cross_entropy": "scaled by log(5)/log(num_experts)",
            "reference": "2x2 grid with one global and four local experts",
        },
        "model_class": model_class.__name__,
        "model_kwargs": model_kwargs,
        "architecture_config_source": str(source_config_path.resolve()),
        "architecture_config_sha256": sha256_file(source_config_path),
        "protocol": manifest["protocol"],
        "protocol_manifest_sha256": manifest_hash,
        "metadata_sha256": manifest["metadata_sha256"],
        "initialization": (
            "continued exactly from a same-grid V5.4 checkpoint"
            if resume_checkpoint is not None
            else (
                "ImageNet VGG frozen; global task modules random; shared local task branch "
                "copied from the same random initialization; V5.4 heads initialized fresh"
            )
        ),
        "task_checkpoint_loaded": False,
        "resume": {
            "enabled": resume_checkpoint is not None,
            "source": str(resume_path) if resume_path else None,
            "source_sha256": sha256_file(resume_path) if resume_path else None,
            "source_epoch": resume_epoch,
            "optimizer_state_available": bool(
                resume_checkpoint and "optimizer_state_dict" in resume_checkpoint
            ),
            "rng_state_available": bool(
                resume_checkpoint and "rng_state" in resume_checkpoint
            ),
            "mode": (
                "exact_full_state"
                if resume_checkpoint
                and "optimizer_state_dict" in resume_checkpoint
                and "rng_state" in resume_checkpoint
                else "weights_only_fresh_optimizer"
                if resume_checkpoint
                else None
            ),
        },
        "trainable_parameters": trainable_count,
        "total_parameters": total_count,
        "optimizer_groups": {
            "task_parameters": sum(parameter.numel() for parameter in task_parameters),
            "task_lr": args.lr,
            "new_head_parameters": sum(parameter.numel() for parameter in head_parameters),
            "new_head_lr": args.head_lr,
        },
        "preflight": {
            "initial_global_max_abs_difference": initial_global_difference,
            "global_equivalence_tolerance": global_equivalence_tolerance,
            "hard_constraint_max_abs_residual": constraint_residual,
        },
        "geometry": {
            "uav_footprint_m": [64.0, 64.0],
            "meters_per_norm": METERS_PER_NORM,
            "grid_size": args.grid_size,
            "num_regions": args.grid_size ** 2,
            "cell_centres": "derived from actual feature-map partition boundaries",
            "unequal_cell_handling": (
                "near-symmetric replicate padding to largest cell in batch"
            ),
            "image_coordinate_convention": "x right, y down",
            "offset_rotation": (
                "map_x=cos(theta)*image_x+sin(theta)*image_y; "
                "map_y=-sin(theta)*image_x+cos(theta)*image_y"
            ),
            "training_offset_heading": "ground-truth heading for local training labels only",
            "inference_rotation": (
                "closed-form weighted rigid alignment estimated from all local map points"
            ),
            "base_learned_gate_uses_heading_head": False,
            "official_cycle_uses_heading_head_prior": True,
            "test_heading_used_for_prediction": False,
            "constraint": "q_i = center + R(puzzle_fit) delta_i at inference",
        },
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "arguments": vars(args),
    }
    atomic_json_dump(run_config, output_dir / "run_config.json")

    optimizer = torch.optim.Adam(
        [
            {"params": task_parameters, "lr": args.lr, "name": "task"},
            {"params": head_parameters, "lr": args.head_lr, "name": "v5_heads"},
        ],
        weight_decay=0.0,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=3, factor=0.5
    )
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    empty_history = {
        **{f"train_{name}": [] for name in LOSS_NAMES},
        **{f"val_{name}": [] for name in LOSS_NAMES},
        "val_global_mle_m": [],
        "val_local_equal_mle_m": [],
        "val_fused_mle_m": [],
        "val_cycle_mle_m": [],
        "val_oracle_mle_m": [],
        "task_lr": [],
        "head_lr": [],
    }
    history = empty_history
    best_mle = float("inf")
    patience_reference_mle = float("inf")
    best_epoch = 0
    without_improvement = 0
    optimizer_state_resumed = False
    rng_state_resumed = False
    if resume_checkpoint is not None:
        source_history = resume_checkpoint.get("history")
        if source_history is None:
            history_path = resume_path.parent / "history.json"
            if not history_path.is_file():
                raise FileNotFoundError(
                    "Weights-only resume requires the source history.json beside the checkpoint"
                )
            source_history = json.loads(history_path.read_text(encoding="utf-8"))
        history = {}
        for key in empty_history:
            values = list(source_history.get(key, []))
            if len(values) < resume_epoch:
                raise ValueError(
                    f"Resume history key {key} has {len(values)} entries; "
                    f"expected at least {resume_epoch}"
                )
            history[key] = values[:resume_epoch]
        previous_selection = history["val_cycle_mle_m"]
        best_mle = min(previous_selection)
        best_epoch = previous_selection.index(best_mle) + 1
        for value in previous_selection:
            if value < patience_reference_mle - args.early_stop_min_delta_m:
                patience_reference_mle = value
                without_improvement = 0
            else:
                without_improvement += 1
        if "optimizer_state_dict" in resume_checkpoint:
            optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(resume_checkpoint["scheduler_state_dict"])
            scaler.load_state_dict(resume_checkpoint["scaler_state_dict"])
            patience_reference_mle = float(
                resume_checkpoint.get("patience_reference_mle", patience_reference_mle)
            )
            without_improvement = int(
                resume_checkpoint.get("without_improvement", without_improvement)
            )
            optimizer_state_resumed = True
        if "rng_state" in resume_checkpoint:
            rng_state = resume_checkpoint["rng_state"]
            random.setstate(rng_state["python"])
            np.random.set_state(rng_state["numpy"])
            torch.set_rng_state(rng_state["torch"])
            if device.type == "cuda" and rng_state.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng_state["cuda"])
            rng_state_resumed = True
        source_best = resume_path.parent / "best_model.pth"
        if source_best.is_file():
            shutil.copy2(source_best, output_dir / "best_model.pth")
        else:
            shutil.copy2(resume_path, output_dir / "best_model.pth")
        atomic_json_dump(history, output_dir / "history.json")
        print(
            f"RESUME: epoch={resume_epoch}, best={best_mle:.3f}m, "
            f"mode={'exact full-state' if optimizer_state_resumed and rng_state_resumed else 'weights-only; fresh optimizer'}"
        )
    stopped_early = False

    for epoch in range(resume_epoch, args.epochs):
        model.train()
        model.backbone.eval()
        running = torch.zeros(len(LOSS_NAMES), dtype=torch.float64)
        seen = 0
        for batch in tqdm(
            train_loader,
            desc=f"grid-{args.grid_size}x{args.grid_size} {epoch + 1}/{args.epochs}",
            leave=False,
            mininterval=10.0,
        ):
            patches = batch["patches"].to(device, non_blocking=True)
            target = batch["coords"].to(device, non_blocking=True)
            direction = batch["agl_coords"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                output = model(patches, return_aux=True)
                losses = compute_losses(output, target, direction, args)
            if not torch.isfinite(losses[0]):
                raise FloatingPointError(
                    f"Non-finite training loss at epoch {epoch + 1}: "
                    f"{[item.item() for item in losses]}"
                )
            scaler.scale(losses[0]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                (parameter for parameter in model.parameters() if parameter.requires_grad),
                args.max_grad_norm,
            )
            scaler.step(optimizer)
            scaler.update()
            batch_size = patches.shape[0]
            running += torch.tensor([item.item() for item in losses]) * batch_size
            seen += batch_size

        model.eval()
        validation = evaluate(model, val_loader, device, args)
        if not all(math.isfinite(value) for value in validation.values()):
            raise FloatingPointError(
                f"Non-finite validation metric at epoch {epoch + 1}: {validation}"
            )
        train_values = (running / seen).tolist()
        for name, value in zip(LOSS_NAMES, train_values):
            history[f"train_{name}"].append(value)
        for name in LOSS_NAMES:
            history[f"val_{name}"].append(validation[name])
        for name in (
            "global_mle_m", "local_equal_mle_m", "fused_mle_m",
            "cycle_mle_m", "oracle_mle_m",
        ):
            history[f"val_{name}"].append(validation[name])
        fused_mle = validation["fused_mle_m"]
        selection_mle = validation["cycle_mle_m"]
        scheduler.step(selection_mle)
        history["task_lr"].append(optimizer.param_groups[0]["lr"])
        history["head_lr"].append(optimizer.param_groups[1]["lr"])
        atomic_json_dump(history, output_dir / "history.json")
        print(
            f"Epoch {epoch + 1:3d} train={train_values[0]:.6f} "
            f"val={validation['total']:.6f} global={validation['global_mle_m']:.3f}m "
            f"local={validation['local_equal_mle_m']:.3f}m "
            f"learned={fused_mle:.3f}m cycle={selection_mle:.3f}m "
            f"oracle={validation['oracle_mle_m']:.3f}m "
            f"lr={optimizer.param_groups[0]['lr']:.2e}/"
            f"{optimizer.param_groups[1]['lr']:.2e}"
        )

        is_new_best = selection_mle < best_mle
        if is_new_best:
            best_mle = selection_mle
            best_epoch = epoch + 1
        if selection_mle < patience_reference_mle - args.early_stop_min_delta_m:
            patience_reference_mle = selection_mle
            without_improvement = 0
        else:
            without_improvement += 1
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            },
            "history": history,
            "best_mle": best_mle,
            "best_epoch": best_epoch,
            "patience_reference_mle": patience_reference_mle,
            "without_improvement": without_improvement,
            "epoch": epoch + 1,
            "val_fused_mle_m": fused_mle,
            "val_cycle_mle_m": selection_mle,
            "val_metrics": validation,
            "protocol": manifest["protocol"],
            "protocol_manifest_sha256": manifest_hash,
            "metadata_sha256": manifest["metadata_sha256"],
            "architecture_config_sha256": run_config["architecture_config_sha256"],
            "arguments": vars(args),
        }
        torch.save(checkpoint, output_dir / "last_checkpoint.pth")
        if is_new_best:
            torch.save(checkpoint, output_dir / "best_model.pth")
            print("  [best fixed-cycle MLE]")
        if (epoch + 1) % 10 == 0:
            torch.save(checkpoint, output_dir / f"epoch_{epoch + 1:04d}.pth")
        if (
            args.early_stop_patience > 0
            and epoch + 1 >= args.early_stop_min_epochs
            and without_improvement >= args.early_stop_patience
        ):
            stopped_early = True
            print(
                f"Early stop at epoch {epoch + 1} after "
                f"{without_improvement} non-improving epochs"
            )
            break

    atomic_json_dump({
        "best_val_cycle_mle_m": best_mle,
        "best_epoch": best_epoch,
        "epochs_completed": len(history["val_fused_mle_m"]),
        "stopped_early": stopped_early,
        "selection_metric": "validation fixed-cycle mean localization error in metres",
        "early_stop_patience": args.early_stop_patience,
        "early_stop_min_delta_m": args.early_stop_min_delta_m,
        "trainable_parameters": trainable_count,
        "resume_epoch": resume_epoch,
        "optimizer_state_resumed": optimizer_state_resumed,
        "rng_state_resumed": rng_state_resumed,
        "best_checkpoint_sha256": sha256_file(output_dir / "best_model.pth"),
    }, output_dir / "training_summary.json")
    print(f"Done: {output_dir}")


if __name__ == "__main__":
    main()
