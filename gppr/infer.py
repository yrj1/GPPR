"""Run the published GPPR 2x2 checkpoint on four satellite tiles and one UAV image."""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import torch
from torchvision import models as torchvision_models

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = Path(os.environ.get("GPPR_BEARINGUAV_DIR", ROOT / "bearinguav")).resolve()
if not (UPSTREAM / "cvphr" / "models" / "posaglreg" / "models.py").is_file():
    raise FileNotFoundError(f"Bearing-UAV source not found at {UPSTREAM}; see README.md")
sys.path.insert(0, str(UPSTREAM))

from cvphr.models.posaglreg.models import RSBlockDatasetPA_v3q, load_config_and_model  # noqa: E402
from cvphr.utils.utils_transform import transform_pipeline3  # noqa: E402
from gppr.cycle import cycle_refine_v52_output  # noqa: E402
from gppr.model import build_single_view_grid_v54  # noqa: E402
from gppr.protocol import METERS_PER_NORM, sha256_file  # noqa: E402


def load_bundle(bundle_path):
    bundle_path = Path(bundle_path)
    if bundle_path.is_dir():
        run_config = json.loads((bundle_path / "run_config.json").read_text(encoding="utf-8"))
        checkpoint = torch.load(bundle_path / "best_model.pth", map_location="cpu", weights_only=False)
    elif bundle_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(bundle_path) as bundle:
            run_config = json.loads(bundle.read("run_config.json"))
            checkpoint = torch.load(io.BytesIO(bundle.read("best_model.pth")), map_location="cpu", weights_only=False)
    else:
        raise ValueError("--model must be model.zip or a directory with run_config.json and best_model.pth")
    if float(run_config.get("version", -1)) != 5.4:
        raise ValueError("Expected a GPPR V5.4 checkpoint")
    if int(run_config.get("grid_size", -1)) != 2:
        raise ValueError("This release uses the selected 2x2 GPPR model")
    for field in ("protocol_manifest_sha256", "metadata_sha256", "architecture_config_sha256"):
        if checkpoint.get(field) != run_config.get(field):
            raise ValueError(f"Checkpoint and run configuration disagree: {field}")
    return run_config, checkpoint


def load_patches(paths):
    if len(paths) != 5:
        raise ValueError("Expected p1, p2, p3, p4, then UAV image")
    transform = transform_pipeline3()
    tensors = [
        transform(RSBlockDatasetPA_v3q.load_cvimg_to_rgb_pil(str(path)))
        for path in paths
    ]
    shape = tensors[0].shape
    if any(tensor.shape != shape for tensor in tensors):
        raise ValueError("All five images must have the same dimensions")
    return torch.stack(tensors, dim=0).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Downloaded model.zip or extracted model directory")
    parser.add_argument("--config_dir", default=str(ROOT / "config"))
    parser.add_argument("--p1", required=True, help="Satellite tile 1")
    parser.add_argument("--p2", required=True, help="Satellite tile 2")
    parser.add_argument("--p3", required=True, help="Satellite tile 3")
    parser.add_argument("--p4", required=True, help="Satellite tile 4")
    parser.add_argument("--uav", required=True, help="UAV target image")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    run_config, checkpoint = load_bundle(args.model)
    config_path = Path(args.config_dir) / "training_configure.json"
    if sha256_file(config_path) != run_config["architecture_config_sha256"]:
        raise ValueError("Model architecture config SHA-256 differs from the training config")
    base_class, base_kwargs = load_config_and_model(args.config_dir)
    if base_class.__name__ != run_config["model_class"]:
        raise ValueError("Model class differs from the training config")
    base_kwargs = dict(base_kwargs)
    base_kwargs["freeze_backbone"] = True
    base_kwargs["partial_unfreeze"] = False
    training_args = run_config["arguments"]
    # The upstream constructor requests ImageNet weights even when immediately
    # restoring every parameter from the complete GPPR checkpoint. Build an
    # uninitialized VGG here to avoid a redundant network download.
    vgg16_factory = torchvision_models.vgg16
    with patch.object(
        torchvision_models,
        "vgg16",
        side_effect=lambda *a, **kw: vgg16_factory(weights=None),
    ):
        base_model = base_class(**base_kwargs)
    model = build_single_view_grid_v54(
        base_model,
        grid_size=2,
        initial_sigma_m=training_args["initial_sigma_m"],
        meters_per_norm=METERS_PER_NORM,
        huber_delta=training_args["huber_delta"],
        robust_iterations=training_args["robust_iterations"],
        pose_iterations=training_args["pose_iterations"],
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    device = torch.device(args.device)
    model.to(device).eval()
    patches = load_patches((args.p1, args.p2, args.p3, args.p4, args.uav)).to(device)
    with torch.no_grad():
        output = model(patches, return_aux=True)
        cycle = cycle_refine_v52_output(output, **run_config["cycle_config"])
    position = cycle["position"][0].cpu().tolist()
    direction = cycle["direction"][0].cpu().tolist()
    result = {
        "x_norm": position[0],
        "y_norm": position[1],
        "heading_cos": direction[0],
        "heading_sin": direction[1],
        "heading_deg": math.degrees(math.atan2(direction[1], direction[0])),
        "coordinate_system": "Bearing-UAV normalized coordinates within the four satellite tiles",
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
