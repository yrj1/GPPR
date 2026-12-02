# GPPR

**Single-view UAV geolocalization from one UAV image and four satellite reference tiles.** This repository provides the 2×2 GPPR model, training code, and a standalone inference command.

![GPPR architecture: local evidence, rigid puzzle fusion, and pose refinement](docs/images/gppr_architecture.png)

GPPR extracts shared visual features, predicts one global position and four local map points, then fits their known 2×2 layout as a rigid puzzle. A fixed three-step refinement updates position and heading without adding trainable parameters.

| Input | Output |
| --- | --- |
| Four satellite tiles (`p1`–`p4`) and one UAV image | Position in the satellite block's normalized coordinates and a unit heading vector |

The paper source, comparison baselines, ablations, and statistical analyses are outside this repository.

## Rigid puzzle at a glance

![The known 2×2 image layout is aligned with four predicted map points](docs/images/rigid_geometry.png)

The colored points are local predictions; the dashed layout is one rigid fit. Its center and orientation provide the geometric pose that feeds the final refinement.

## What is here

- `gppr/geometry.py`, `gppr/model.py`, `gppr/cycle.py`: GPPR geometry, grid model, and fixed cycle refinement.
- `gppr/train.py`: training with the original loss, validation checkpoint selection, and resume support.
- `gppr/infer.py`: inference without ground-truth labels or a comparison baseline.
- `config/training_configure.json`: the architecture configuration whose SHA-256 matches the supplied checkpoint.
- `splits/frame/`: the original frame protocol manifest and train/validation/test indices. Cooperative pair lists are omitted because this trainer does not use them. The manifest bytes remain unchanged, and the loader checks the hashes of the three frame lists.

The `metadata.csv`, image data, and trained weights are not included. Download the dataset from its original authors as described below. Keep the GPPR model bundle (`model.zip`, containing `best_model.pth` and `run_config.json`) outside the source repository. Do not substitute the upstream Bearing-UAV `best_model.pth` for the GPPR checkpoint.

The checked model bundle SHA-256 is `df49a5420764e12aad41c327415d98df05922c86394a6c42f50fcefd8f1fec59`. The weight bundle can be distributed separately if the project owners choose to publish it.

## Upstream dependency

GPPR builds on [Bearing-UAV](https://github.com/liukejia121/bearinguav), an independent project distributed under Apache-2.0. The original authors retain credit for its dataset loader, base network, and image preprocessing. Clone the upstream source into `bearinguav/` at the recorded commit:

```bash
git clone https://github.com/liukejia121/bearinguav.git bearinguav
git -C bearinguav checkout d16e558a14bd0a9142c6901793fe6a6813e4e954
```

You can instead point `GPPR_BEARINGUAV_DIR` to an existing checkout. No upstream source is copied into this repository. The training and inference paths here use `training_configure.json` and the supplied metadata, without changing the upstream global `config/base_info.py` setting.

Install packages from `requirements.txt` in a suitable Python environment. Training initializes the frozen VGG16 backbone from ImageNet weights through the upstream model; the first run may need the matching torchvision weight download or an existing cache.

## Get the dataset

The [Bearing-UAV repository](https://github.com/liukejia121/bearinguav) directs users to the original authors' [Bearing-UAV-90K dataset on Hugging Face](https://huggingface.co/datasets/HaoyZhou/bearinguav/tree/main). Download `Bearing_UAV_90K.zip` there and extract it so the directory layout is:

```text
/path/to/data/
└── Bearing_UAV_90K/
    ├── citya/ ... cityd/       # Satellite and UAV images
    └── c4m_254k_96bc_b15_s100_v3d/
        └── metadata/metadata.csv
```

GPPR uses the upstream dataset directly; this repository does not mirror it. Please follow the upstream dataset page for its provenance and citation. The fixed training protocol checks the downloaded `metadata.csv` against SHA-256 `f5e3f1ac3943793da33e7dffee4ff81b3eab05c1a32a5c057c3b79767052c3fa` and reports a mismatch if the dataset version differs.

## Data layout

The source `metadata.csv` is expected at a user-provided path. Its image columns contain paths such as `./Bearing_UAV_90K/citya/...jpg`. Pass `--data_root` as the directory containing `Bearing_UAV_90K`. The training loader resolves those paths without editing the original CSV. The original CSV's SHA-256 must match `splits/frame/manifest.json`.

The manifest retains the original server metadata path for provenance; the loader uses the path passed through `--metadata_csv` and checks its hash.

Each sample uses four satellite tiles (`p1` through `p4`) followed by one UAV target image. Images must have the same dimensions. GPPR returns normalized coordinates within that satellite block, not latitude and longitude.

## Train

Run from the repository root, replacing the data paths with your local paths:

```bash
python -m gppr.train \
  --metadata_csv /path/to/data/Bearing_UAV_90K/c4m_254k_96bc_b15_s100_v3d/metadata/metadata.csv \
  --data_root /path/to/data \
  --protocol_dir splits/frame \
  --output_dir runs/gppr_seed42
```

The released model is 2×2 with seed 42. Training writes `best_model.pth`, `run_config.json`, and checkpoint history under the output directory. A new run needs the full image dataset; the CSV and split indices alone do not contain images.

## Infer

Use the separate model bundle or an extracted directory containing `best_model.pth` and `run_config.json`:

```bash
python -m gppr.infer \
  --model /path/to/model.zip \
  --p1 /path/to/p1.jpg --p2 /path/to/p2.jpg \
  --p3 /path/to/p3.jpg --p4 /path/to/p4.jpg \
  --uav /path/to/uav.jpg
```

The script checks the architecture configuration hash and the checkpoint's protocol and metadata hashes against `run_config.json`. It applies the same image normalization as the upstream dataset and outputs the fixed three-step cycle prediction. The model bundle is a PyTorch pickle checkpoint; load only a trusted copy.

## Source provenance

`gppr/geometry.py` was extracted from the original single-view GPPR implementation; `gppr/model.py`, `gppr/cycle.py`, and `gppr/train.py` were repackaged from the checkpoint-compatible V5.4 code. The original training workflow and architecture are preserved apart from portable paths and the separate inference entry point.

## License

The GPPR code and documentation in this repository are licensed under [Apache License 2.0](LICENSE). Bearing-UAV is an external dependency with its own Apache-2.0 license and remains credited to its original authors. The dataset and GPPR checkpoint are not part of this source repository.
