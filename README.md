# DLCV HW3: Cell Instance Segmentation

## 314581007 吳念澤

## Introduction

This repository contains a Mask R-CNN based solution for DLCV HW3 cell instance
segmentation. The final model uses a ConvNeXt-Base backbone with FPN, COCO-style
mask AP validation, and submission JSON generation for the test set.

- `src/dataset.py`: TIFF image/mask loading, instance extraction, resizing, and training augmentations.
- `src/model.py`: Mask R-CNN with ConvNeXt-Base FPN backbone.
- `src/train.py`: training loop, validation loss, COCO mask AP evaluation, and checkpoint saving.
- `src/inference.py`: checkpoint loading, optional flip TTA, NMS merging, and submission JSON export.
- `src/coco_eval.py`: COCO-style segmentation AP utilities.
- `report/`: ECCV 2026 style report source, assets, and compiled PDF.

## Environment Setup

The project uses Python 3.11 and `uv`.

```bash
uv sync
```

The PyTorch dependency is pinned to CUDA 12.4 in `pyproject.toml`.

## Usage

Example final-model training command:

```bash
uv run python src/train.py \
  --train-dir train \
  --output-dir outputs/convnext_base_adamw \
  --epochs 200 \
  --batch-size 10 \
  --optimizer adamw \
  --lr 1e-4 \
  --weight-decay 0.05 \
  --scheduler cosine \
  --warmup-epochs 3 \
  --best-metric mask_ap
```

Checkpoints are written to the selected output directory:

- `best.pt`: best validation mask AP checkpoint.
- `best_loss.pt`: best validation loss checkpoint.
- `last.pt`: latest checkpoint.

## Inference

Generate a submission JSON from a trained checkpoint:

```bash
uv run python src/inference.py \
  --checkpoint outputs/convnext_base_adamw/best.pt \
  --test-dir test_release \
  --mapping-json test_image_name_to_ids.json \
  --output-json submission.json \
  --tta flips
```

Build the report PDF:

```bash
cd report
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

## Performance Snapshot

The best saved checkpoint is `outputs/convnext_base_adamw/best.pt`, selected by
validation mask AP. It reaches 0.3035 validation mask AP and 1.0902 best
validation loss on the deterministic 80/20 split.

![Leaderboard result](report/asset/leaderboard.png)
