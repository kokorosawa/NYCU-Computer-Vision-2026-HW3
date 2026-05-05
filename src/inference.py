import argparse
import json
from pathlib import Path

import numpy as np
import tifffile
import torch
from pycocotools import mask as mask_utils
from torchvision.ops import batched_nms

from model import NUM_CELL_CLASSES, get_instance_segmentation_model


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run inference and build submission JSON.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, default=Path("test_release"))
    parser.add_argument("--mapping-json", type=Path, default=Path("test_image_name_to_ids.json"))
    parser.add_argument("--output-json", type=Path, default=Path("submission.json"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--score-thr", type=float, default=0.0)
    parser.add_argument("--mask-thr", type=float, default=0.5)
    parser.add_argument(
        "--tta",
        choices=("none", "hflip", "vflip", "hvflip", "flips"),
        default="none",
    )
    parser.add_argument("--tta-nms-iou", type=float, default=0.5)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    device = _resolve_device(args.device)

    mapping = _load_mapping(args.mapping_json)
    image_names = sorted(mapping.keys())

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    ckpt_args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}

    model = get_instance_segmentation_model(
        num_classes=int(ckpt_args.get("num_classes", NUM_CELL_CLASSES + 1)),
        pretrained_backbone=False,
        trainable_backbone_layers=int(ckpt_args.get("trainable_backbone_layers", 3)),
        min_size=int(ckpt_args.get("min_size", 512)),
        max_size=int(ckpt_args.get("max_size", 512)),
        box_score_thresh=float(args.score_thr),
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    predictions = []
    with torch.no_grad():
        for image_name in image_names:
            image_path = args.test_dir / image_name
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing test image: {image_path}")

            image = _load_image_tensor(image_path).to(device)
            outputs = _predict_with_tta(
                model,
                image,
                tta_mode=args.tta,
                nms_iou_threshold=args.tta_nms_iou,
            )
            image_id = int(mapping[image_name]["id"])
            predictions.extend(
                _build_records_from_output(
                    outputs=outputs,
                    image_id=image_id,
                    score_thr=args.score_thr,
                    mask_thr=args.mask_thr,
                )
            )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as file:
        json.dump(predictions, file)
    print(f"saved {len(predictions)} predictions to {args.output_json}")
    return 0


def _load_mapping(mapping_path: Path) -> dict[str, dict]:
    with mapping_path.open("r", encoding="utf-8") as file:
        raw = json.load(file)
    if not isinstance(raw, list):
        raise ValueError("mapping json must be a list of objects")
    return {item["file_name"]: item for item in raw}


def _load_image_tensor(image_path: Path) -> torch.Tensor:
    image_array = np.asarray(tifffile.imread(str(image_path)))
    image_array = _to_rgb_uint8(image_array)
    return torch.from_numpy(image_array).permute(2, 0, 1).float().div(255.0)


def _to_rgb_uint8(array: np.ndarray) -> np.ndarray:
    array = np.squeeze(array)
    if array.ndim == 2:
        array = np.stack([array, array, array], axis=-1)
    elif array.ndim == 3:
        if array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
            array = np.moveaxis(array, 0, -1)
        if array.shape[-1] == 1:
            array = np.repeat(array, 3, axis=-1)
        elif array.shape[-1] >= 3:
            array = array[..., :3]
        else:
            raise ValueError(f"Cannot convert image array with shape {array.shape} to RGB")
    else:
        raise ValueError(f"Cannot convert image array with shape {array.shape} to RGB")

    if array.dtype != np.uint8:
        array = array.astype(np.float32)
        min_value = float(array.min())
        max_value = float(array.max())
        if max_value > min_value:
            array = (array - min_value) / (max_value - min_value)
        array = (array * 255.0).clip(0, 255).astype(np.uint8)

    return np.ascontiguousarray(array)


def _predict_with_tta(
    model,
    image: torch.Tensor,
    tta_mode: str,
    nms_iou_threshold: float,
) -> dict[str, torch.Tensor]:
    output = model([image])[0]
    if tta_mode == "none":
        return output

    outputs = [output]
    for flip_dims in _tta_flip_dims(tta_mode):
        flipped_image = torch.flip(image, dims=flip_dims)
        flipped_output = model([flipped_image])[0]
        outputs.append(
            _restore_flip_output(
                flipped_output,
                image_height=image.shape[-2],
                image_width=image.shape[-1],
                flip_dims=flip_dims,
            )
        )
    return _merge_outputs_with_nms(outputs, nms_iou_threshold)


def _tta_flip_dims(tta_mode: str) -> list[tuple[int, ...]]:
    if tta_mode == "hflip":
        return [(2,)]
    if tta_mode == "vflip":
        return [(1,)]
    if tta_mode == "hvflip":
        return [(1, 2)]
    if tta_mode == "flips":
        return [(2,), (1,), (1, 2)]
    raise ValueError(f"Unsupported TTA mode: {tta_mode}")


def _restore_horizontal_flip_output(
    output: dict[str, torch.Tensor],
    image_width: int,
) -> dict[str, torch.Tensor]:
    return _restore_flip_output(
        output,
        image_height=0,
        image_width=image_width,
        flip_dims=(2,),
    )


def _restore_flip_output(
    output: dict[str, torch.Tensor],
    image_height: int,
    image_width: int,
    flip_dims: tuple[int, ...],
) -> dict[str, torch.Tensor]:
    restored = {key: value.clone() for key, value in output.items()}
    boxes = restored["boxes"]
    if boxes.numel() > 0:
        if 2 in flip_dims:
            x1 = boxes[:, 0].clone()
            x2 = boxes[:, 2].clone()
            boxes[:, 0] = image_width - x2
            boxes[:, 2] = image_width - x1
        if 1 in flip_dims:
            y1 = boxes[:, 1].clone()
            y2 = boxes[:, 3].clone()
            boxes[:, 1] = image_height - y2
            boxes[:, 3] = image_height - y1

    mask_dims = []
    if 1 in flip_dims:
        mask_dims.append(-2)
    if 2 in flip_dims:
        mask_dims.append(-1)
    restored["masks"] = torch.flip(restored["masks"], dims=mask_dims)
    return restored


def _merge_outputs_with_nms(
    outputs: list[dict[str, torch.Tensor]],
    iou_threshold: float,
) -> dict[str, torch.Tensor]:
    merged = {
        key: torch.cat([output[key] for output in outputs], dim=0)
        for key in ("boxes", "labels", "scores", "masks")
    }
    if merged["boxes"].numel() == 0:
        return merged

    keep = batched_nms(
        merged["boxes"],
        merged["scores"],
        merged["labels"],
        iou_threshold,
    )
    return {key: value[keep] for key, value in merged.items()}


def _build_records_from_output(
    outputs: dict,
    image_id: int,
    score_thr: float,
    mask_thr: float,
) -> list[dict]:
    boxes = outputs["boxes"].detach().cpu().numpy()
    labels = outputs["labels"].detach().cpu().numpy()
    scores = outputs["scores"].detach().cpu().numpy()
    masks = outputs["masks"].detach().cpu().numpy()

    records = []
    for box, label, score, mask_pred in zip(boxes, labels, scores, masks):
        if float(score) < score_thr:
            continue
        if int(label) < 1 or int(label) > NUM_CELL_CLASSES:
            continue

        binary_mask = (mask_pred[0] > mask_thr).astype(np.uint8)
        if int(binary_mask.sum()) == 0:
            continue

        x1, y1, x2, y2 = [float(value) for value in box]
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)
        if width == 0.0 or height == 0.0:
            continue

        encoded = mask_utils.encode(np.asfortranarray(binary_mask))
        encoded["counts"] = encoded["counts"].decode("utf-8")

        records.append(
            {
                "image_id": image_id,
                "category_id": int(label),
                "bbox": [x1, y1, width, height],
                "score": float(score),
                "segmentation": encoded,
            }
        )
    return records


def _resolve_device(requested_device: str | None) -> torch.device:
    if requested_device is not None:
        return torch.device(requested_device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    raise SystemExit(main())
