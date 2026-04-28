from __future__ import annotations

import contextlib
import io
from typing import Iterable

import numpy as np
import torch
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def evaluate_coco_mask_ap(
    targets: Iterable[dict],
    predictions: list[dict],
    num_classes: int,
) -> dict[str, float]:
    """Evaluate instance segmentation predictions with COCO mask AP."""
    coco_gt = COCO()
    coco_gt.dataset = _build_coco_dataset(targets, num_classes)
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt.createIndex()

    if predictions:
        with contextlib.redirect_stdout(io.StringIO()):
            coco_dt = coco_gt.loadRes(predictions)
        coco_eval = COCOeval(coco_gt, coco_dt, "segm")
        with contextlib.redirect_stdout(io.StringIO()):
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
        stats = coco_eval.stats
        return {
            "mask_ap": float(stats[0]),
            "mask_ap50": float(stats[1]),
            "mask_ap75": float(stats[2]),
        }

    return {"mask_ap": 0.0, "mask_ap50": 0.0, "mask_ap75": 0.0}


def outputs_to_coco_predictions(
    outputs: list[dict],
    image_ids: list[int],
    score_thr: float,
    mask_thr: float,
    num_classes: int,
) -> list[dict]:
    records: list[dict] = []
    for output, image_id in zip(outputs, image_ids):
        boxes = output["boxes"].detach().cpu().numpy()
        labels = output["labels"].detach().cpu().numpy()
        scores = output["scores"].detach().cpu().numpy()
        masks = output["masks"].detach().cpu().numpy()

        for box, label, score, mask_pred in zip(boxes, labels, scores, masks):
            label = int(label)
            if float(score) < score_thr or label < 1 or label >= num_classes:
                continue

            binary_mask = (mask_pred[0] > mask_thr).astype(np.uint8)
            if int(binary_mask.sum()) == 0:
                continue

            x1, y1, x2, y2 = [float(value) for value in box]
            width = max(0.0, x2 - x1)
            height = max(0.0, y2 - y1)
            if width == 0.0 or height == 0.0:
                continue

            records.append(
                {
                    "image_id": int(image_id),
                    "category_id": label,
                    "bbox": [x1, y1, width, height],
                    "score": float(score),
                    "segmentation": _encode_binary_mask(binary_mask),
                }
            )
    return records


def _build_coco_dataset(targets: Iterable[dict], num_classes: int) -> dict:
    images = []
    annotations = []
    annotation_id = 1

    for target in targets:
        image_id = _image_id(target)
        masks = target["masks"].detach().cpu().numpy()
        labels = target["labels"].detach().cpu().numpy()
        boxes = target["boxes"].detach().cpu().numpy()
        areas = target["area"].detach().cpu().numpy()
        iscrowd = target["iscrowd"].detach().cpu().numpy()
        height, width = (
            masks.shape[-2:] if masks.ndim >= 3 else _empty_mask_size(target)
        )

        images.append({"id": image_id, "width": int(width), "height": int(height)})

        for mask, label, box, area, crowd in zip(masks, labels, boxes, areas, iscrowd):
            x1, y1, x2, y2 = [float(value) for value in box]
            annotations.append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": int(label),
                    "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                    "area": float(area),
                    "iscrowd": int(crowd),
                    "segmentation": _encode_binary_mask(mask.astype(np.uint8)),
                }
            )
            annotation_id += 1

    categories = [
        {"id": category_id, "name": f"class{category_id}"}
        for category_id in range(1, num_classes)
    ]
    return {
        "info": {},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }


def _image_id(target: dict) -> int:
    image_id = target["image_id"]
    if isinstance(image_id, torch.Tensor):
        return int(image_id.flatten()[0].item())
    return int(image_id)


def _empty_mask_size(target: dict) -> tuple[int, int]:
    if "size" in target:
        height, width = target["size"]
        return int(height), int(width)
    raise ValueError("Cannot infer image size from a target with no masks")


def _encode_binary_mask(mask: np.ndarray) -> dict:
    encoded = mask_utils.encode(np.asfortranarray(mask))
    encoded["counts"] = encoded["counts"].decode("utf-8")
    return encoded
