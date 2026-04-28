from __future__ import annotations

import random
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import tifffile
import torch
import torch.nn.functional as F
from scipy import ndimage
from torch.utils.data import DataLoader, Dataset


NUM_CELL_CLASSES = 4
NUM_MODEL_CLASSES = NUM_CELL_CLASSES + 1
CLASS_FILENAMES = tuple(f"class{idx}.tif" for idx in range(1, NUM_CELL_CLASSES + 1))


def find_image_dirs(root: str | Path) -> list[Path]:
    """Return sorted sample directories that contain an image.tif file."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")

    samples = sorted(path for path in root.iterdir() if path.is_dir() and (path / "image.tif").is_file())
    if not samples:
        raise ValueError(f"No sample directories with image.tif were found in {root}")
    return samples


def split_train_val(
    samples: Sequence[str | Path],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[Path], list[Path]]:
    """Create a deterministic train/validation split from sample directories."""
    if not 0 <= val_ratio < 1:
        raise ValueError("val_ratio must satisfy 0 <= val_ratio < 1")

    shuffled = [Path(sample) for sample in samples]
    random.Random(seed).shuffle(shuffled)

    if len(shuffled) <= 1 or val_ratio == 0:
        return shuffled, []

    val_count = max(1, round(len(shuffled) * val_ratio))
    val_count = min(val_count, len(shuffled) - 1)
    return shuffled[val_count:], shuffled[:val_count]


def collate_fn(batch):
    """Collate function expected by torchvision detection models."""
    images, targets = zip(*batch)
    return list(images), list(targets)


class DLCVCellDataset(Dataset):
    """Dataset for HW3 cell instance segmentation samples.

    Each sample directory is expected to contain image.tif and zero or more
    class1.tif ... class4.tif masks. Non-zero values in a class mask are treated
    as instance ids. Binary masks can optionally be split into connected
    components.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        samples: Sequence[str | Path] | None = None,
        transforms: Callable | None = None,
        split_binary_masks: bool = True,
        resize_min_size: int | None = None,
        resize_max_size: int | None = None,
    ) -> None:
        if samples is None:
            if root is None:
                raise ValueError("Either root or samples must be provided")
            samples = find_image_dirs(root)

        self.samples = [Path(sample) for sample in samples]
        if not self.samples:
            raise ValueError("DLCVCellDataset received an empty sample list")

        self.transforms = transforms
        self.split_binary_masks = split_binary_masks
        self.resize_min_size = resize_min_size
        self.resize_max_size = resize_max_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample_dir = self.samples[index]
        image_path = sample_dir / "image.tif"
        image_array = _to_rgb_uint8(_read_tif(image_path))
        resize_size = _dataset_resize_size(
            image_array.shape[0],
            image_array.shape[1],
            self.resize_min_size,
            self.resize_max_size,
        )
        if resize_size is not None:
            image_array = _resize_image_array(image_array, resize_size)

        height, width = image_array.shape[:2]
        image = torch.from_numpy(image_array).permute(2, 0, 1).float().div(255.0)

        boxes: list[list[float]] = []
        labels: list[int] = []
        masks: list = []

        for class_label, filename in enumerate(CLASS_FILENAMES, start=1):
            mask_path = sample_dir / filename
            if not mask_path.is_file():
                continue

            mask_array = _to_2d_mask(_read_tif(mask_path))
            if resize_size is not None:
                mask_array = _resize_mask_array(mask_array, resize_size)

            for instance_mask in _instance_masks(mask_array, self.split_binary_masks):
                ys, xs = np.where(instance_mask)
                if ys.size == 0 or xs.size == 0:
                    continue

                x_min = float(xs.min())
                y_min = float(ys.min())
                x_max = float(min(xs.max() + 1, width))
                y_max = float(min(ys.max() + 1, height))
                if x_max <= x_min or y_max <= y_min:
                    continue

                boxes.append([x_min, y_min, x_max, y_max])
                labels.append(class_label)
                masks.append(instance_mask.astype(np.uint8))

        if masks:
            masks_tensor = torch.as_tensor(np.stack(masks, axis=0), dtype=torch.uint8)
            boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.as_tensor(labels, dtype=torch.int64)
            area = (boxes_tensor[:, 2] - boxes_tensor[:, 0]) * (
                boxes_tensor[:, 3] - boxes_tensor[:, 1]
            )
        else:
            masks_tensor = torch.zeros((0, height, width), dtype=torch.uint8)
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
            area = torch.zeros((0,), dtype=torch.float32)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "masks": masks_tensor,
            "image_id": torch.tensor([index], dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros((len(labels),), dtype=torch.int64),
        }

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target


class ComposeDetectionTransforms:
    def __init__(self, transforms: Sequence[Callable]) -> None:
        self.transforms = list(transforms)

    def __call__(self, image: torch.Tensor, target: dict):
        for transform in self.transforms:
            image, target = transform(image, target)
        return image, target


class ResizeDetection:
    """Resize detection images and targets before moving them to the training device."""

    def __init__(
        self,
        min_size: int = 512,
        max_size: int = 512,
        mask_chunk_size: int = 8,
    ) -> None:
        self.min_size = min_size
        self.max_size = max_size
        self.mask_chunk_size = max(1, mask_chunk_size)

    def __call__(self, image: torch.Tensor, target: dict):
        height, width = image.shape[-2:]
        new_height, new_width = _resized_size(height, width, self.min_size, self.max_size)
        if (new_height, new_width) == (height, width):
            return image, target

        target = _copy_target(target)
        resized_image = F.interpolate(
            image[None],
            size=(new_height, new_width),
            mode="bilinear",
            align_corners=False,
        )[0]

        if target["boxes"].numel() > 0:
            scale_x = new_width / width
            scale_y = new_height / height
            boxes = target["boxes"].clone()
            boxes[:, 0::2] *= scale_x
            boxes[:, 1::2] *= scale_y
            boxes[:, 0::2].clamp_(0, new_width)
            boxes[:, 1::2].clamp_(0, new_height)
            target["boxes"] = boxes
            target["area"] = _box_areas(boxes)

        target["masks"] = _resize_masks_nearest(
            target["masks"],
            (new_height, new_width),
            self.mask_chunk_size,
        )
        return resized_image, target


class RandomHorizontalFlip:
    def __init__(self, prob: float = 0.5, rng=None) -> None:
        self.prob = prob
        self.rng = rng if rng is not None else random

    def __call__(self, image: torch.Tensor, target: dict):
        if self.rng.random() >= self.prob:
            return image, target

        width = image.shape[-1]
        target = _copy_target(target)
        boxes = target["boxes"].clone()
        if boxes.numel() > 0:
            x_min = boxes[:, 0].clone()
            x_max = boxes[:, 2].clone()
            boxes[:, 0] = width - x_max
            boxes[:, 2] = width - x_min
            target["boxes"] = boxes
        target["masks"] = torch.flip(target["masks"], dims=[2])
        return torch.flip(image, dims=[2]), target


class RandomVerticalFlip:
    def __init__(self, prob: float = 0.5, rng=None) -> None:
        self.prob = prob
        self.rng = rng if rng is not None else random

    def __call__(self, image: torch.Tensor, target: dict):
        if self.rng.random() >= self.prob:
            return image, target

        height = image.shape[-2]
        target = _copy_target(target)
        boxes = target["boxes"].clone()
        if boxes.numel() > 0:
            y_min = boxes[:, 1].clone()
            y_max = boxes[:, 3].clone()
            boxes[:, 1] = height - y_max
            boxes[:, 3] = height - y_min
            target["boxes"] = boxes
        target["masks"] = torch.flip(target["masks"], dims=[1])
        return torch.flip(image, dims=[1]), target


class RandomRotate90:
    def __init__(
        self,
        prob: float = 0.5,
        choices: Sequence[int] = (1, 2, 3),
        rng=None,
    ) -> None:
        self.prob = prob
        self.choices = tuple(choices)
        self.rng = rng if rng is not None else random

    def __call__(self, image: torch.Tensor, target: dict):
        if self.rng.random() >= self.prob or not self.choices:
            return image, target

        k = self.rng.choice(self.choices) if hasattr(self.rng, "choice") else random.choice(self.choices)
        k = int(k) % 4
        if k == 0:
            return image, target

        height, width = image.shape[-2:]
        rotated_image = torch.rot90(image, k, dims=[1, 2])
        target = _copy_target(target)
        target["masks"] = torch.rot90(target["masks"], k, dims=[1, 2])
        target["boxes"] = _boxes_from_masks(target["masks"], fallback=target["boxes"])
        target["area"] = _box_areas(target["boxes"])

        # Preserve valid empty tensors for rotations where H/W swap.
        if target["boxes"].numel() > 0:
            max_height, max_width = (width, height) if k % 2 else (height, width)
            target["boxes"][:, 0::2].clamp_(0, max_width)
            target["boxes"][:, 1::2].clamp_(0, max_height)
        return rotated_image, target


class RandomColorJitter:
    def __init__(
        self,
        brightness: float = 0.1,
        contrast: float = 0.1,
        prob: float = 0.5,
        rng=None,
    ) -> None:
        self.brightness = max(0.0, brightness)
        self.contrast = max(0.0, contrast)
        self.prob = prob
        self.rng = rng if rng is not None else random

    def __call__(self, image: torch.Tensor, target: dict):
        if self.rng.random() >= self.prob:
            return image, target

        image = image.clone()
        if self.brightness > 0:
            factor = self.rng.uniform(1.0 - self.brightness, 1.0 + self.brightness)
            image = image * factor
        if self.contrast > 0:
            factor = self.rng.uniform(1.0 - self.contrast, 1.0 + self.contrast)
            mean = image.mean(dim=(1, 2), keepdim=True)
            image = (image - mean) * factor + mean
        return image.clamp(0.0, 1.0), target


def build_train_transforms(
    flip_prob: float = 0.5,
    rotate90_prob: float = 0.5,
    color_jitter: float = 0.1,
):
    transforms = []
    if flip_prob > 0:
        transforms.extend(
            [
                RandomHorizontalFlip(prob=flip_prob),
                RandomVerticalFlip(prob=flip_prob),
            ]
        )
    if rotate90_prob > 0:
        transforms.append(RandomRotate90(prob=rotate90_prob))
    if color_jitter > 0:
        transforms.append(
            RandomColorJitter(
                brightness=color_jitter,
                contrast=color_jitter,
                prob=0.5,
            )
        )
    return ComposeDetectionTransforms(transforms) if transforms else None


def make_dataloaders(
    train_dir: str | Path,
    batch_size: int = 2,
    val_ratio: float = 0.2,
    seed: int = 42,
    num_workers: int = 2,
    train_transforms: Callable | None = None,
    val_transforms: Callable | None = None,
):
    """Build train and validation dataloaders for Mask R-CNN training."""
    train_samples, val_samples = split_train_val(find_image_dirs(train_dir), val_ratio, seed)
    train_dataset = DLCVCellDataset(samples=train_samples, transforms=train_transforms)
    val_dataset = (
        DLCVCellDataset(samples=val_samples, transforms=val_transforms)
        if val_samples
        else None
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_fn,
        )
        if val_dataset is not None
        else None
    )
    return train_loader, val_loader


def _copy_target(target: dict) -> dict:
    return {
        key: value.clone() if isinstance(value, torch.Tensor) else value
        for key, value in target.items()
    }


def _boxes_from_masks(masks: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    if masks.numel() == 0:
        return fallback.clone()

    boxes = []
    for mask in masks:
        ys, xs = torch.where(mask > 0)
        if ys.numel() == 0 or xs.numel() == 0:
            boxes.append(torch.zeros((4,), dtype=fallback.dtype, device=fallback.device))
            continue
        boxes.append(
            torch.stack(
                [
                    xs.min().to(dtype=fallback.dtype),
                    ys.min().to(dtype=fallback.dtype),
                    (xs.max() + 1).to(dtype=fallback.dtype),
                    (ys.max() + 1).to(dtype=fallback.dtype),
                ]
            )
        )
    return torch.stack(boxes, dim=0).to(device=fallback.device)


def _box_areas(boxes: torch.Tensor) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.zeros((0,), dtype=boxes.dtype, device=boxes.device)
    return (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (
        boxes[:, 3] - boxes[:, 1]
    ).clamp(min=0)


def _resized_size(
    height: int,
    width: int,
    min_size: int,
    max_size: int,
) -> tuple[int, int]:
    min_original_size = min(height, width)
    max_original_size = max(height, width)
    scale = min(min_size / min_original_size, max_size / max_original_size)
    return max(1, int(round(height * scale))), max(1, int(round(width * scale)))


def _dataset_resize_size(
    height: int,
    width: int,
    min_size: int | None,
    max_size: int | None,
) -> tuple[int, int] | None:
    if min_size is None or max_size is None:
        return None
    resized_size = _resized_size(height, width, min_size, max_size)
    return None if resized_size == (height, width) else resized_size


def _resize_image_array(array, size: tuple[int, int]):
    from PIL import Image

    image = Image.fromarray(array)
    width_height = (size[1], size[0])
    return np.ascontiguousarray(
        image.resize(width_height, resample=Image.Resampling.BILINEAR)
    ).copy()


def _resize_mask_array(array, size: tuple[int, int]):
    from PIL import Image

    mask = Image.fromarray(array.astype(np.int32, copy=False))
    width_height = (size[1], size[0])
    return np.asarray(mask.resize(width_height, resample=Image.Resampling.NEAREST))


def _resize_masks_nearest(
    masks: torch.Tensor,
    size: tuple[int, int],
    chunk_size: int,
) -> torch.Tensor:
    if masks.numel() == 0:
        return masks.new_zeros((0, size[0], size[1]))

    resized_chunks = []
    for chunk in masks.split(chunk_size, dim=0):
        resized_chunks.append(
            F.interpolate(chunk[:, None].float(), size=size, mode="nearest")[
                :, 0
            ].to(dtype=masks.dtype)
        )
    return torch.cat(resized_chunks, dim=0)


def _read_tif(path: Path):
    return np.asarray(tifffile.imread(str(path)))


def _to_rgb_uint8(array):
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

    if array.dtype == np.uint8:
        return np.ascontiguousarray(array)

    array = array.astype(np.float32)
    min_value = float(array.min())
    max_value = float(array.max())
    if max_value > min_value:
        array = (array - min_value) / (max_value - min_value)
    array = (array * 255.0).clip(0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def _to_2d_mask(array):
    array = np.squeeze(array)
    if array.ndim == 2:
        return array
    if array.ndim == 3:
        if array.shape[-1] in (3, 4):
            return array[..., 0]
        return array[0]
    raise ValueError(f"Cannot convert mask array with shape {array.shape} to 2D")


def _instance_masks(mask_array, split_binary_masks: bool) -> Iterable:
    object_ids = np.unique(mask_array)
    object_ids = object_ids[object_ids != 0]
    if object_ids.size == 0:
        return []

    if split_binary_masks and object_ids.size == 1:
        return _connected_components(mask_array > 0)

    return [(mask_array == object_id) for object_id in object_ids]


def _connected_components(binary_mask) -> list:
    labeled, count = ndimage.label(binary_mask)
    return [(labeled == component_id) for component_id in range(1, count + 1)]
