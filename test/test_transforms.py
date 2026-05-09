import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import tifffile


ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class DetectionTransformsTest(unittest.TestCase):
    def test_horizontal_flip_updates_boxes_and_masks(self):
        from dataset import RandomHorizontalFlip

        image, target = _sample_image_and_target()

        flipped_image, flipped_target = RandomHorizontalFlip(prob=1.0)(image, target)

        self.assertTrue(torch.equal(flipped_image, torch.flip(image, dims=[2])))
        self.assertTrue(
            torch.equal(
                flipped_target["boxes"],
                torch.tensor([[2.0, 1.0, 5.0, 3.0]], dtype=torch.float32),
            )
        )
        self.assertTrue(
            torch.equal(flipped_target["masks"], torch.flip(target["masks"], dims=[2]))
        )

    def test_vertical_flip_updates_boxes_and_masks(self):
        from dataset import RandomVerticalFlip

        image, target = _sample_image_and_target()

        flipped_image, flipped_target = RandomVerticalFlip(prob=1.0)(image, target)

        self.assertTrue(torch.equal(flipped_image, torch.flip(image, dims=[1])))
        self.assertTrue(
            torch.equal(
                flipped_target["boxes"],
                torch.tensor([[1.0, 1.0, 4.0, 3.0]], dtype=torch.float32),
            )
        )
        self.assertTrue(
            torch.equal(flipped_target["masks"], torch.flip(target["masks"], dims=[1]))
        )

    def test_rotate90_updates_boxes_masks_and_area(self):
        from dataset import RandomRotate90

        image, target = _sample_image_and_target()

        rotated_image, rotated_target = RandomRotate90(prob=1.0, choices=(1,))(
            image, target
        )

        self.assertEqual(tuple(rotated_image.shape), (3, 6, 4))
        self.assertTrue(
            torch.equal(
                rotated_target["boxes"],
                torch.tensor([[1.0, 2.0, 3.0, 5.0]], dtype=torch.float32),
            )
        )
        self.assertTrue(
            torch.equal(rotated_target["masks"], torch.rot90(target["masks"], 1, [1, 2]))
        )
        self.assertTrue(torch.equal(rotated_target["area"], torch.tensor([6.0])))

    def test_color_jitter_keeps_target_unchanged(self):
        from dataset import RandomColorJitter

        image, target = _sample_image_and_target()

        jittered_image, jittered_target = RandomColorJitter(
            brightness=0.2,
            contrast=0.0,
            prob=1.0,
            rng=_FixedRandom(1.0),
        )(image, target)

        self.assertTrue(torch.all(jittered_image <= 1.0))
        self.assertTrue(torch.all(jittered_image >= 0.0))
        self.assertTrue(torch.equal(jittered_target["boxes"], target["boxes"]))
        self.assertTrue(torch.equal(jittered_target["masks"], target["masks"]))

    def test_resize_detection_downscales_image_boxes_masks_and_area(self):
        from dataset import ResizeDetection

        image, target = _sample_image_and_target()

        resized_image, resized_target = ResizeDetection(min_size=2, max_size=3)(
            image, target
        )

        self.assertEqual(tuple(resized_image.shape), (3, 2, 3))
        self.assertEqual(tuple(resized_target["masks"].shape), (1, 2, 3))
        self.assertTrue(
            torch.equal(
                resized_target["boxes"],
                torch.tensor([[0.5, 0.5, 2.0, 1.5]], dtype=torch.float32),
            )
        )
        self.assertTrue(torch.equal(resized_target["area"], torch.tensor([1.5])))
        self.assertGreater(int(resized_target["masks"].sum()), 0)

    def test_dataset_resize_happens_before_instance_targets_are_built(self):
        from dataset import DLCVCellDataset

        with tempfile.TemporaryDirectory() as tmpdir:
            sample_dir = Path(tmpdir) / "sample"
            sample_dir.mkdir()
            image = np.zeros((4, 6, 3), dtype=np.uint8)
            mask = np.zeros((4, 6), dtype=np.uint8)
            mask[1:3, 1:4] = 1
            tifffile.imwrite(sample_dir / "image.tif", image)
            tifffile.imwrite(sample_dir / "class1.tif", mask)

            resized_image, resized_target = DLCVCellDataset(
                samples=[sample_dir],
                resize_min_size=2,
                resize_max_size=3,
            )[0]

        self.assertEqual(tuple(resized_image.shape), (3, 2, 3))
        self.assertEqual(tuple(resized_target["masks"].shape), (1, 2, 3))
        self.assertTrue(
            torch.equal(
                resized_target["boxes"],
                torch.tensor([[0.0, 0.0, 2.0, 1.0]], dtype=torch.float32),
            )
        )


def _sample_image_and_target():
    image = torch.arange(3 * 4 * 6, dtype=torch.float32).reshape(3, 4, 6).div(100.0)
    mask = torch.zeros((1, 4, 6), dtype=torch.uint8)
    mask[:, 1:3, 1:4] = 1
    target = {
        "boxes": torch.tensor([[1.0, 1.0, 4.0, 3.0]], dtype=torch.float32),
        "labels": torch.tensor([1], dtype=torch.int64),
        "masks": mask,
        "image_id": torch.tensor([7], dtype=torch.int64),
        "area": torch.tensor([6.0], dtype=torch.float32),
        "iscrowd": torch.tensor([0], dtype=torch.int64),
    }
    return image, target


class _FixedRandom:
    def __init__(self, uniform_value: float):
        self.uniform_value = uniform_value

    def random(self):
        return 0.0

    def uniform(self, _low, _high):
        return self.uniform_value


if __name__ == "__main__":
    unittest.main()
