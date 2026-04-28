import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as mask_utils


ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class CocoEvalTest(unittest.TestCase):
    def test_mask_ap_is_high_for_matching_prediction(self):
        import coco_eval

        mask = torch.zeros((1, 10, 10), dtype=torch.uint8)
        mask[:, 2:7, 3:8] = 1
        target = {
            "boxes": torch.tensor([[3.0, 2.0, 8.0, 7.0]], dtype=torch.float32),
            "labels": torch.tensor([1], dtype=torch.int64),
            "masks": mask,
            "image_id": torch.tensor([12], dtype=torch.int64),
            "area": torch.tensor([25.0], dtype=torch.float32),
            "iscrowd": torch.tensor([0], dtype=torch.int64),
        }
        encoded = mask_utils.encode(np.asfortranarray(mask[0].numpy()))
        encoded["counts"] = encoded["counts"].decode("utf-8")
        predictions = [
            {
                "image_id": 12,
                "category_id": 1,
                "bbox": [3.0, 2.0, 5.0, 5.0],
                "score": 0.99,
                "segmentation": encoded,
            }
        ]

        metrics = coco_eval.evaluate_coco_mask_ap([target], predictions, num_classes=5)

        self.assertGreater(metrics["mask_ap"], 0.99)
        self.assertGreater(metrics["mask_ap50"], 0.99)

    def test_empty_target_masks_keep_image_size(self):
        import coco_eval

        target = {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.int64),
            "masks": torch.zeros((0, 6, 8), dtype=torch.uint8),
            "image_id": torch.tensor([3], dtype=torch.int64),
            "area": torch.zeros((0,), dtype=torch.float32),
            "iscrowd": torch.zeros((0,), dtype=torch.int64),
        }

        dataset = coco_eval._build_coco_dataset([target], num_classes=5)

        self.assertEqual(dataset["images"][0]["height"], 6)
        self.assertEqual(dataset["images"][0]["width"], 8)


if __name__ == "__main__":
    unittest.main()
