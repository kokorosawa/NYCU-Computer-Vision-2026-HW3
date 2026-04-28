import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class TrainCheckpointSelectionTest(unittest.TestCase):
    def test_mask_ap_best_metric_prefers_larger_values(self):
        import train

        self.assertTrue(train._is_better_checkpoint(0.42, 0.40, "mask_ap"))
        self.assertFalse(train._is_better_checkpoint(0.38, 0.40, "mask_ap"))

    def test_loss_best_metric_prefers_smaller_values(self):
        import train

        self.assertTrue(train._is_better_checkpoint(0.38, 0.40, "loss"))
        self.assertFalse(train._is_better_checkpoint(0.42, 0.40, "loss"))


if __name__ == "__main__":
    unittest.main()
