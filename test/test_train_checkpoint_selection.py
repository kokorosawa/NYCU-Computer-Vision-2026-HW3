import sys
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class TrainCheckpointSelectionTest(unittest.TestCase):
    def test_convnext_training_defaults_use_adamw_recipe(self):
        import train

        args = train.build_arg_parser().parse_args([])

        self.assertEqual(args.optimizer, "adamw")
        self.assertEqual(args.lr, 1e-4)
        self.assertEqual(args.weight_decay, 0.05)
        self.assertEqual(args.scheduler, "cosine")
        self.assertEqual(args.warmup_epochs, 3)

    def test_build_optimizer_supports_adamw_and_sgd(self):
        import train

        model = torch.nn.Linear(2, 1)

        adamw_args = train.build_arg_parser().parse_args(
            ["--optimizer", "adamw", "--lr", "0.0003", "--weight-decay", "0.01"]
        )
        adamw = train._build_optimizer(model, adamw_args)
        self.assertIsInstance(adamw, torch.optim.AdamW)
        self.assertEqual(adamw.param_groups[0]["lr"], 0.0003)
        self.assertEqual(adamw.param_groups[0]["weight_decay"], 0.01)

        sgd_args = train.build_arg_parser().parse_args(
            [
                "--optimizer",
                "sgd",
                "--lr",
                "0.0025",
                "--momentum",
                "0.95",
                "--weight-decay",
                "0.0005",
            ]
        )
        sgd = train._build_optimizer(model, sgd_args)
        self.assertIsInstance(sgd, torch.optim.SGD)
        self.assertEqual(sgd.param_groups[0]["lr"], 0.0025)
        self.assertEqual(sgd.param_groups[0]["momentum"], 0.95)
        self.assertEqual(sgd.param_groups[0]["weight_decay"], 0.0005)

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
