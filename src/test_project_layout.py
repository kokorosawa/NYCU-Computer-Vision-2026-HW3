import importlib
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class ProjectLayoutTest(unittest.TestCase):
    def test_expected_top_level_modules_exist(self):
        for filename in ("dataset.py", "model.py", "train.py", "inference.py"):
            with self.subTest(filename=filename):
                self.assertTrue((SRC_ROOT / filename).is_file())

    def test_dataset_helpers_find_and_split_train_samples(self):
        dataset = importlib.import_module("dataset")

        samples = dataset.find_image_dirs(ROOT / "train")
        self.assertEqual(len(samples), 209)

        train_samples, val_samples = dataset.split_train_val(
            samples, val_ratio=0.2, seed=7
        )
        repeated_train, repeated_val = dataset.split_train_val(
            samples, val_ratio=0.2, seed=7
        )

        self.assertEqual(train_samples, repeated_train)
        self.assertEqual(val_samples, repeated_val)
        self.assertEqual(len(train_samples) + len(val_samples), len(samples))
        self.assertFalse(set(train_samples) & set(val_samples))

    def test_model_and_train_public_entrypoints_import_without_heavy_deps(self):
        model = importlib.import_module("model")
        train = importlib.import_module("train")
        inference = importlib.import_module("inference")

        self.assertEqual(model.NUM_MODEL_CLASSES, 5)
        self.assertTrue(callable(model.get_instance_segmentation_model))
        self.assertTrue(callable(train.build_arg_parser))
        self.assertTrue(callable(train.main))
        self.assertTrue(callable(inference.build_arg_parser))
        self.assertTrue(callable(inference.main))


if __name__ == "__main__":
    unittest.main()
