import sys
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class InferenceTTATest(unittest.TestCase):
    def test_arg_parser_defaults_to_no_tta(self):
        import inference

        args = inference.build_arg_parser().parse_args(["--checkpoint", "model.pt"])

        self.assertEqual(args.tta, "none")
        self.assertEqual(args.tta_nms_iou, 0.5)

    def test_arg_parser_accepts_full_flip_tta(self):
        import inference

        args = inference.build_arg_parser().parse_args(
            ["--checkpoint", "model.pt", "--tta", "flips"]
        )

        self.assertEqual(args.tta, "flips")

    def test_horizontal_flip_output_restores_boxes_and_masks(self):
        import inference

        mask = torch.zeros((1, 1, 4, 6), dtype=torch.float32)
        mask[:, :, 1:3, 4:6] = 1.0
        output = {
            "boxes": torch.tensor([[4.0, 1.0, 6.0, 3.0]]),
            "labels": torch.tensor([2]),
            "scores": torch.tensor([0.9]),
            "masks": mask,
        }

        restored = inference._restore_horizontal_flip_output(output, image_width=6)

        self.assertTrue(
            torch.equal(restored["boxes"], torch.tensor([[0.0, 1.0, 2.0, 3.0]]))
        )
        expected_mask = torch.zeros((1, 1, 4, 6), dtype=torch.float32)
        expected_mask[:, :, 1:3, 0:2] = 1.0
        self.assertTrue(torch.equal(restored["masks"], expected_mask))

    def test_vertical_flip_output_restores_boxes_and_masks(self):
        import inference

        mask = torch.zeros((1, 1, 4, 6), dtype=torch.float32)
        mask[:, :, 2:4, 1:3] = 1.0
        output = {
            "boxes": torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
            "labels": torch.tensor([2]),
            "scores": torch.tensor([0.9]),
            "masks": mask,
        }

        restored = inference._restore_flip_output(
            output,
            image_height=4,
            image_width=6,
            flip_dims=(1,),
        )

        self.assertTrue(
            torch.equal(restored["boxes"], torch.tensor([[1.0, 0.0, 3.0, 2.0]]))
        )
        expected_mask = torch.zeros((1, 1, 4, 6), dtype=torch.float32)
        expected_mask[:, :, 0:2, 1:3] = 1.0
        self.assertTrue(torch.equal(restored["masks"], expected_mask))

    def test_horizontal_tta_runs_original_and_flipped_predictions(self):
        import inference

        model = _FakeInferenceModel(
            [
                _output(box=[0.0, 1.0, 2.0, 3.0], score=0.7),
                _output(box=[4.0, 1.0, 6.0, 3.0], score=0.9),
            ]
        )
        image = torch.zeros((3, 4, 6), dtype=torch.float32)

        output = inference._predict_with_tta(
            model,
            image,
            tta_mode="hflip",
            nms_iou_threshold=0.5,
        )

        self.assertEqual(model.call_count, 2)
        self.assertEqual(output["boxes"].shape[0], 1)
        self.assertTrue(
            torch.equal(output["boxes"], torch.tensor([[0.0, 1.0, 2.0, 3.0]]))
        )
        self.assertTrue(torch.equal(output["scores"], torch.tensor([0.9])))

    def test_full_flip_tta_runs_four_predictions(self):
        import inference

        model = _FakeInferenceModel(
            [
                _output(box=[0.0, 1.0, 2.0, 3.0], score=0.6),
                _output(box=[4.0, 1.0, 6.0, 3.0], score=0.7),
                _output(box=[0.0, 1.0, 2.0, 3.0], score=0.8),
                _output(box=[4.0, 1.0, 6.0, 3.0], score=0.9),
            ]
        )
        image = torch.zeros((3, 4, 6), dtype=torch.float32)

        output = inference._predict_with_tta(
            model,
            image,
            tta_mode="flips",
            nms_iou_threshold=0.5,
        )

        self.assertEqual(model.call_count, 4)
        self.assertEqual(output["boxes"].shape[0], 1)
        self.assertTrue(
            torch.equal(output["boxes"], torch.tensor([[0.0, 1.0, 2.0, 3.0]]))
        )
        self.assertTrue(torch.equal(output["scores"], torch.tensor([0.9])))


class _FakeInferenceModel:
    def __init__(self, outputs):
        self.outputs = outputs
        self.call_count = 0

    def __call__(self, images):
        self.call_count += 1
        return [self.outputs[self.call_count - 1]]


def _output(box, score):
    mask = torch.zeros((1, 1, 4, 6), dtype=torch.float32)
    x1, y1, x2, y2 = [int(value) for value in box]
    mask[:, :, y1:y2, x1:x2] = 1.0
    return {
        "boxes": torch.tensor([box]),
        "labels": torch.tensor([1]),
        "scores": torch.tensor([score]),
        "masks": mask,
    }


if __name__ == "__main__":
    unittest.main()
