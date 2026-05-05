import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class ModelFactoryTest(unittest.TestCase):
    def test_instance_segmentation_model_uses_convnext_base_fpn_backbone(self):
        import model

        fake_model = _fake_maskrcnn_model()
        fake_features = mock.Mock()
        fake_features.named_parameters.return_value = []
        fake_convnext = SimpleNamespace(features=fake_features)
        fake_backbone = SimpleNamespace()

        with (
            mock.patch.object(
                model,
                "maskrcnn_resnet50_fpn_v2",
                create=True,
                side_effect=AssertionError("ResNet-50 Mask R-CNN builder was called"),
            ),
            mock.patch.object(
                model,
                "convnext_base",
                create=True,
                return_value=fake_convnext,
            ) as convnext_builder,
            mock.patch.object(
                model,
                "BackboneWithFPN",
                create=True,
                return_value=fake_backbone,
            ) as backbone_builder,
            mock.patch.object(
                model,
                "MaskRCNN",
                create=True,
                return_value=fake_model,
            ) as maskrcnn_builder,
        ):
            result = model.get_instance_segmentation_model(
                pretrained_backbone=False,
                min_size=384,
                max_size=512,
            )

        self.assertIs(result, fake_model)
        convnext_builder.assert_called_once_with(weights=None)
        backbone_builder.assert_called_once()
        maskrcnn_builder.assert_called_once_with(
            fake_backbone,
            num_classes=model.NUM_MODEL_CLASSES,
            min_size=384,
            max_size=512,
        )


def _fake_maskrcnn_model():
    box_predictor = SimpleNamespace(
        cls_score=SimpleNamespace(in_features=256),
    )
    mask_predictor = SimpleNamespace(
        conv5_mask=SimpleNamespace(in_channels=128, out_channels=256),
    )
    roi_heads = SimpleNamespace(
        box_predictor=box_predictor,
        mask_predictor=mask_predictor,
        score_thresh=None,
    )
    return SimpleNamespace(roi_heads=roi_heads)


if __name__ == "__main__":
    unittest.main()
