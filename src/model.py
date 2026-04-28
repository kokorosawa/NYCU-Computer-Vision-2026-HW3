from __future__ import annotations

import inspect

from torchvision.models import ResNet50_Weights
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

NUM_CELL_CLASSES = 4
NUM_MODEL_CLASSES = NUM_CELL_CLASSES + 1


def get_instance_segmentation_model(
    num_classes: int = NUM_MODEL_CLASSES,
    pretrained_backbone: bool = True,
    trainable_backbone_layers: int = 3,
    min_size: int = 512,
    max_size: int = 512,
    box_score_thresh: float = 0.05,
):
    """Create a Mask R-CNN model with heads for four cell classes plus background."""
    kwargs = {
        "trainable_backbone_layers": trainable_backbone_layers,
        "min_size": min_size,
        "max_size": max_size,
    }

    signature = inspect.signature(maskrcnn_resnet50_fpn)
    if "weights" in signature.parameters:
        kwargs["weights"] = None
    else:
        kwargs["pretrained"] = False

    if "weights_backbone" in signature.parameters:
        kwargs["weights_backbone"] = _resnet50_weights(pretrained_backbone)
    else:
        kwargs["pretrained_backbone"] = pretrained_backbone

    model = maskrcnn_resnet50_fpn(**kwargs)

    box_in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(box_in_features, num_classes)

    mask_in_features = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = model.roi_heads.mask_predictor.conv5_mask.out_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        mask_in_features,
        hidden_layer,
        num_classes,
    )
    model.roi_heads.score_thresh = box_score_thresh
    return model


def count_parameters(model, trainable_only: bool = True) -> int:
    parameters = model.parameters()
    if trainable_only:
        parameters = (param for param in parameters if param.requires_grad)
    return sum(param.numel() for param in parameters)


def _resnet50_weights(pretrained_backbone: bool):
    if not pretrained_backbone:
        return None
    return ResNet50_Weights.DEFAULT
