from __future__ import annotations

from torchvision.models import ConvNeXt_Base_Weights, convnext_base
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.backbone_utils import BackboneWithFPN, LastLevelMaxPool

NUM_CELL_CLASSES = 4
NUM_MODEL_CLASSES = NUM_CELL_CLASSES + 1
CONVNEXT_BASE_FPN_CHANNELS = [128, 256, 512, 1024]
CONVNEXT_RETURN_LAYERS = {"1": "0", "3": "1", "5": "2", "7": "3"}


def get_instance_segmentation_model(
    num_classes: int = NUM_MODEL_CLASSES,
    pretrained_backbone: bool = True,
    trainable_backbone_layers: int = 3,
    min_size: int = 512,
    max_size: int = 512,
    box_score_thresh: float = 0.05,
):
    """Create a Mask R-CNN model with a ConvNeXt-Base FPN backbone."""
    convnext = convnext_base(weights=_convnext_base_weights(pretrained_backbone))
    _set_trainable_convnext_layers(convnext.features, trainable_backbone_layers)

    backbone = BackboneWithFPN(
        convnext.features,
        return_layers=CONVNEXT_RETURN_LAYERS,
        in_channels_list=CONVNEXT_BASE_FPN_CHANNELS,
        out_channels=256,
        extra_blocks=LastLevelMaxPool(),
    )
    backbone.out_channels = 256

    model = MaskRCNN(
        backbone,
        num_classes=num_classes,
        min_size=min_size,
        max_size=max_size,
    )
    model.roi_heads.score_thresh = box_score_thresh
    return model


def count_parameters(model, trainable_only: bool = True) -> int:
    parameters = model.parameters()
    if trainable_only:
        parameters = (param for param in parameters if param.requires_grad)
    return sum(param.numel() for param in parameters)


def _convnext_base_weights(pretrained_backbone: bool):
    if not pretrained_backbone:
        return None
    return ConvNeXt_Base_Weights.DEFAULT


def _set_trainable_convnext_layers(features, trainable_backbone_layers: int) -> None:
    if not 0 <= trainable_backbone_layers <= 4:
        raise ValueError("trainable_backbone_layers must be between 0 and 4")

    stage_to_modules = {
        1: ("0", "1"),
        2: ("2", "3"),
        3: ("4", "5"),
        4: ("6", "7"),
    }
    trainable_stage_ids = set(range(4 - trainable_backbone_layers + 1, 5))
    trainable_module_names = {
        module_name
        for stage_id in trainable_stage_ids
        for module_name in stage_to_modules[stage_id]
    }

    for name, parameter in features.named_parameters():
        parameter.requires_grad = name.split(".", maxsplit=1)[0] in trainable_module_names
