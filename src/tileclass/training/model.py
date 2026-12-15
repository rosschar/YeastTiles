"""EfficientNet-B0 with a stem sized for the selected intensity channels,
stride=1 so 64x64 spatial resolution survives the
first conv. Shared by training (`training/supervised.py`,
`training/vicreg.py`) and inference (`classifiers/yeast_efficientnet.py`)
so they can never architecturally drift apart -- a training run
producing weights the inference side can't load would otherwise be a
silent, late-discovered bug.

`num_classes=None` gives an `nn.Identity()` head: VICReg
pretraining (`training/vicreg.py`) needs the raw 1280-dim feature vector
with no classification head at all, since that head only exists once
supervised training builds one on top of the pretrained backbone.
"""

from .channels import DEFAULT_INPUT_CHANNELS, input_channel_names


def build_yeast_efficientnet(
    num_classes: int | None, pretrained: bool = True, *, input_channels=DEFAULT_INPUT_CHANNELS
):
    """`pretrained=True` starts from ImageNet weights (only the stem's
    first conv is adapted for the input channels; see below) --
    appropriate for a cold start with no existing checkpoint. Training
    that warm-starts from an existing checkpoint should build with
    `pretrained=False` and then call `.load_state_dict(...)` itself, since
    the ImageNet init would just be immediately overwritten anyway.

    `num_classes=None` strips the classifier entirely (`nn.Identity()`),
    returning the raw 1280-dim pooled feature vector -- used for VICReg
    pretraining, which projects that feature vector itself rather than
    classifying it."""
    import torch.nn as nn
    import torchvision.models as models

    input_channels = input_channel_names(input_channels)
    channel_count = len(input_channels)
    weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    old_conv = model.features[0][0]
    new_conv = nn.Conv2d(
        in_channels=channel_count,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=(1, 1),  # was (2, 2) -- keeps 64x64 spatial resolution intact
        padding=old_conv.padding,
        bias=old_conv.bias is not None,
    )

    if pretrained:
        # Average the RGB filters and rescale the repeated filter so its
        # expected activation magnitude matches the original stem.
        import torch

        with torch.no_grad():
            mean_weight = old_conv.weight.mean(dim=1, keepdim=True)
            new_conv.weight.copy_(mean_weight.repeat(1, channel_count, 1, 1) * (3 / channel_count))
            if old_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)

    model.features[0][0] = new_conv
    model.input_channels = input_channels
    if num_classes is None:
        model.classifier = nn.Identity()
    else:
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model
