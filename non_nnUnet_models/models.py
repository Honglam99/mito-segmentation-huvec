"""The four comparison networks. Each takes a (B, C, 512, 512) image and returns (B, 2, 512, 512) logits
(background, mitochondria).

    'unet'          standard U-Net (Ronneberger et al., 2015), trained from scratch, 1-channel z-score input
    'resnet18_unet' U-Net decoder on an ImageNet-pretrained ResNet-18 encoder (torchvision)
    'deeplabv3'     torchvision's DeepLabV3 head on the same pretrained ResNet-18 encoder (output stride 8)
    'segformer'     SegFormer-B1 from Segmentation Models PyTorch (ImageNet-pretrained MiT-B1 encoder)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models._utils import IntermediateLayerGetter
from torchvision.models.segmentation.deeplabv3 import DeepLabV3, DeepLabHead

NUM_CLASSES = 2

# input normalization and channel count of each model (see transforms.py)
NORMALIZATION = {'unet': 'zscore', 'resnet18_unet': 'imagenet', 'deeplabv3': 'imagenet', 'segformer': 'imagenet'}
IN_CHANNELS = {'unet': 1, 'resnet18_unet': 3, 'deeplabv3': 3, 'segformer': 3}


# -- standard U-Net ---------------------------------------------------------------------------------------------

def double_conv(in_ch, out_ch):
    """2x (conv3x3 -> BN -> ReLU), same padding."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Standard U-Net with same padding and BatchNorm.
    Encoder: 64, 128, 256, 512 channels; bottleneck 1024 channels at 1/16 (2x2 max-pool).
    Decoder: 2x2 transposed conv -> concatenate skip -> double_conv, then a 1x1 conv to the classes."""

    FEATURES = (64, 128, 256, 512, 1024)

    def __init__(self, in_channels=1, num_classes=NUM_CLASSES):
        super().__init__()
        f = self.FEATURES
        self.encoder = nn.ModuleList(
            [double_conv(in_channels, f[0])] + [double_conv(f[i], f[i + 1]) for i in range(len(f) - 1)])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(f[i + 1], f[i], kernel_size=2, stride=2) for i in reversed(range(len(f) - 1)))
        self.decoder = nn.ModuleList(double_conv(2 * f[i], f[i]) for i in reversed(range(len(f) - 1)))
        self.head = nn.Conv2d(f[0], num_classes, kernel_size=1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        skips = []
        for i, block in enumerate(self.encoder):
            x = block(x if i == 0 else self.pool(x))
            skips.append(x)
        x = skips.pop()                                  # bottleneck
        for up, block in zip(self.up, self.decoder):
            x = block(torch.cat([skips.pop(), up(x)], dim=1))
        return self.head(x)


# -- ResNet18-UNet ----------------------------------------------------------------------------------------------

def _conv_bn_relu(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class DecoderBlock(nn.Module):
    """2x upsample -> concatenate encoder skip -> 2x (conv3x3-BN-ReLU)."""

    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv1 = _conv_bn_relu(in_ch + skip_ch, out_ch)
        self.conv2 = _conv_bn_relu(out_ch, out_ch)

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv2(self.conv1(x))


class ResNet18UNet(nn.Module):
    """U-Net with an ImageNet-pretrained ResNet-18 encoder.
    Encoder skips for a 512x512 input: stem 64 ch at 1/2, layer1 64 ch at 1/4, layer2 128 ch at 1/8,
    layer3 256 ch at 1/16, layer4 (bottleneck) 512 ch at 1/32.
    Decoder: 5 upsampling blocks (256, 128, 64, 32, 16 ch) back to full resolution, then a 3x3 conv to the classes."""

    DECODER_CHANNELS = (256, 128, 64, 32, 16)

    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.pool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        skip_channels = (256, 128, 64, 64, 0)  # layer3, layer2, layer1, stem, none
        in_channels = (512,) + self.DECODER_CHANNELS[:-1]
        self.decoder = nn.ModuleList(
            DecoderBlock(i, s, o) for i, s, o in zip(in_channels, skip_channels, self.DECODER_CHANNELS))
        self.head = nn.Conv2d(self.DECODER_CHANNELS[-1], num_classes, kernel_size=3, padding=1)

    def forward(self, x):
        s0 = self.stem(x)
        s1 = self.layer1(self.pool(s0))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        x = self.layer4(s3)
        for block, skip in zip(self.decoder, (s3, s2, s1, s0, None)):
            x = block(x, skip)
        return self.head(x)


# -- DeepLabV3 --------------------------------------------------------------------------------------------------

def _dilate_stage(stage, dilation):
    """Turn a strided ResNet stage into a dilated one (stride 1, dilated 3x3 convs), as torchvision's
    replace_stride_with_dilation does for ResNet-50 (it is not available for ResNet-18). Weights are unchanged."""
    for m in stage.modules():
        if isinstance(m, nn.Conv2d):
            if m.stride == (2, 2):
                m.stride = (1, 1)
            if m.kernel_size == (3, 3):
                m.dilation = (dilation, dilation)
                m.padding = (dilation, dilation)


class DeepLabV3R18(nn.Module):
    """DeepLabV3 on a ResNet-18 encoder with output stride 8; torchvision upsamples the output to the input size."""

    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        _dilate_stage(backbone.layer3, 2)   # output stride 16 -> 8
        _dilate_stage(backbone.layer4, 4)
        backbone = IntermediateLayerGetter(backbone, return_layers={'layer4': 'out'})
        self.net = DeepLabV3(backbone, DeepLabHead(512, num_classes), aux_classifier=None)

    def forward(self, x):
        return self.net(x)['out']


# -- SegFormer-B1 -----------------------------------------------------------------------------------------------

def segformer_b1(num_classes=NUM_CLASSES, pretrained=True):
    """SMP SegFormer with a MiT-B1 encoder (ImageNet weights if pretrained; decoder randomly initialized).
    The MLP decoder predicts at 1/4 resolution and SMP upsamples the output to full resolution."""
    import segmentation_models_pytorch as smp
    return smp.Segformer(encoder_name='mit_b1', encoder_weights='imagenet' if pretrained else None,
                         in_channels=3, classes=num_classes)


def build_model(name, pretrained=True):
    """pretrained=True loads the ImageNet encoder weights (used for training); pretrained=False builds the same
    network without downloading them (used before loading trained weights). The U-Net has no pretrained weights."""
    if name == 'unet':
        return UNet(IN_CHANNELS['unet'], NUM_CLASSES)
    if name == 'resnet18_unet':
        return ResNet18UNet(NUM_CLASSES, pretrained)
    if name == 'deeplabv3':
        return DeepLabV3R18(NUM_CLASSES, pretrained)
    if name == 'segformer':
        return segformer_b1(NUM_CLASSES, pretrained)
    raise ValueError(f'unknown model {name!r}; choose from {list(NORMALIZATION)}')
