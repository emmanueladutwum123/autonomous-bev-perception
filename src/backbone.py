"""
ResNet-50 backbone with Feature Pyramid Network (FPN).
Outputs multi-scale feature maps at strides 8, 16, 32 for BEV pooling.
Reference: Feature Pyramid Networks for Object Detection (Lin et al., CVPR 2017)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights


class FPN(nn.Module):
    """Lateral connections + top-down pathway for multi-scale features."""

    def __init__(self, in_channels: list[int], out_channels: int = 256):
        super().__init__()
        self.laterals = nn.ModuleList([
            nn.Conv2d(c, out_channels, 1) for c in in_channels
        ])
        self.outputs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, 3, padding=1) for _ in in_channels
        ])

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        # Top-down pathway
        out = [lat(f) for lat, f in zip(self.laterals, features)]
        for i in range(len(out) - 2, -1, -1):
            out[i] = out[i] + F.interpolate(out[i + 1], size=out[i].shape[-2:], mode="nearest")
        return [conv(o) for conv, o in zip(self.outputs, out)]


class CameraBackbone(nn.Module):
    """
    ResNet-50 pretrained on ImageNet with FPN.
    Returns feature maps at 3 scales (stride 8, 16, 32).
    Each camera image is processed independently; features are later fused in BEV.
    """

    def __init__(self, fpn_out_channels: int = 256, pretrained: bool = True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        base = resnet50(weights=weights)

        # Strip classifier head, keep feature stages
        self.stem   = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1 = base.layer1   # stride 4  → 256 ch
        self.layer2 = base.layer2   # stride 8  → 512 ch
        self.layer3 = base.layer3   # stride 16 → 1024 ch
        self.layer4 = base.layer4   # stride 32 → 2048 ch

        self.fpn = FPN(in_channels=[512, 1024, 2048], out_channels=fpn_out_channels)
        self.out_channels = fpn_out_channels

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """
        Args:
            x: (B, 3, H, W) camera image
        Returns:
            list of 3 feature maps at strides 8, 16, 32 — each (B, C, H/s, W/s)
        """
        x = self.stem(x)
        c1 = self.layer1(x)   # stride 4
        c2 = self.layer2(c1)  # stride 8
        c3 = self.layer3(c2)  # stride 16
        c4 = self.layer4(c3)  # stride 32
        return self.fpn([c2, c3, c4])
