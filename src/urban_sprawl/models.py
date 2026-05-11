from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - optional training dependency
    torch = None
    nn = None
    F = None


if nn is not None:

    class ConvBlock(nn.Module):
        def __init__(self, in_channels: int, out_channels: int):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.block(x)


    class AttentionGate(nn.Module):
        def __init__(self, gate_channels: int, skip_channels: int, inter_channels: int):
            super().__init__()
            self.gate = nn.Conv2d(gate_channels, inter_channels, 1)
            self.skip = nn.Conv2d(skip_channels, inter_channels, 1)
            self.psi = nn.Conv2d(inter_channels, 1, 1)

        def forward(self, gate, skip):
            attention = torch.sigmoid(self.psi(torch.relu(self.gate(gate) + self.skip(skip))))
            return skip * attention


    class AttentionUNet(nn.Module):
        """Compact Attention U-Net for 4-6 band satellite segmentation."""

        def __init__(self, in_channels: int = 4, num_classes: int = 5, base: int = 32):
            super().__init__()
            self.enc1 = ConvBlock(in_channels, base)
            self.enc2 = ConvBlock(base, base * 2)
            self.enc3 = ConvBlock(base * 2, base * 4)
            self.pool = nn.MaxPool2d(2)
            self.bridge = ConvBlock(base * 4, base * 8)
            self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
            self.att3 = AttentionGate(base * 4, base * 4, base * 2)
            self.dec3 = ConvBlock(base * 8, base * 4)
            self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
            self.att2 = AttentionGate(base * 2, base * 2, base)
            self.dec2 = ConvBlock(base * 4, base * 2)
            self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
            self.att1 = AttentionGate(base, base, max(base // 2, 1))
            self.dec1 = ConvBlock(base * 2, base)
            self.head = nn.Conv2d(base, num_classes, 1)

        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            bridge = self.bridge(self.pool(e3))
            d3 = self.up3(bridge)
            d3 = self.dec3(torch.cat([d3, self.att3(d3, e3)], dim=1))
            d2 = self.up2(d3)
            d2 = self.dec2(torch.cat([d2, self.att2(d2, e2)], dim=1))
            d1 = self.up1(d2)
            d1 = self.dec1(torch.cat([d1, self.att1(d1, e1)], dim=1))
            return self.head(d1)


    class MultiScaleDeepLabLite(nn.Module):
        """Lightweight DeepLabV3+-style model with atrous multi-scale fusion."""

        def __init__(self, in_channels: int = 4, num_classes: int = 5, base: int = 32):
            super().__init__()
            self.stem = ConvBlock(in_channels, base)
            self.down = nn.Sequential(nn.MaxPool2d(2), ConvBlock(base, base * 2))
            self.aspp = nn.ModuleList(
                [
                    nn.Conv2d(base * 2, base, 1),
                    nn.Conv2d(base * 2, base, 3, padding=2, dilation=2),
                    nn.Conv2d(base * 2, base, 3, padding=4, dilation=4),
                    nn.Conv2d(base * 2, base, 3, padding=6, dilation=6),
                ]
            )
            self.fuse = ConvBlock(base * 4 + base, base)
            self.head = nn.Conv2d(base, num_classes, 1)

        def forward(self, x):
            low = self.stem(x)
            high = self.down(low)
            high = torch.cat([branch(high) for branch in self.aspp], dim=1)
            high = F.interpolate(high, size=low.shape[-2:], mode="bilinear", align_corners=False)
            return self.head(self.fuse(torch.cat([low, high], dim=1)))


def build_model(name: str, in_channels: int = 4, num_classes: int = 5):
    if nn is None:
        raise ImportError("Install torch to build deep learning models.")
    normalized = name.lower().replace("-", "_")
    if normalized in {"attention_unet", "unet"}:
        return AttentionUNet(in_channels=in_channels, num_classes=num_classes)
    if normalized in {"deeplabv3_plus", "deeplab", "multiscale_deeplab_lite"}:
        return MultiScaleDeepLabLite(in_channels=in_channels, num_classes=num_classes)
    raise ValueError(f"Unknown model architecture: {name}")
