"""ResNet-18 with the CIFAR stem (3x3 stride-1 conv, no max-pool).

Written by hand instead of patching torchvision.models.resnet18, so the
spatial sizes are easy to follow: 32 -> 32 (layer1) -> 16 (layer2)
-> 8 (layer3) -> 4 (layer4).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """Two 3x3 conv layers with a residual connection."""

    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.shortcut = nn.Identity()
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out),
            )

    def forward(self, x):
        """Apply the block to a feature map of shape (B, c_in, H, W)."""
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18(nn.Module):
    """ResNet-18 for 32x32 inputs.

    The model takes images in [0, 1] and normalises them itself, so the
    attack code can work directly in pixel space and the epsilon bound is
    measured there, as the assignment asks.

    Args:
        num_classes (int): Number of output logits.
        mean (tuple[float]): Per-channel mean of the training split.
        std (tuple[float]): Per-channel std of the training split.
    """

    def __init__(self, num_classes=10, mean=(0.4914, 0.4822, 0.4465),
                 std=(0.2470, 0.2435, 0.2616)):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))
        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._stage(64, 64, stride=1)
        self.layer2 = self._stage(64, 128, stride=2)
        self.layer3 = self._stage(128, 256, stride=2)
        self.layer4 = self._stage(256, 512, stride=2)
        self.fc = nn.Linear(512, num_classes)

    @staticmethod
    def _stage(c_in, c_out, stride):
        """Two basic blocks; the first one may downsample."""
        return nn.Sequential(BasicBlock(c_in, c_out, stride), BasicBlock(c_out, c_out, 1))

    def forward(self, x):
        """Return logits.

        Args:
            x (Tensor): Images in [0, 1], shape (B, 3, 32, 32).

        Returns:
            Tensor: Logits, shape (B, num_classes).
        """
        x = (x - self.mean) / self.std
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)
