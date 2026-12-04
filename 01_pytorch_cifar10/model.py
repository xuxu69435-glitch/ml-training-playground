"""
CIFAR-10 图像分类模型定义（纯 PyTorch 手写实现）

包含两个模型，方便做对照实验：
1. ResNet18: 针对 CIFAR-10 (32x32 小图) 适配的经典残差网络（参考 kuangliu/pytorch-cifar）
2. SimpleCNN: 极简 3 层普通卷积网络（无残差连接），用于直观对比“深层网络 + 残差连接”带来的提升
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """
    ResNet-18 / ResNet-34 的核心基础模块（残差块）：

        输入 x ──┬──► Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN ──(+)──► ReLU ──► 输出
                 │                                              ▲
                 └─────────────── shortcut(x) ──────────────────┘

    核心思想：
    普通深层网络直接学习目标映射 H(x)，层数深了容易出现梯度消失/退化问题；
    残差块改为学习“残差” F(x) = H(x) - x，输出 F(x) + x。
    即使卷积层权重接近 0，信息与梯度也能通过 shortcut（恒等捷径）无损流过。
    """

    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        # 第一个 3x3 卷积：当 stride=2 时负责把特征图高宽减半（下采样）
        # 注意：后面紧跟 BatchNorm 时，卷积层的 bias 是冗余的，因此设为 bias=False
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)

        # 第二个 3x3 卷积：保持特征图尺寸不变
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        # 捷径连接（Shortcut）：
        # 如果尺寸发生变化(stride != 1)或通道数变化(in_planes != planes)，
        # 用一个 1x1 卷积把 x 对齐到相同形状，才能执行逐元素相加 (out += shortcut(x))
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)  # 核心：残差相加
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    """
    适配 CIFAR-10 (32x32) 的 ResNet 结构：

    与标准 ImageNet 版 ResNet (输入 224x224) 的关键区别：
    - ImageNet 第一层用 7x7 stride=2 卷积 + 3x3 MaxPool，直接把尺寸缩小 4 倍；
    - CIFAR-10 原图只有 32x32，过早下采样会丢失细节，因此第一层改为 3x3 stride=1 且去掉 MaxPool。

    张量形状演变（以 batch_size=B 为例）：
      输入:    [B,   3, 32, 32]
      conv1:   [B,  64, 32, 32]
      layer1:  [B,  64, 32, 32]  (stride=1)
      layer2:  [B, 128, 16, 16]  (stride=2)
      layer3:  [B, 256,  8,  8]  (stride=2)
      layer4:  [B, 512,  4,  4]  (stride=2)
      avgpool: [B, 512,  1,  1] -> flatten -> [B, 512]
      linear:  [B,  10]          (10 个类别的未归一化分数 logits)
    """

    def __init__(self, block, num_blocks: list[int], num_classes: int = 10):
        super().__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        # 只有当前 stage 的第 1 个 block 负责下采样，其余 block stride=1
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)  # [B, 512, 1, 1] -> [B, 512]
        out = self.linear(out)       # 输出 logits（CrossEntropyLoss 内部自带 Softmax）
        return out


class SimpleCNN(nn.Module):
    """
    极简 3 层卷积网络（无残差连接），用于和 ResNet-18 做基线对比。
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            # [B, 3, 32, 32] -> [B, 32, 16, 16]
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # [B, 32, 16, 16] -> [B, 64, 8, 8]
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # [B, 64, 8, 8] -> [B, 128, 4, 4]
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def build_model(name: str = "resnet18", num_classes: int = 10) -> nn.Module:
    """根据名称构建模型。"""
    name = name.lower()
    if name == "resnet18":
        return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)
    if name == "simple_cnn":
        return SimpleCNN(num_classes=num_classes)
    raise ValueError(f"Unsupported model: {name}. Choose from ['resnet18', 'simple_cnn'].")


def count_parameters(model: nn.Module) -> int:
    """统计模型可训练参数总量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # 快速自检：验证输入/输出张量形状与参数量
    dummy = torch.randn(4, 3, 32, 32)
    for model_name in ["simple_cnn", "resnet18"]:
        net = build_model(model_name)
        out = net(dummy)
        print(f"{model_name:10s} | output shape: {tuple(out.shape)} | params: {count_parameters(net):,}")
