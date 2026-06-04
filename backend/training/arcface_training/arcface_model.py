"""
ArcFace 字符分类模型 — "分类预训练 + 余弦匹配"。

训练时: 输入单张图片 → Backbone → 256-dim embedding → ArcFace head → N 类 logits
推理时: 输入单张图片 → Backbone → L2-normalized 256-dim embedding
        两张图的相似度 = cosine_similarity(emb1, emb2)
"""

import math

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ================================================================
# Backbone
# ================================================================

class LiteBackbone(nn.Module):
    """轻量 CNN 特征提取网络（调试用，不建议正式训练）。"""

    def __init__(self, embedding_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                                    # 112 → 56

            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                                    # 56 → 28

            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                                    # 28 → 14

            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                                    # 14 → 7
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)


class ResNet18Backbone(nn.Module):
    """ResNet-18 特征提取网络，适配 112×112 输入。"""

    def __init__(self, embedding_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        import torchvision.models as models
        resnet = models.resnet18(weights=None)

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = nn.Identity()                # 112×112 不池化，保留空间信息
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512, embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return F.normalize(x, p=2, dim=1)


# ================================================================
# ArcFace Head — 加性角边界损失
# ================================================================

class ArcFaceHead(nn.Module):
    """
    ArcFace (Additive Angular Margin Loss).

    参考: Deng et al. "ArcFace: Additive Angular Margin Loss for Deep Face Recognition"

    参数:
      in_features:  embedding 维度 (256)
      out_features: 类别数
      s:            特征缩放因子 (默认 30)
      m:            角边界 (默认 0.35 弧度 ≈ 20°)
    """

    def __init__(self, in_features: int, out_features: int, s: float = 30.0, m: float = 0.35):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)      # cos(π - m) = -cos(m)
        self.mm = math.sin(math.pi - m) * m  # sin(π - m) * m = sin(m) * m

        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embedding: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        embedding: [B, D]  L2-normalized
        labels:    [B]     class indices (not one-hot)
        返回: [B, C] logits (未归一化)，可直接喂给 CrossEntropyLoss
        """
        # 权重 L2 归一化
        W = F.normalize(self.weight, p=2, dim=1)      # [C, D]
        cosine = F.linear(embedding, W)                 # [B, C]

        # m=0 → 等价于 scaled cosine softmax（训练初期预热用）
        if self.m < 1e-8:
            return cosine * self.s

        # sin(theta) = sqrt(1 - cos²(theta))
        sine = torch.sqrt((1.0 - cosine ** 2).clamp(min=1e-8))

        # cos(theta + m) = cos(theta)*cos(m) - sin(theta)*sin(m)
        phi = cosine * self.cos_m - sine * self.sin_m   # [B, C]

        # 阈值近似（官方 ArcFace 技巧，防梯度异常）
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # one-hot: 仅对目标类别施加 margin
        one_hot = torch.zeros_like(cosine, device=embedding.device)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)

        output = one_hot * phi + (1.0 - one_hot) * cosine
        output *= self.s

        return output

    def set_margin(self, m: float):
        """动态更新 margin（用于 warmup 策略）。"""
        self.m = m
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m


# ================================================================
# 完整模型 wrapper
# ================================================================

class ArcFaceClassifier(nn.Module):
    """分类训练模型 = Backbone + ArcFace Head。"""

    def __init__(self, num_classes: int, backbone: str = "resnet18", embedding_dim: int = 256,
                 s: float = 30.0, m: float = 0.35, dropout: float = 0.3):
        super().__init__()
        if backbone == "lite":
            self.backbone = LiteBackbone(embedding_dim, dropout)
        elif backbone == "resnet18":
            self.backbone = ResNet18Backbone(embedding_dim, dropout)
        else:
            raise ValueError(f"不支持的 backbone: {backbone}")
        self.head = ArcFaceHead(embedding_dim, num_classes, s=s, m=m)

    def forward(self, x: torch.Tensor, labels: Optional[torch.Tensor] = None):
        emb = self.backbone(x)                     # [B, D] L2-normalized
        if labels is not None:
            return self.head(emb, labels)           # [B, C] ArcFace logits
        return emb                                  # 推理：只返回 embedding


def create_model(num_classes: int, backbone: str = "resnet18", embedding_dim: int = 256,
                 s: float = 30.0, m: float = 0.35) -> ArcFaceClassifier:
    """工厂函数：创建 ArcFace 分类模型。"""
    return ArcFaceClassifier(num_classes, backbone=backbone, embedding_dim=embedding_dim, s=s, m=m)
