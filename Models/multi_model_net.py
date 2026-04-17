#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
multimodal_progress_net.py

功能：
  - 传感器支路：1D CNN，从 seq_imu_mag [B, L, C_s] 提取特征 z_s [B, D_s]
  - 图像支路：Swin-Tiny（timm），从 img [B, 3, H, W] 提取特征 z_v [B, D_v]
  - 多模态 late fusion：拼接 [z_s, z_v] -> MLP -> logits [B, K]
  - 保留单模态 CNN1DProgressNet 方便与你之前的 baseline 对比

依赖：
  - torch
  - timm   (pip install timm)

使用方式示例（单模态）：
  from multimodal_progress_net import CNN1DProgressNet
  model = CNN1DProgressNet(in_channels=C_s, num_classes=K)

使用方式示例（多模态）：
  from multimodal_progress_net import MultiModalProgressNet
  model = MultiModalProgressNet(in_channels_sensor=C_s, num_classes=K)
  logits = model(seq, img)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ===================== 1. 传感器支路：1D CNN Backbone =====================

class SensorBackbone1D(nn.Module):
    """
    传感器特征提取 backbone：
      输入:  seq [B, L, C_s]
      输出:  z_s [B, D_s]
    其中 C_s 是传感器通道数（IMU+磁场），D_s 是特征维度（默认 128）。
    """

    def __init__(self, in_channels: int, feature_dim: int = 768):
        super().__init__()
        # 简单两层 1D CNN + GAP，你可以根据需要加深
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, feature_dim, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, C_s]
        return: [B, feature_dim]
        """
        # Conv1d 期望 [B, C, L]，这里做一个 transpose
        x = x.transpose(1, 2)         # -> [B, C_s, L]
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x).squeeze(-1)  # -> [B, feature_dim]
        return x


class CNN1DProgressNet(nn.Module):
    """
    单模态版本（与你之前的 baseline 对齐）：
      输入:  seq [B, L, C_s]
      输出:  logits [B, K]
    用 SensorBackbone1D 提取 z_s，再用线性层做分类。
    """

    def __init__(self, in_channels: int, num_classes: int, feature_dim: int = 128):
        super().__init__()
        self.backbone = SensorBackbone1D(in_channels, feature_dim)
        self.head = nn.Linear(feature_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, L, C_s]
        return: logits [B, K]
        """
        z_s = self.backbone(x)        # [B, D_s]
        logits = self.head(z_s)       # [B, K]
        return logits


# ===================== 2. 图像支路：Swin Backbone =====================

class ImageBackboneSwin(nn.Module):
    """
    图像特征提取 backbone：
      输入:  img [B, 3, H, W]
      输出:  z_v [B, D_v]

    默认使用 timm 的 Swin-Tiny 预训练模型，并在顶上加一个线性层把维度压到 out_dim。
    """

    def __init__(
        self,
        model_name: str = "swin_tiny_patch4_window7_224.ms_in1k",
        pretrained: bool = True,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        try:
            import timm
        except ImportError as e:
            raise ImportError(
                "需要安装 timm 才能使用 ImageBackboneSwin，"
                "请先运行: pip install timm"
            ) from e

        # num_classes=0 表示不加分类头，直接输出特征向量
        self.encoder = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0
        )
        self.encoder_out_dim = self.encoder.num_features  # swin_tiny 一般是 768 维

        # 顶部线性层，把 768 压缩到 out_dim（例如 128）
        # self.proj = nn.Linear(encoder_out_dim, out_dim)

        if freeze_backbone:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """
        img: [B, 3, H, W]
        return: z_v [B, out_dim]
        """
        feat = self.encoder(img)      # [B, encoder_out_dim]
        # z_v = self.proj(feat)         # [B, out_dim]
        return feat


# ===================== 3. 多模态 late fusion 网络 =====================

class MultiModalProgressNet(nn.Module):
    """
    多模态 late fusion 网络：

      - 传感器支路:
          seq [B, L, C_s] -> SensorBackbone1D -> z_s [B, D_s]

      - 图像支路:
          img [B, 3, H, W] -> ImageBackboneSwin -> z_v [B, D_v]

      - 融合:
          z = concat(z_s, z_v) -> MLP -> logits [B, K]
    """

    def __init__(
        self,
        in_channels_sensor: int,
        num_classes: int,
        sensor_feature_dim: int = 128,
        fusion_hidden_dim: int = 256,
        swin_name: str = "swin_tiny_patch4_window7_224.ms_in1k",
        swin_pretrained: bool = True,
        freeze_swin: bool = True,
    ):
        super().__init__()

        # 1) 传感器支路
        self.sensor_backbone = SensorBackbone1D(
            in_channels=in_channels_sensor,
            feature_dim=sensor_feature_dim,
        )

        # 2) 图像支路
        self.image_backbone = ImageBackboneSwin(
            model_name=swin_name,
            pretrained=swin_pretrained,
            freeze_backbone=freeze_swin,
        )

        # 3) late fusion + 分类头
        fusion_in_dim = sensor_feature_dim + 768
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_in_dim, fusion_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(fusion_hidden_dim, num_classes),
        )

    def forward(self, seq: torch.Tensor, img: torch.Tensor) -> torch.Tensor:
        """
        seq: [B, L, C_s]
        img: [B, 3, H, W]
        return: logits [B, K]
        """
        # z_s = self.sensor_backbone(seq)  # [B, D_s]
        # z_v = self.image_backbone(img)   # [B, D_v]
        # z = torch.cat([z_s, z_v], dim=-1)  # [B, D_s + D_v]
        # logits = self.fusion_mlp(z)        # [B, K]
        # return logits
        z_s = self.sensor_backbone(seq)     # [B, D_s]
        # z_v = self.image_backbone(img)    # 暂时不用图像
        z_v = torch.zeros(
            (z_s.size(0), 768),
            device=z_s.device,
            dtype=z_s.dtype,
        )
        z = torch.cat([z_s, z_v], dim=-1)
        logits = self.fusion_mlp(z)
        return logits
        
    

# ===================== 4. 简单自测 =====================

if __name__ == "__main__":
    """
    简单冒烟测试：
      - 构造假数据：seq [B, L, C_s] & img [B, 3, 224, 224]
      - 跑单模态 CNN1DProgressNet
      - 跑多模态 MultiModalProgressNet
    注意：需要已安装 timm 才能跑多模态测试。
    """
    B = 4
    L = 10
    C_s = 16   # 例如 IMU 13 + 磁场 3
    K = 20

    # ------- 单模态 CNN 测试 -------
    seq = torch.randn(B, L, C_s)
    cnn_model = CNN1DProgressNet(in_channels=C_s, num_classes=K, feature_dim=128)
    logits_s = cnn_model(seq)
    print("[TEST] CNN1DProgressNet logits_s.shape:", logits_s.shape)  # [4, 20]

    # ------- 多模态 MultiModalProgressNet 测试 -------
    try:
        img = torch.randn(B, 3, 224, 224)
        mm_model = MultiModalProgressNet(
            in_channels_sensor=C_s,
            num_classes=K,
            sensor_feature_dim=128,
            fusion_hidden_dim=256,
            swin_name="swin_tiny_patch4_window7_224.ms_in1k",
            swin_pretrained=True,
            freeze_swin=True,
        )
        logits = mm_model(seq, img)
        print("[TEST] MultiModalProgressNet logits.shape:", logits.shape)  # [4, 20]
    except ImportError as e:
        print("[WARN] 未安装 timm，跳过多模态部分测试。", e)
