#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
1D CNN baseline for progress classification on IMU + MAG sequences.

Input shape (training code侧保证):
    x: [B, L, C_in]
        - B: batch size
        - L: sequence length (e.g., 10)
        - C_in: channel dimension (e.g., 10 or 16)

Network:
    1) Permute to [B, C_in, L]
    2) Conv1d(C_in -> 64, k=3, pad=1) + ReLU
    3) Conv1d(64   -> 128, k=3, pad=1) + ReLU
    4) GlobalAveragePool over L -> [B, 128]
    5) MLP: 128 -> 128 -> num_classes

Usage example (in your training script):
    from cnn_progress_net import CNN1DProgressNet

    model = CNN1DProgressNet(in_channels=10, num_classes=10).to(device)
    logits = model(x)  # x: [B, L, C_in]
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

class SensorBackbone1D(nn.Module):
    """
    传感器特征提取 backbone：seq [B, L, C] -> z_s [B, D_s]
    """
    def __init__(self, in_channels: int, feature_dim: int = 128):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, feature_dim, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):  # x: [B, L, C]
        x = x.transpose(1, 2)           # -> [B, C, L]
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool(x).squeeze(-1)    # -> [B, feature_dim]
        return x



class CNN1DProgressNet(nn.Module):
    """
    Simple 1D CNN for sequence progress classification.

    Parameters
    ----------
    in_channels : int
        Input channel dimension C_in, e.g., 10 (IMU+MAG selected channels).
    num_classes : int
        Number of progress classes K.
    hidden_channels1 : int, optional
        Number of channels in the first Conv1d layer (default: 64).
    hidden_channels2 : int, optional
        Number of channels in the second Conv1d layer (default: 128).
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        hidden_channels1: int = 64,
        hidden_channels2: int = 128,
    ) -> None:
        super().__init__()

        # Conv1d: C_in -> 64
        self.conv1 = nn.Conv1d(
            in_channels=in_channels,
            out_channels=hidden_channels1,
            kernel_size=3,
            padding=1,
        )

        # Conv1d: 64 -> 128
        self.conv2 = nn.Conv1d(
            in_channels=hidden_channels1,
            out_channels=hidden_channels2,
            kernel_size=3,
            padding=1,
        )

        # 全局平均池化，在时间维 L 上做平均:
        #   Input:  [B, 128, L]
        #   Output: [B, 128, 1] -> squeeze -> [B, 128]
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # MLP 头：128 -> 128 -> num_classes
        self.mlp = nn.Sequential(
            nn.Linear(hidden_channels2, hidden_channels2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels2, num_classes),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        # 简单的 Xavier 初始化
        for m in self.modules():
            if isinstance(m, nn.Conv1d) or isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Shape: [B, L, C_in]

        Returns
        -------
        logits : torch.Tensor
            Shape: [B, num_classes]
        """
        # [B, L, C] -> [B, C, L]
        # x = x.permute(0, 2, 1).contiguous()
        x = x.transpose(1, 2).contiguous()   # [B, 16, L]
        x = F.relu(self.conv1(x))  # [B, 64, L]
        x = F.relu(self.conv2(x))  # [B, 128, L]

        # Global Average Pooling over time dimension L
        x = self.global_pool(x)    # [B, 128, 1]
        x = x.squeeze(-1)          # [B, 128]

        # MLP head
        logits = self.mlp(x)       # [B, num_classes]
        return logits


# 可选：简单自测
if __name__ == "__main__":
    # 假设 B=4, L=10, C=10, K=10
    B, L, C_in, K = 4, 10, 10, 10
    model = CNN1DProgressNet(in_channels=C_in, num_classes=K)

    dummy_x = torch.randn(B, L, C_in)  # [4, 10, 10]
    logits = model(dummy_x)
    print("logits.shape =", logits.shape)  # 预期: [4, 10]
