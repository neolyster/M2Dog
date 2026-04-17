#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
磁场 + 惯导 简易 Token 化模块

功能：
- 输入一段时间序列的磁场和惯导数据：
    mag: [T, 3]   (Bx, By, Bz)
    imu: [T, 13]  (惯导 13 维)
- 使用滑动窗口切成 patch，每个 patch 通过 MLP 映射成 token 向量。
- 返回：
    tokens: [N_tokens, D]   token 序列
    centers: [N_tokens]     每个 token 的“中心帧索引”（方便和真值 x,y 对齐）

用法示例（单段数据）：
    from mag_imu_tokenizer import MagImuTokenizer

    tokenizer = MagImuTokenizer(
        window_size=10,
        stride=1,
        token_dim=128,
    )

    mag = torch.randn(500, 3)      # 假设 500 帧磁场
    imu = torch.randn(500, 13)     # 假设 500 帧惯导

    tokens, centers = tokenizer(mag, imu)
    # tokens: [N_tokens, 128]
    # centers: [N_tokens]
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MagImuTokenizer(nn.Module):
    """
    简易的磁场+惯导 Tokenizer：

    - 先在时间维度上做滑动窗口：
        对每个窗口 [t-L+1, ..., t]，拼接磁场和惯导特征：
            window_feat: [L, (3+13)] -> flatten -> [L*(3+13)]
    - 再通过一个小 MLP -> token 向量 [D]

    支持两种输入形式：
    1) 单序列：
        mag: [T, 3]
        imu: [T, 13]
       输出：
        tokens: [N_tokens, D]
        centers: [N_tokens]

    2) 批量：
        mag: [B, T, 3]
        imu: [B, T, 13]
       输出：
        tokens: [B, N_tokens, D]
        centers: [N_tokens]  (同一批共享中心索引)

    参数：
        window_size: 滑窗长度 L
        stride:      滑窗步长
        token_dim:   token 维度 D
    """

    def __init__(
        self,
        window_size: int = 10,
        stride: int = 1,
        token_dim: int = 128,
        mag_dim: int = 3,
        imu_dim: int = 13,
    ):
        super().__init__()
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.mag_dim = int(mag_dim)
        self.imu_dim = int(imu_dim)
        self.in_dim = (mag_dim + imu_dim) * self.window_size
        self.token_dim = int(token_dim)

        # 一个非常小的 MLP，当做 patch embedding
        self.mlp = nn.Sequential(
            nn.Linear(self.in_dim, 2 * token_dim),
            nn.ReLU(inplace=True),
            nn.Linear(2 * token_dim, token_dim),
        )

    def _build_windows_1d(
        self,
        mag: torch.Tensor,
        imu: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        单序列版本：mag:[T,3], imu:[T,13]

        返回：
            windows: [N_windows, L, C]  (C=mag_dim+imu_dim)
            centers: [N_windows]        窗口中心索引
        """
        assert mag.dim() == 2 and imu.dim() == 2, "Expect mag, imu shape [T, C]"
        T = mag.size(0)
        assert imu.size(0) == T, "mag 和 imu 时间长度 T 必须一致"

        L = self.window_size
        S = self.stride
        C = self.mag_dim + self.imu_dim

        if T < L:
            raise RuntimeError(
                f"序列长度 T={T} 小于 window_size={L}，无法构建窗口。"
            )

        feats = torch.cat([mag, imu], dim=-1)  # [T, C]

        windows = []
        centers = []

        # 这里的中心定义为 end-1，即窗口最后一帧的时间索引
        # 也可以改成 (start+end)//2 中位数，看你后面怎么对齐真值。
        for end in range(L, T + 1, S):
            start = end - L
            win = feats[start:end, :]  # [L, C]
            windows.append(win.unsqueeze(0))
            centers.append(end - 1)

        windows = torch.cat(windows, dim=0)  # [N_windows, L, C]
        centers = torch.tensor(centers, dtype=torch.long, device=mag.device)
        return windows, centers

    def _build_windows_batched(
        self,
        mag: torch.Tensor,
        imu: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        批量版本：mag:[B,T,3], imu:[B,T,13]

        返回：
            windows: [B, N_windows, L, C]
            centers: [N_windows]     (共享)
        """
        assert mag.dim() == 3 and imu.dim() == 3, "Expect mag, imu shape [B, T, C]"
        B, T, _ = mag.shape
        assert imu.size(0) == B and imu.size(1) == T, "mag, imu 的 B,T 必须一致"

        L = self.window_size
        S = self.stride
        C = self.mag_dim + self.imu_dim

        if T < L:
            raise RuntimeError(
                f"序列长度 T={T} 小于 window_size={L}，无法构建窗口。"
            )

        feats = torch.cat([mag, imu], dim=-1)  # [B, T, C]

        windows = []
        centers = []

        for end in range(L, T + 1, S):
            start = end - L
            win = feats[:, start:end, :]  # [B, L, C]
            windows.append(win.unsqueeze(1))  # [B, 1, L, C]
            centers.append(end - 1)

        windows = torch.cat(windows, dim=1)  # [B, N_windows, L, C]
        centers = torch.tensor(centers, dtype=torch.long, device=mag.device)
        return windows, centers

    def forward(
        self,
        mag: torch.Tensor,
        imu: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向：
            输入：
                - 单序列：mag:[T,3], imu:[T,13]
                - 批量：  mag:[B,T,3], imu:[B,T,13]

            输出：
                - 单序列：
                    tokens:  [N_tokens, D]
                    centers: [N_tokens]
                - 批量：
                    tokens:  [B, N_tokens, D]
                    centers: [N_tokens]
        """
        if mag.dim() == 2:
            # 单序列
            windows, centers = self._build_windows_1d(mag, imu)  # [N, L, C]
            N, L, C = windows.shape
            # flatten patch: [N, L*C]
            x = windows.reshape(N, L * C)
            tokens = self.mlp(x)  # [N, D]
            return tokens, centers

        elif mag.dim() == 3:
            # 批量
            windows, centers = self._build_windows_batched(mag, imu)  # [B, N, L, C]
            B, N, L, C = windows.shape
            x = windows.reshape(B * N, L * C)  # [B*N, L*C]
            tokens = self.mlp(x)               # [B*N, D]
            tokens = tokens.view(B, N, self.token_dim)
            return tokens, centers

        else:
            raise ValueError("mag 维度必须是 2 或 3。")
            

class TokenXYRegressor(nn.Module):
    """
    输入：token 向量 [B, D]
    输出：预测的 (x, y) [B, 2]
    """
    def __init__(self, token_dim: int = 128, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(token_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, token_vec: torch.Tensor) -> torch.Tensor:
        return self.net(token_vec)
    

# ===================== 简单自测 =====================

if __name__ == "__main__":
    # 单序列测试
    T = 50
    mag = torch.randn(T, 3)
    imu = torch.randn(T, 13)

    tokenizer = MagImuTokenizer(window_size=10, stride=5, token_dim=128)
    tokens, centers = tokenizer(mag, imu)

    print("[Single] tokens.shape:", tokens.shape)   # [N_tokens, 128]
    print("[Single] centers:", centers)

    # 批量测试
    B = 4
    T = 60
    mag_b = torch.randn(B, T, 3)
    imu_b = torch.randn(B, T, 13)

    tokens_b, centers_b = tokenizer(mag_b, imu_b)
    print("[Batch] tokens_b.shape:", tokens_b.shape)  # [B, N_tokens, 128]
    print("[Batch] centers_b:", centers_b)
