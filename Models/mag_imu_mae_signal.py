#!/usr/bin/env python
# -*- coding: utf-8 -*-

import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# Patchify + Linear Embed
# -------------------------
class MagImuPatchTokenizer(nn.Module):
    """
    将 [B, L, C] 的时序信号切成 patch，并输出：
      - patch_raw:  [B, N, P]  (P = patch_size * C)  —— 这就是 signal-level MAE 的重建目标
      - tokens:     [B, N, D]  (D = token_dim)
    """
    def __init__(self, patch_size: int, stride: int, in_channels: int, token_dim: int):
        super().__init__()
        self.patch_size = int(patch_size)
        self.stride = int(stride)
        self.in_channels = int(in_channels)
        self.token_dim = int(token_dim)

        self.proj = nn.Linear(self.patch_size * self.in_channels, self.token_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: [B, L, C]
        return:
          patch_raw: [B, N, P]
          tokens:    [B, N, D]
        """
        assert x.dim() == 3, f"expect [B,L,C], got {tuple(x.shape)}"
        B, L, C = x.shape
        assert C == self.in_channels, f"in_channels mismatch: got {C}, expect {self.in_channels}"
        assert L >= self.patch_size, f"sequence length L={L} < patch_size={self.patch_size}"

        # unfold along time dimension
        # x_unf: [B, N, patch_size, C]
        x_unf = x.unfold(dimension=1, size=self.patch_size, step=self.stride)
        # [B, N, patch_size, C] -> [B, N, P]
        patch_raw = x_unf.contiguous().view(B, x_unf.size(1), self.patch_size * C)

        tokens = self.proj(patch_raw)  # [B, N, D]
        return patch_raw, tokens


# -------------------------
# Signal-level MAE
# -------------------------
@dataclass
class MAEOutput:
    loss: torch.Tensor
    pred_patch: torch.Tensor      # [B, N, P] predicted signal patches
    patch_raw: torch.Tensor       # [B, N, P] ground-truth signal patches
    mask: torch.Tensor            # [B, N] True=masked
    ids_restore: torch.Tensor     # [B, N]
    ids_keep: torch.Tensor        # [B, N_keep]


class MagImuSignalMAE(nn.Module):
    """
    标准 MAE 风格（但用于 1D 时间序列）：
    - 先把信号 patchify -> patch_raw (P维) -> token (D维)
    - 随机 mask 一部分 token，仅把可见 token 送入 encoder
    - decoder 在全 token 序列上重建，最后输出 pred_patch (P维)
    - loss 只计算 masked patch 的 signal-level MSE
    """
    def __init__(
        self,
        patch_size: int,
        stride: int,
        in_channels: int,     # C=3+13=16
        token_dim: int = 128,
        encoder_dim: int = 256,
        decoder_dim: int = 256,
        encoder_layers: int = 4,
        decoder_layers: int = 2,
        num_heads: int = 4,
        mask_ratio: float = 0.75,
        max_tokens: int = 512,   # positional embedding长度上限
    ):
        super().__init__()
        self.mask_ratio = float(mask_ratio)

        self.tokenizer = MagImuPatchTokenizer(
            patch_size=patch_size,
            stride=stride,
            in_channels=in_channels,
            token_dim=token_dim,
        )

        # 位置编码（可学习）
        self.pos_embed = nn.Parameter(torch.zeros(1, max_tokens, token_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # encoder
        enc_layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=num_heads,
            dim_feedforward=encoder_dim,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=encoder_layers)

        # decoder embedding + mask token
        self.dec_embed = nn.Linear(token_dim, token_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, token_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        dec_layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=num_heads,
            dim_feedforward=decoder_dim,
            batch_first=True
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=decoder_layers)

        # 关键：输出是 signal patch（P维），不是 token
        self.patch_dim = patch_size * in_channels
        self.pred_head = nn.Linear(token_dim, self.patch_dim)

    def _random_masking(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: [B, N, D]
        return:
          x_keep: [B, N_keep, D]
          mask: [B, N] True=masked
          ids_restore: [B, N]
          ids_keep: [B, N_keep]
        """
        B, N, D = x.shape
        len_keep = max(1, int(N * (1 - self.mask_ratio)))

        noise = torch.rand(B, N, device=x.device)  # [0,1]
        ids_shuffle = torch.argsort(noise, dim=1)  # [B,N]
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :len_keep]  # [B, N_keep]
        x_keep = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))

        # mask: 0 keep, 1 remove
        mask = torch.ones(B, N, device=x.device, dtype=torch.bool)
        mask.scatter_(1, ids_keep, False)  # keep -> False, masked -> True
        return x_keep, mask, ids_restore, ids_keep

    def forward(self, seq: torch.Tensor) -> MAEOutput:
        """
        seq: [B, L, C]  (C=16: 3mag+13imu)
        """
        patch_raw, tokens = self.tokenizer(seq)  # patch_raw: [B,N,P], tokens:[B,N,D]
        B, N, D = tokens.shape

        if N > self.pos_embed.size(1):
            raise RuntimeError(f"N_tokens={N} > max_tokens={self.pos_embed.size(1)}. Increase max_tokens.")

        # add pos
        tokens = tokens + self.pos_embed[:, :N, :]

        # mask
        x_keep, mask, ids_restore, ids_keep = self._random_masking(tokens)

        # encoder only sees visible tokens
        z = self.encoder(x_keep)  # [B, N_keep, D]

        # decoder: re-insert mask tokens to full length
        dec_tokens = self.dec_embed(z)

        # prepare full token sequence
        len_keep = dec_tokens.size(1)
        mask_tokens = self.mask_token.expand(B, N - len_keep, D)

        # concat keep + mask, then unshuffle back to original order
        x_ = torch.cat([dec_tokens, mask_tokens], dim=1)  # [B, N, D] (shuffled order)
        x_full = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, D))  # [B,N,D]

        # add pos again (common MAE practice)
        x_full = x_full + self.pos_embed[:, :N, :]

        # decode and predict patches
        h = self.decoder(x_full)             # [B,N,D]
        pred_patch = self.pred_head(h)       # [B,N,P]

        # loss only on masked patches (signal-level)
        # mask: True=masked
        if mask.any():
            loss = F.mse_loss(pred_patch[mask], patch_raw[mask])
        else:
            loss = F.mse_loss(pred_patch, patch_raw)

        return MAEOutput(
            loss=loss,
            pred_patch=pred_patch,
            patch_raw=patch_raw,
            mask=mask,
            ids_restore=ids_restore,
            ids_keep=ids_keep,
        )
