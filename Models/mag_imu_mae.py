import torch
import torch.nn as nn
import torch.nn.functional as F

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

class MagImuMAE(nn.Module):
    """
    简易 MAE：
    输入：tokens [N, D]
    输出：reconstructed tokens [N, D]
    """

    def __init__(self, token_dim=128, encoder_dim=256, n_layers=4, mask_ratio=0.75):
        super().__init__()
        self.token_dim = token_dim
        self.mask_ratio = mask_ratio

        # Encoder: Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=4,
            dim_feedforward=encoder_dim,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Decoder: MLP 重建
        self.decoder = nn.Sequential(
            nn.Linear(token_dim, encoder_dim),
            nn.ReLU(inplace=True),
            nn.Linear(encoder_dim, token_dim)
        )

    def random_mask(self, tokens):
        N, D = tokens.shape
        num_mask = int(N * self.mask_ratio)

        # 随机 mask 掉一部分 token
        perm = torch.randperm(N)
        mask_idx = perm[:num_mask]
        keep_idx = perm[num_mask:]

        masked_tokens = tokens[keep_idx]
        return masked_tokens, keep_idx, mask_idx

    def forward(self, tokens):
        # tokens: [N, D]
        masked_tokens, keep_idx, mask_idx = self.random_mask(tokens)

        # 只对未 mask 的 token 做 encoder
        encoded = self.encoder(masked_tokens.unsqueeze(0))[0]  # [K, D]

        # decoder 重建
        reconstructed = self.decoder(encoded)  # [K, D]

        return reconstructed, keep_idx, mask_idx
import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MagImuMAE_transformer(nn.Module):
    """
    标准 MAE 风格 + 1D 位置编码 + Transformer 的磁惯序列 MAE。

    输入:
      tokens: [N, D]  —— 单条序列的 token

    输出:
      recon_all: [N, D]  —— 对齐原始顺序的重建
      keep_idx: [K]
      mask_idx: [M]
    """

    def __init__(
        self,
        token_dim: int = 128,
        encoder_dim: int = 256,
        decoder_dim: int = 256,
        encoder_layers: int = 4,
        decoder_layers: int = 2,
        mask_ratio: float = 0.75,
        num_heads: int = 4,
    ):
        super().__init__()
        self.token_dim = int(token_dim)
        self.encoder_dim = int(encoder_dim)
        self.decoder_dim = int(decoder_dim)
        self.mask_ratio = float(mask_ratio)
        self.num_heads = int(num_heads)

        # ---------- Encoder: 只处理可见 token ----------
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.token_dim,
            nhead=self.num_heads,
            dim_feedforward=self.encoder_dim,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=encoder_layers)

        # encoder 输出映射到 decoder 维度
        self.enc_to_dec = nn.Linear(self.token_dim, self.decoder_dim)

        # mask 位置的 token 向量（decoder 输入用）
        self.mask_token = nn.Parameter(torch.zeros(1, self.decoder_dim))

        # ---------- Decoder: 处理完整长度 N 的序列 ----------
        dec_layer = nn.TransformerEncoderLayer(
            d_model=self.decoder_dim,
            nhead=self.num_heads,
            dim_feedforward=self.decoder_dim * 2,
            batch_first=True,
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=decoder_layers)

        # decoder 输出映射回 token_dim
        self.dec_out = nn.Linear(self.decoder_dim, self.token_dim)

    # ======= 1D sin-cos 位置编码 =======
    @staticmethod
    def _build_1d_sincos_position_embedding(
        length: int, dim: int, device
    ) -> torch.Tensor:
        """
        生成 [length, dim] 的 1D 正余弦位置编码。
        """
        assert dim % 2 == 0, "position embedding 的 dim 必须是偶数"
        position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)  # [L,1]
        div_term = torch.exp(
            torch.arange(0, dim, 2, device=device, dtype=torch.float32)
            * (-math.log(10000.0) / dim)
        )  # [dim/2]
        pe = torch.zeros(length, dim, device=device, dtype=torch.float32)  # [L,dim]
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe  # [L,dim]

    # ======= 随机 mask 策略 =======
    def _random_mask(self, N: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        随机生成 keep_idx 和 mask_idx。

        保证:
          - 至少 1 个 keep
          - 至少 1 个 mask
        """
        if N <= 1:
            idx = torch.arange(N, device=device)
            return idx, torch.empty(0, dtype=torch.long, device=device)

        num_mask = int(round(self.mask_ratio * N))
        num_mask = max(1, min(N - 1, num_mask))  # 限制在 [1, N-1]

        perm = torch.randperm(N, device=device)
        mask_idx = perm[:num_mask]
        keep_idx = perm[num_mask:]
        return keep_idx, mask_idx

    # ======= 前向传播 =======
    def forward(self, tokens: torch.Tensor):
        """
        tokens: [N, D]

        返回:
          recon_all: [N, D]  —— 对齐原始顺序的重建
          keep_idx:  [K]
          mask_idx:  [M]
        """
        assert tokens.ndim == 2, "MagImuMAE 当前假设输入为单条序列 [N,D]"
        N, D = tokens.shape
        device = tokens.device

        if N == 0:
            raise ValueError("空序列 N=0，无法进行 MAE")

        # 1) 随机生成 mask
        keep_idx, mask_idx = self._random_mask(N, device=device)

        # 2) Encoder: 只编码可见 token + 1D 位置编码
        #    这里的位置编码是按 token 序号 [0..N-1] 来的
        pos_enc = self._build_1d_sincos_position_embedding(
            length=N, dim=self.token_dim, device=device
        )  # [N, D]
        visible_tokens = tokens[keep_idx] + pos_enc[keep_idx]  # [K,D]

        enc_out = self.encoder(visible_tokens.unsqueeze(0))[0]  # [K,D]

        # 3) 准备 decoder 输入：完整长度 N 的序列
        #    - keep 位置用 enc_out 映射后的特征
        #    - mask 位置用同一个 mask_token
        dec_tokens = torch.zeros(N, self.decoder_dim, device=device)
        K = keep_idx.numel()
        if K > 0:
            dec_tokens[keep_idx] = self.enc_to_dec(enc_out)  # [K,decoder_dim]

        M = mask_idx.numel()
        if M > 0:
            dec_tokens[mask_idx] = self.mask_token.expand(M, -1)  # [M,decoder_dim]

        # 4) Decoder 也加 1D 位置编码（decoder 维度）
        dec_pos = self._build_1d_sincos_position_embedding(
            length=N, dim=self.decoder_dim, device=device
        )  # [N,decoder_dim]
        dec_tokens = dec_tokens + dec_pos  # [N,decoder_dim]

        # 5) Transformer Decoder: 处理完整序列
        dec_out = self.decoder(dec_tokens.unsqueeze(0))[0]  # [N,decoder_dim]

        # 6) 映射回 token_dim，得到对齐原始顺序的重建
        recon_all = self.dec_out(dec_out)  # [N, token_dim]

        return recon_all, keep_idx, mask_idx


def mae_loss_on_masked(
    recon_all: torch.Tensor,
    tokens: torch.Tensor,
    mask_idx: torch.Tensor,
) -> torch.Tensor:
    """
    标准 MAE 风格损失:
      只在 mask_idx 对应的 token 上计算 MSE。

    recon_all: [N,D] MAE 重建结果
    tokens:    [N,D] 原始 token
    mask_idx:  [M]
    """
    if mask_idx.numel() == 0:
        # 极端情况：没有 mask，则退化为全序列 MSE
        return F.mse_loss(recon_all, tokens)
    target = tokens[mask_idx]
    pred = recon_all[mask_idx]
    return F.mse_loss(pred, target)
