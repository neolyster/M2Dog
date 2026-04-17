import torch
import torch.nn as nn
import timm
from typing import Optional, Tuple
from Models.swin_baseline import SwinXYRegressor


class MagIMUWindowCNN(nn.Module):
    """
    seq: [B, L, C]  -> 1D CNN over time -> mag_vec: [B, D]
    其中 C=16 (你常用: 13 IMU + 3 MAG)
    """
    def __init__(
        self,
        in_channels: int = 16,
        out_dim: int = 256,
        dropout: float = 0.1,
        use_bn: bool = True,
    ):
        super().__init__()
        Norm = nn.BatchNorm1d if use_bn else lambda c: nn.GroupNorm(8, c)

        # 输入到 Conv1d 需要 [B, C, L]
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            Norm(64),
            nn.GELU(),

            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2, bias=False),
            Norm(128),
            nn.GELU(),

            nn.Conv1d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            Norm(256),
            nn.GELU(),

            nn.Dropout(dropout),

            # 全局池化把时间维压成 1
            nn.AdaptiveAvgPool1d(1),  # -> [B, 256, 1]
        )
        self.proj = nn.Linear(256, out_dim)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        """
        seq: [B,L,C]
        return: [B,out_dim]
        """
        x = seq.transpose(1, 2).contiguous()  # [B,C,L]
        h = self.net(x).squeeze(-1)           # [B,256]
        v = self.proj(h)                      # [B,D]
        return v


class ResidualGatedFusionXY_CNNMag(nn.Module):
    """
    图像 backbone（Swin 预训练）+ 磁惯窗口 1D CNN 编码
    融合：pred = pred_img + gate * delta

    mag_mode:
      - "full": 用真实磁惯
      - "drop": 不用磁惯（直接输出 pred_img，等价纯图像）
      - "zero": mag_vec=0（诊断 gate/delta 是否依赖磁惯）
    """
    def __init__(
        self,
        img_model_name: str = "swinv2_base_window16_256.ms_in1k",
        img_pretrained: bool = True,
        freeze_img_backbone: bool = True,

        mag_in_channels: int = 16,
        mag_feat_dim: int = 256,
        mag_dropout: float = 0.1,

        hidden: int = 256,
        out_dim: int = 2,
        gate_init_bias: float = -2.0,   # sigmoid(-2)≈0.119，默认保守，避免拖累图像
        img_dropout_p: float = 0.0,     # 如果你想“逼磁惯起作用”，可设 0.1~0.3
        img_reg_ckpt: Optional[str] = None,    # 你的 Swin+MLP 训练好权重（强烈建议加载）
    ):
        super().__init__()
        
        # -------- image backbone -> global vector --------
        self.img_backbone = timm.create_model(
            img_model_name, pretrained=img_pretrained, num_classes=0, global_pool="avg"
        )
        img_dim = getattr(self.img_backbone, "num_features", None)
        if img_dim is None:
            raise RuntimeError("timm backbone has no num_features; please check model name.")
        self.img_dim = int(img_dim)

        if freeze_img_backbone:
            for p in self.img_backbone.parameters():
                p.requires_grad = False

        # 纯图像 baseline head（保底）
        self.img_head = nn.Sequential(
            nn.Linear(self.img_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

        # -------- mag/imu window -> CNN -> vector --------
        self.mag_enc = MagIMUWindowCNN(
            in_channels=mag_in_channels,
            out_dim=mag_feat_dim,
            dropout=mag_dropout,
            use_bn=True,
        )

        fused_dim = self.img_dim + mag_feat_dim

        # delta: 学 “磁惯如何修正图像结果”
        self.delta_head = nn.Sequential(
            nn.Linear(fused_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

        # gate: 学 “是否该相信磁惯修正”（逐样本、逐维度 x/y）
        self.gate_head = nn.Sequential(
            nn.Linear(fused_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )
        nn.init.constant_(self.gate_head[-1].bias, gate_init_bias)

        self.img_dropout_p = float(img_dropout_p)
        self.mag_feat_dim = int(mag_feat_dim)

    def forward(
        self,
        img: torch.Tensor,
        seq: torch.Tensor,
        mag_mode: str = "full",
        return_debug: bool = False,
    ):
        """
        img: [B,3,H,W]
        seq: [B,L,C]  (你的窗口数据)
        """
        # ---- image vec & baseline pred
        img_vec = self.img_backbone(img)          # [B,Di]
        if self.training and self.img_dropout_p > 0:
            if torch.rand(1, device=img_vec.device).item() < self.img_dropout_p:
                img_vec = torch.zeros_like(img_vec)

        pred_img = self.img_head(img_vec)         # [B,2]

        if mag_mode == "drop":
            return (pred_img, pred_img, None, None) if return_debug else pred_img

        # ---- mag vec
        if mag_mode == "zero":
            mag_vec = torch.zeros(img_vec.size(0), self.mag_feat_dim, device=img_vec.device)
        else:
            mag_vec = self.mag_enc(seq)           # [B,Dm]

        fused = torch.cat([img_vec, mag_vec], dim=-1)   # [B,Di+Dm]
        delta = self.delta_head(fused)                  # [B,2]
        gate = torch.sigmoid(self.gate_head(fused))     # [B,2]

        pred = pred_img + gate * delta

        if return_debug:
            return pred, pred_img, gate, delta
        return pred
