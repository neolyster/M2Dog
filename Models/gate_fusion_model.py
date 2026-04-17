# -*- coding: utf-8 -*-
from __future__ import annotations

import os
from typing import Optional, Any, Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from Models.swin_baseline import SwinXYRegressor
from Models.mag_imu_mae_signal import MagImuSignalMAE


# -------------------------
# ckpt helpers
# -------------------------
def _unwrap_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    """
    兼容常见保存格式:
      - {"mae_state_dict": ...}
      - {"model_state_dict": ...}
      - {"state_dict": ...}
      - 直接是 state_dict
    """
    if isinstance(ckpt, dict):
        for k in ["mae_state_dict", "model_state_dict", "state_dict", "net", "model"]:
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k]
        if all(torch.is_tensor(v) for v in ckpt.values()):
            return ckpt
    raise RuntimeError(f"Unrecognized ckpt format: {type(ckpt)}")


def _strip_module(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if any(k.startswith("module.") for k in sd.keys()):
        return {k[len("module."):]: v for k, v in sd.items()}
    return sd


def load_ckpt(module: nn.Module, ckpt_path: str, strict: bool = True) -> Tuple[int, int]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = _strip_module(_unwrap_state_dict(ckpt))
    missing, unexpected = module.load_state_dict(sd, strict=strict)
    return len(missing), len(unexpected)


# -------------------------
# MLP blocks
# -------------------------
class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, drop: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# -------------------------
# Residual + Gate (NO Transformer)
# -------------------------
class ResidualGatedFusionXY_NoTransformer(nn.Module):
    """
    你要的“轻量门控残差融合”：
      pred = pred_img + sigmoid(gate) * delta

    - pred_img: 直接走 Swin+MLP baseline（保证不会比图像差）
    - img_feat: 使用 img_reg.backbone 的全局特征（你指定）
    - mag_vec : 使用你自训练 MAE encoder 的 tokens mean pooling
    - gate/delta: 小 MLP 输出（默认 per-axis gate: [B,2]）
    """
    def __init__(
        self,
        # image regressor
        img_model_name: str = "swinv2_base_window16_256.ms_in1k",
        img_pretrained: bool = True,
        img_head_hidden: int = 256,
        img_drop: float = 0.0,
        img_feat_l2norm: bool = False,

        # mag MAE (必须与你预训练 MAE 一致)
        token_dim: int = 128,           # MAE tokenizer 输出 token 的 D
        mag_patch_size: int = 10,
        mag_stride: int = 5,
        mag_in_channels: int = 16,
        mag_encoder_dim: int = 256,
        mag_decoder_dim: int = 256,
        mag_encoder_layers: int = 4,
        mag_decoder_layers: int = 2,
        mag_num_heads: int = 4,
        mag_mask_ratio: float = 0.75,
        mag_max_tokens: int = 512,

        # fusion mlp
        fusion_dim: int = 256,          # 将 img_feat / mag_vec 都投到同一维度
        fusion_hidden: int = 256,
        fusion_drop: float = 0.0,

        # ckpt
        img_reg_ckpt: Optional[str] = None,    # 你的 Swin+MLP 训练好权重（强烈建议加载）
        mag_mae_ckpt: Optional[str] = None,    # 你的 MAE 预训练权重

        # freeze
        freeze_img_backbone: bool = True,      # 推荐：先冻结图像 backbone，避免破坏 baseline
        freeze_img_head: bool = True,          # 推荐：先冻结 baseline head
        freeze_mag_mae: bool = True,           # 推荐：MAE 只提供 mag_vec
        gate_init_bias: float = -2.0,          # sigmoid(-2)≈0.12，初始几乎等于 pred_img
    ):
        super().__init__()

        # ---- image baseline regressor
        self.img_reg = SwinXYRegressor(
            model_name=img_model_name,
            pretrained=img_pretrained,
            head_hidden=img_head_hidden,
            drop=img_drop,
            feat_l2norm=img_feat_l2norm,
        )
        if img_reg_ckpt is not None and os.path.isfile(img_reg_ckpt):
            m, u = load_ckpt(self.img_reg, img_reg_ckpt, strict=True)
            # print(f"[img_reg ckpt] missing={m} unexpected={u}")

        if freeze_img_backbone:
            self.img_reg.freeze_backbone(True)
        if freeze_img_head:
            for p in self.img_reg.head.parameters():
                p.requires_grad = False

        # 获取图像 backbone 输出维度
        # timm 模型一般提供 num_features；如果没有，用一次 dummy forward 推断也行
        if hasattr(self.img_reg.backbone, "num_features"):
            img_feat_dim = int(self.img_reg.backbone.num_features)
        else:
            img_feat_dim = None  # lazy infer

        self._img_feat_dim = img_feat_dim

        # ---- mag MAE
        self.mag_mae = MagImuSignalMAE(
            patch_size=mag_patch_size,
            stride=mag_stride,
            in_channels=mag_in_channels,
            token_dim=token_dim,
            encoder_dim=mag_encoder_dim,
            decoder_dim=mag_decoder_dim,
            encoder_layers=mag_encoder_layers,
            decoder_layers=mag_decoder_layers,
            num_heads=mag_num_heads,
            mask_ratio=mag_mask_ratio,
            max_tokens=mag_max_tokens,
        )
        if mag_mae_ckpt is not None and os.path.isfile(mag_mae_ckpt):
            # MAE ckpt 往往 strict=False 更稳
            m, u = load_ckpt(self.mag_mae, mag_mae_ckpt, strict=False)
            # print(f"[mag_mae ckpt] missing={m} unexpected={u}")

        if freeze_mag_mae:
            for p in self.mag_mae.parameters():
                p.requires_grad = False

        self.token_dim = int(token_dim)
        self.fusion_dim = int(fusion_dim)

        # ---- projectors (img_feat -> fusion_dim, mag_vec -> fusion_dim)
        # img_feat_dim 可能未知，延迟到第一次 forward 再构建
        self.img_proj = None  # type: ignore
        self.mag_proj = nn.Sequential(
            nn.LayerNorm(self.token_dim),
            nn.Linear(self.token_dim, self.fusion_dim),
            nn.GELU(),
            nn.Dropout(fusion_drop),
        )

        # ---- fusion heads
        in_dim = 2 * self.fusion_dim
        self.delta_head = MLP(in_dim, fusion_hidden, 2, drop=fusion_drop)  # [B,2]
        self.gate_head  = MLP(in_dim, fusion_hidden, 2, drop=fusion_drop)  # [B,2]

        # gate bias init：让初始更靠近 pred_img
        with torch.no_grad():
            # gate_head.net[-1] 是最后 Linear
            last = self.gate_head.net[-1]
            if isinstance(last, nn.Linear):
                nn.init.constant_(last.bias, float(gate_init_bias))

    def _build_img_proj_if_needed(self, img_feat: torch.Tensor, drop: float = 0.0):
        if self.img_proj is not None:
            return
        img_feat_dim = int(img_feat.size(-1))
        self._img_feat_dim = img_feat_dim
        self.img_proj = nn.Sequential(
            nn.LayerNorm(img_feat_dim),
            nn.Linear(img_feat_dim, self.fusion_dim),
            nn.GELU(),
            nn.Dropout(drop),
        ).to(img_feat.device)

    @torch.no_grad()
    def _encode_mag_tokens_nograd(self, seq: torch.Tensor) -> torch.Tensor:
        """
        输出 [B, N, D] 的 token（encoder 后），不带随机 mask。
        依赖 MAE 实现：tokenizer + pos_embed + encoder
        """
        patch_raw, tok = self.mag_mae.tokenizer(seq)  # tok: [B,N,D]
        N = tok.size(1)
        tok = tok + self.mag_mae.pos_embed[:, :N, :]
        tok = self.mag_mae.encoder(tok)
        return tok

    def _encode_mag_vec(self, seq: torch.Tensor) -> torch.Tensor:
        """
        mag_vec: [B, D]，由 encoder tokens mean pooling 得到
        """
        if any(p.requires_grad for p in self.mag_mae.parameters()):
            patch_raw, tok = self.mag_mae.tokenizer(seq)
            N = tok.size(1)
            tok = tok + self.mag_mae.pos_embed[:, :N, :]
            tok = self.mag_mae.encoder(tok)
        else:
            with torch.no_grad():
                tok = self._encode_mag_tokens_nograd(seq)

        mag_vec = tok.mean(dim=1)  # [B,D]
        return mag_vec

    def forward(
        self,
        img: torch.Tensor,
        seq: torch.Tensor,
        return_mag_mae_loss: bool = False,
        mag_mode: str = "full",   # "full" | "drop" | "zero"
        return_debug: bool = False,
    ):
        # ---- A) baseline image prediction
        pred_img = self.img_reg(img)  # [B,2]

        # ---- B) image global feature (backbone output)
        img_feat = self.img_reg.backbone(img)  # [B,C]
        if getattr(self.img_reg, "feat_l2norm", False):
            img_feat = F.normalize(img_feat, dim=-1)

        # lazy build img_proj
        self._build_img_proj_if_needed(img_feat, drop=0.0)
        img_vec = self.img_proj(img_feat)  # [B,fusion_dim]

        # ---- C) mag vector
        if mag_mode == "drop":
            mag_vec = torch.zeros((img.size(0), self.token_dim), device=img.device, dtype=img.dtype)
        else:
            mag_vec = self._encode_mag_vec(seq)  # [B,token_dim]
            if mag_mode == "zero":
                mag_vec = torch.zeros_like(mag_vec)

        mag_vec = self.mag_proj(mag_vec)  # [B,fusion_dim]

        # ---- D) gate + delta
        fused = torch.cat([img_vec, mag_vec], dim=-1)  # [B,2*fusion_dim]
        delta = self.delta_head(fused)                 # [B,2]
        gate  = torch.sigmoid(self.gate_head(fused))   # [B,2] in [0,1]

        pred = pred_img + gate * delta

        if not return_mag_mae_loss and not return_debug:
            return pred

        out = [pred]
        if return_debug:
            out += [pred_img, gate, delta, img_vec, mag_vec]
            

        if return_mag_mae_loss:
            # 如需 MAE reconstruction loss（通常训练阶段才用）
            mae_out = self.mag_mae(seq)
            out += [mae_out.loss]
        # print("gate mean:", gate.mean(0), "gate std:", gate.std(0))
        # print("delta mean abs:", delta.abs().mean(0))
        # print("gate*delta abs:", (gate*delta).abs().mean(0))
        return tuple(out) if len(out) > 1 else out[0]
