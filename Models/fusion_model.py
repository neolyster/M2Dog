# multimodal_fusion_pretrained_mae.py
# -*- coding: utf-8 -*-

import os
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

# 你的 MAE 定义来自 mag_imu_mae_signal.py：MagImuSignalMAE + tokenizer/pos_embed/masking/encoder/decoder/pred_head :contentReference[oaicite:2]{index=2}
from Models.mag_imu_mae_signal import MagImuSignalMAE


# -------------------------
# utils: load ckpt flexibly
# -------------------------
def _unwrap_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for k in ["state_dict", "model", "model_state_dict", "net"]:
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k]
        if all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            return ckpt
    raise RuntimeError(f"Unrecognized ckpt format: {type(ckpt)}")


def _strip_prefix(sd: Dict[str, torch.Tensor], prefix: str) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        out[k[len(prefix):] if k.startswith(prefix) else k] = v
    return out


def load_state_dict_flexible(model: nn.Module, ckpt_path: str) -> None:
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"ckpt not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    sd = _unwrap_state_dict(ckpt)
    if any(k.startswith("module.") for k in sd.keys()):
        sd = _strip_prefix(sd, "module.")
    # strict=False：允许 ckpt 里多/少一些键（比如你保存时带了别的字段）
    model.load_state_dict(sd, strict=False)


# -------------------------
# Image tokenizer: Swin pretrained from timm
# -------------------------
def _infer_layout_and_flatten(feat: torch.Tensor) -> Tuple[torch.Tensor, int]:
    # [B,C,H,W] or [B,H,W,C] -> raw_tokens [B,N,C]
    assert feat.dim() == 4
    B, d1, d2, d3 = feat.shape
    if (d3 >= d1) and (d3 >= d2):   # likely BHWC
        raw = feat.reshape(B, d1 * d2, d3)
        return raw, d3
    raw = feat.flatten(2).transpose(1, 2).contiguous()
    return raw, d1


class SwinFeatureTokenizer(nn.Module):
    """
    只用 timm 的 ImageNet 预训练 Swin（pretrained=True），抽取空间 tokens。
    """
    def __init__(
        self,
        model_name: str = "swinv2_base_window16_256.ms_in1k",
        pretrained: bool = True,
        out_indices: Tuple[int, ...] = (3,),
        token_dim: int = 128,
        max_img_tokens: int = 1024,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=out_indices,
        )
        self.img_feat_dim = self.backbone.feature_info.channels()[-1]
        # self.img_feat_dim = self.backbone.feature_info.channels()[out_indices[-1]]
        self.proj = nn.Linear(self.img_feat_dim, token_dim)

        self.pos_embed = nn.Parameter(torch.zeros(1, max_img_tokens, token_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.backbone(img)
        feat = feats[-1]
        img_raw, C = _infer_layout_and_flatten(feat)
        assert C == self.img_feat_dim
        img_tok = self.proj(img_raw)

        B, N, D = img_tok.shape
        if N > self.pos_embed.size(1):
            raise RuntimeError(f"img tokens N={N} > max_img_tokens={self.pos_embed.size(1)}")
        img_tok = img_tok + self.pos_embed[:, :N, :]
        return img_raw, img_tok


# -------------------------
# Multi-modal Fusion: (pretrained Swin tokens) + (pretrained MagImuSignalMAE)
# -------------------------
class MultiModalFusionFromPretrainedMAE(nn.Module):
    """
    - 图像：timm Swin pretrained，抽 image tokens
    - 磁惯：加载你自己的 MagImuSignalMAE 预训练权重，并“调用它”（可输出 mae_loss）
    - 融合：新加 fusion Transformer，在 token 级别做跨模态融合
    """
    def __init__(
        self,
        # image
        img_model_name: str = "swinv2_base_window16_256.ms_in1k",
        img_token_dim: int = 128,
        max_img_tokens: int = 1024,
        freeze_img: bool = True,

        # mag/imu MAE (must match your pretrained config)
        mag_patch_size: int = 16,
        mag_stride: int = 8,
        mag_in_channels: int = 16,     # C=3mag+13imu  :contentReference[oaicite:3]{index=3}
        mag_token_dim: int = 128,
        mag_encoder_dim: int = 256,
        mag_decoder_dim: int = 256,
        mag_encoder_layers: int = 4,
        mag_decoder_layers: int = 2,
        mag_num_heads: int = 4,
        mag_mask_ratio: float = 0.75,
        mag_max_tokens: int = 512,

        mag_mae_ckpt: Optional[str] = None,
        freeze_mag_mae: bool = True,

        # fusion transformer
        fusion_layers: int = 4,
        fusion_heads: int = 4,
        fusion_ffn_dim: int = 512,
        fusion_drop: float = 0.0,

        # downstream head (example: xy regression)
        head_hidden: int = 256,
        use_cls: bool = True,
        out_dim: int = 2,
    ):
        super().__init__()

        assert img_token_dim == mag_token_dim, "为了简单融合，建议两边 token_dim 一致"
        D = img_token_dim
        self.D = D
        self.use_cls = bool(use_cls)

        # 1) image tokenizer (timm pretrained Swin)
        self.img_tok = SwinFeatureTokenizer(
            model_name=img_model_name,
            pretrained=True,
            out_indices=(3,),
            token_dim=D,
            max_img_tokens=max_img_tokens,
            freeze_backbone=freeze_img,
        )

        # 2) mag/imu pretrained MAE
        self.mag_mae = MagImuSignalMAE(
            patch_size=mag_patch_size,
            stride=mag_stride,
            in_channels=mag_in_channels,
            token_dim=D,
            encoder_dim=mag_encoder_dim,
            decoder_dim=mag_decoder_dim,
            encoder_layers=mag_encoder_layers,
            decoder_layers=mag_decoder_layers,
            num_heads=mag_num_heads,
            mask_ratio=mag_mask_ratio,
            max_tokens=mag_max_tokens,
        )
        if mag_mae_ckpt is not None:
            load_state_dict_flexible(self.mag_mae, mag_mae_ckpt)

        if freeze_mag_mae:
            for p in self.mag_mae.parameters():
                p.requires_grad = False

        # modality embeddings
        self.mod_img = nn.Parameter(torch.zeros(1, 1, D))
        self.mod_mag = nn.Parameter(torch.zeros(1, 1, D))
        nn.init.trunc_normal_(self.mod_img, std=0.02)
        nn.init.trunc_normal_(self.mod_mag, std=0.02)

        # CLS
        if self.use_cls:
            self.cls = nn.Parameter(torch.zeros(1, 1, D))
            nn.init.trunc_normal_(self.cls, std=0.02)
        else:
            self.cls = None

        # 3) fusion transformer (new)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=D,
            nhead=fusion_heads,
            dim_feedforward=fusion_ffn_dim,
            dropout=fusion_drop,
            batch_first=True,
        )
        self.fusion = nn.TransformerEncoder(enc_layer, num_layers=fusion_layers)

        # downstream head
        self.head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, head_hidden),
            nn.GELU(),
            nn.Dropout(p=fusion_drop),
            nn.Linear(head_hidden, out_dim),
        )

    @torch.no_grad()
    def encode_mag_tokens(self, seq: torch.Tensor, mask_ratio_override: Optional[float] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        用你预训练的 MagImuSignalMAE 的 tokenizer+pos_embed+masking+encoder 得到 mag token 表征 z。
        其 forward 里就是：tokenizer -> pos -> masking -> encoder :contentReference[oaicite:4]{index=4}
        返回：
          z:    [B, N_keep, D]
          mask: [B, N] True=masked
        """
        patch_raw, tokens = self.mag_mae.tokenizer(seq)           # :contentReference[oaicite:5]{index=5}
        B, N, D = tokens.shape
        tokens = tokens + self.mag_mae.pos_embed[:, :N, :]        # :contentReference[oaicite:6]{index=6}

        if mask_ratio_override is not None:
            # 复用同一套随机策略：临时改 ratio（不改权重）
            old = self.mag_mae.mask_ratio
            self.mag_mae.mask_ratio = float(mask_ratio_override)
            x_keep, mask, ids_restore, ids_keep = self.mag_mae._random_masking(tokens)  # :contentReference[oaicite:7]{index=7}
            self.mag_mae.mask_ratio = old
        else:
            x_keep, mask, ids_restore, ids_keep = self.mag_mae._random_masking(tokens)

        z = self.mag_mae.encoder(x_keep)                           # :contentReference[oaicite:8]{index=8}
        return z, mask

    def forward(
        self,
        img: torch.Tensor,
        seq: torch.Tensor,
        return_mag_mae_loss: bool = False,
        mag_mask_ratio_override: Optional[float] = None,
        mag_mode: str = "full"
    ):
        """
        - 融合输出：pred (比如 xy)
        - 可选：额外返回 mag_mae_loss（严格调用你自己预训练的 MAE forward）:contentReference[oaicite:9]{index=9}
        """
        # image tokens
        img_raw, img_tok = self.img_tok(img)  
        img_tok = img_tok + self.mod_img

        # ---- mag tokens
        mag_tok = None
        if mag_mode != "drop":
            if any(p.requires_grad for p in self.mag_mae.parameters()):
                mag_out = self.encode_mag_tokens(seq, mask_ratio_override=mag_mask_ratio_override)
            else:
                with torch.no_grad():
                    mag_out = self.encode_mag_tokens(seq, mask_ratio_override=mag_mask_ratio_override)

            # 关键修复：encode_mag_tokens 可能返回 (z_mag, mask) 或更多内容
            # 我们只取真正的 token 张量 [B,N,D]
            if isinstance(mag_out, (tuple, list)):
                # 优先选 dim==3 的那个（一般就是 tokens）
                cand = None
                for x in mag_out:
                    if torch.is_tensor(x) and x.dim() == 3:
                        cand = x
                        break
                if cand is None:
                    # 兜底：取第一个 tensor
                    for x in mag_out:
                        if torch.is_tensor(x):
                            cand = x
                            break
                if cand is None:
                    raise TypeError(f"encode_mag_tokens returned {type(mag_out)} but no tensor inside.")
                mag_tok = cand
            else:
                mag_tok = mag_out  # 期望是 [B,N,D]

            # zero/full
            if mag_mode == "zero":
                mag_tok = torch.zeros_like(mag_tok)   # 注意：这里不要再加 mod_mag
            else:
                mag_tok = mag_tok + self.mod_mag

        # ---- concat
        B = img_tok.size(0)
        if self.use_cls:
            cls = self.cls.expand(B, 1, self.D)
            if mag_tok is None:  # drop 模式
                x = torch.cat([cls, img_tok], dim=1)
            else:
                x = torch.cat([cls, img_tok, mag_tok], dim=1)
        else:
            if mag_tok is None:
                x = img_tok
            else:
                x = torch.cat([img_tok, mag_tok], dim=1)

        # ---- fusion + head
        h = self.fusion(x)
        pooled = h[:, 0, :] if self.use_cls else h.mean(dim=1)
        pred = self.head(pooled)

        if not return_mag_mae_loss:
            return pred

        mae_out = self.mag_mae(seq)
        return pred, mae_out.loss
