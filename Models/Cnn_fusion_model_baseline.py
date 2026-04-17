import torch
import torch.nn as nn
from typing import Optional, Dict, Any

from Models.swin_baseline import SwinXYRegressor


def _strip_module_prefix(state_dict: Dict[str, Any]) -> Dict[str, Any]:
    # 兼容 DataParallel / DDP 保存的 "module.xxx"
    if not any(k.startswith("module.") for k in state_dict.keys()):
        return state_dict
    return {k.replace("module.", "", 1): v for k, v in state_dict.items()}


def load_ckpt_flexible(model: nn.Module, ckpt_path: str, strict: bool = True):
    """
    兼容你脚本里常见的保存格式：
      - {"mae_state_dict": ...}   (你那份 train_script_copy.py 就是这样存的)
      - {"model_state_dict": ...}
      - 直接就是 state_dict
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict):
        for k in ["mae_state_dict", "model_state_dict", "state_dict"]:
            if k in ckpt and isinstance(ckpt[k], dict):
                sd = ckpt[k]
                break
        else:
            # 可能就是直接存的 state_dict
            sd = ckpt
    else:
        raise RuntimeError(f"Unsupported ckpt type: {type(ckpt)}")

    sd = _strip_module_prefix(sd)
    missing, unexpected = model.load_state_dict(sd, strict=strict)
    return missing, unexpected


class MagIMUWindowCNN(nn.Module):
    """
    seq: [B, L, C] -> 1D CNN over time -> [B, D]
    """
    def __init__(
        self,
        in_channels: int = 16,
        out_dim: int = 256,
        dropout: float = 0.1,
        use_bn: bool = True,
    ):
        super().__init__()
        Norm = nn.BatchNorm1d if use_bn else (lambda c: nn.GroupNorm(8, c))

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
            nn.AdaptiveAvgPool1d(1),  # -> [B,256,1]
        )
        self.proj = nn.Linear(256, out_dim)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        # seq: [B,L,C] -> [B,C,L]
        x = seq.transpose(1, 2).contiguous()
        h = self.net(x).squeeze(-1)   # [B,256]
        v = self.proj(h)              # [B,D]
        return v


class FusionImgBaseline_CNNMag(nn.Module):
    """
    图像：复用 SwinXYRegressor 的结构（backbone + head）
    磁惯：窗口序列 -> 1D CNN -> mag_vec
    融合：pred = pred_img + gate * delta

    mag_mode:
      - "full": 用真实磁惯
      - "drop": 不用磁惯（纯图像输出）
      - "zero": mag_vec=0（诊断 gate/delta）
    """
    def __init__(
        self,
        # ----- image baseline -----
        img_model_name: str = "swinv2_base_window16_256.ms_in1k",
        img_pretrained: bool = True,         # timm 的预训练
        img_head_hidden: int = 256,
        img_head_drop: float = 0.0,
        img_feat_l2norm: bool = False,
        img_ckpt: Optional[str] = None,       # 你的图像回归 ckpt
        freeze_img_backbone: bool = True,
        freeze_img_head: bool = False,

        # ----- mag/imu cnn -----
        mag_in_channels: int = 16,
        mag_feat_dim: int = 256,
        mag_dropout: float = 0.1,

        # ----- fusion head -----
        hidden: int = 256,
        out_dim: int = 2,
        gate_init_bias: float = -2.0,         # sigmoid(-2)≈0.119，默认保守不拖图像
    ):
        super().__init__()

        # 1) 图像 baseline：完全复用结构
        self.img_net = SwinXYRegressor(
            model_name=img_model_name,
            pretrained=img_pretrained,
            head_hidden=img_head_hidden,
            drop=img_head_drop,
            feat_l2norm=img_feat_l2norm,
        )

        # 可选：加载你训练好的 baseline 权重
        if img_ckpt is not None:
            missing, unexpected = load_ckpt_flexible(self.img_net, img_ckpt, strict=False)
            print(f"[OK] load img ckpt: {img_ckpt}\n     missing={len(missing)} unexpected={len(unexpected)}")

        # 冻结策略
        if freeze_img_backbone:
            self.img_net.freeze_backbone(True)
        if freeze_img_head:
            for p in self.img_net.head.parameters():
                p.requires_grad = False

        # 获取图像特征维度（timm backbone 的 num_features）
        feat_dim = getattr(self.img_net.backbone, "num_features", None)
        if feat_dim is None:
            raise RuntimeError("Cannot infer img feature dim from img_net.backbone.num_features.")
        self.img_feat_dim = int(feat_dim)

        # 2) 磁惯 CNN encoder
        self.mag_enc = MagIMUWindowCNN(
            in_channels=mag_in_channels,
            out_dim=mag_feat_dim,
            dropout=mag_dropout,
            use_bn=True,
        )

        fused_dim = self.img_feat_dim + mag_feat_dim

        # 3) delta / gate
        self.delta_head = nn.Sequential(
            nn.Linear(fused_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )
        self.gate_head = nn.Sequential(
            nn.Linear(fused_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )
        nn.init.constant_(self.gate_head[-1].bias, gate_init_bias)

        self.mag_feat_dim = int(mag_feat_dim)

    def forward(
        self,
        img: torch.Tensor,
        seq: torch.Tensor,
        mag_mode: str = "full",
        return_debug: bool = False,
    ):
        # ---- 图像分支：严格按 baseline 结构算 pred_img ----
        img_feat = self.img_net.backbone(img)  # [B,C]
        if getattr(self.img_net, "feat_l2norm", False):
            img_feat = torch.nn.functional.normalize(img_feat, dim=-1)
        pred_img = self.img_net.head(img_feat)  # [B,2]

        if mag_mode == "drop":
            return (pred_img, pred_img, None, None) if return_debug else pred_img

        # ---- 磁惯分支 ----
        if mag_mode == "zero":
            mag_vec = torch.zeros(img_feat.size(0), self.mag_feat_dim, device=img_feat.device)
        else:
            mag_vec = self.mag_enc(seq)  # [B,Dm]

        fused = torch.cat([img_feat, mag_vec], dim=-1)  # [B,C+Dm]
        delta = self.delta_head(fused)                  # [B,2]
        gate = torch.sigmoid(self.gate_head(fused))     # [B,2]
        pred = pred_img + gate * delta

        if return_debug:
            return pred, pred_img, gate, delta
        return pred
