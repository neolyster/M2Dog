import torch
import torch.nn as nn
import timm

class SwinXYRegressor(nn.Module):
    """
    Swin backbone (timm, num_classes=0) + MLP head -> predict (x, y).
    适用于：每帧图像 -> 相对起点坐标 (x,y) 回归。
    """
    def __init__(
        self,
        # model_name: str = "swin_tiny_patch4_window7_224.ms_in1k",
        model_name: str = "swinv2_base_window16_256.ms_in1k",
        pretrained: bool = True,
        head_hidden: int = 256,
        drop: float = 0.0,
        feat_l2norm: bool = False,
    ):
        super().__init__()
        # 与你现有脚本一致：num_classes=0 => 输出全局特征 [B,C]
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)

        # timm 模型通常提供 num_features
        feat_dim = getattr(self.backbone, "num_features", None)
        if feat_dim is None:
            raise RuntimeError("Cannot infer feature dim from timm model. Please check backbone.num_features.")

        self.feat_l2norm = feat_l2norm

        # 轻量 MLP 回归头：LayerNorm -> Linear -> GELU -> Linear(2)
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, head_hidden),
            nn.GELU(),
            nn.Dropout(p=drop),
            nn.Linear(head_hidden, 2),
        )

    def freeze_backbone(self, freeze: bool = True):
        for p in self.backbone.parameters():
            p.requires_grad = not freeze

    def forward(self, x):
        feat = self.backbone(x)  # [B, C]
        if self.feat_l2norm:
            feat = torch.nn.functional.normalize(feat, dim=-1)
        pred_xy = self.head(feat)  # [B, 2]
        return pred_xy
