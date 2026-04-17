#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import inspect
from typing import Any, Dict, Optional
from Models.fusion_model import MultiModalFusionFromPretrainedMAE
import torch
from utils import MultiModalSegmentXYDataset
from torch.utils.data import DataLoader, random_split
import math
from Models.gate_fusion_model import ResidualGatedFusionXY_NoTransformer


# =========================
# 你只需要改这两个路径
# =========================
CKPT_PATH = "checkpoints/20260224_161258/best_model.pt"
CFG_PATH  = None  # 可选：不填就自动用 CKPT 同目录的 train_config.json
DEVICE    = "cuda"  # "cuda" or "cpu"
STRICT    = False   # True/False
SEQ_WINDOW_SIZE = 100

# --- Tokenizer 的 patch 设置 ---
PATCH_SIZE = 10        # 每个 patch 使用 10 帧
PATCH_STRIDE = 5       # patch 步长 5 帧 → 每个样本大约有 ~ (L-10)/5+1 ≈ 19 个 token
TOKEN_DIM = 128        # token 嵌入维度

# --- MAE 超参数 ---
MASK_RATIO = 0.75      # 随机 mask 掉 75% 的 token
ENCODER_DIM = 256
NUM_LAYERS = 4
DECODER_DIM = 256
ENCODER_LAYERS = 4
DECODER_LAYERS = 4
NUM_HEADS = 4
# --- 训练超参数 ---
BATCH_SIZE = 32
LR = 1e-4
EPOCHS = 20000
VAL_RATIO = 0.2
PATIENCE = 30          # 早停耐心
WEIGHT_DECAY = 1e-5
SAVE_EVERY_N_EPOCHS = 5           # 每多少轮保存一次模型（仅当 ENABLE_SAVE_MODEL=True）

# --- 数据路径（按你的实际路径修改） ---
IMU_TXT = "./data/mag+imu/2026-01-14_22-12-36/output.txt"
MAG_TXT = "./data/mag+imu/2026-01-14_22-12-36/mag_serial.txt"
ODOM_CSV = "./data/mag+imu/2026-01-14_22-12-36/odom_path_data.csv"
IMG_ROOT = "./data/pics/20260114221132_fixed"        # MAE 阶段不用图像
IMG_REG_CKPT = "./checkpoints/20260222_152522/magimu_mae_best.pt"   # TODO: 改成你真实的图像回归 ckpt
# 2) 你自己的 mag/imu MAE ckpt
MAG_MAE_CKPT = "./checkpoints/20260119_221603/best_model.pt"  # TODO: 改成你真实的 MAE ckpt

# --- 行号/序号范围（按你实际可用区间修改） ---
IMU_START, IMU_END = 1960, 13025
MAG_START, MAG_END = 1960, 13025
ODOM_START, ODOM_END = 363, 11428
IMG_START, IMG_END = 2579, 13644

# ----------------------------
# helpers
# ----------------------------
def load_json(path: str) -> Optional[dict]:
    if path is None:
        return None
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def unwrap_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for k in ["model_state_dict", "state_dict", "mae_state_dict", "net", "model"]:
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k]
        if all(isinstance(v, torch.Tensor) for v in ckpt.values()):
            return ckpt
    raise RuntimeError(f"Unrecognized ckpt format: {type(ckpt)}")


def strip_module_prefix(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if any(k.startswith("module.") for k in sd.keys()):
        return {k[len("module."):]: v for k, v in sd.items()}
    return sd


def filter_kwargs_for_callable(func, kwargs: dict) -> dict:
    sig = inspect.signature(func)
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in kwargs.items() if k in allowed}


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def import_fusion_model():
    # 你的融合模型类：/home/xueqi/timm-test/Models/fusion_model.py
    from Models.fusion_model import MultiModalFusionFromPretrainedMAE
    return MultiModalFusionFromPretrainedMAE


def build_model_from_config(ModelCls, cfg: Optional[dict]):
    cfg = cfg or {}

    cand = {}
    # image
    cand["img_model_name"] = cfg.get("img_model_name", "swinv2_base_window16_256.ms_in1k")
    cand["freeze_img"] = cfg.get("freeze_img", True)

    # token / fusion
    cand["token_dim"] = cfg.get("token_dim", 128)
    cand["fusion_layers"] = cfg.get("fusion_layers", 4)
    cand["fusion_heads"] = cfg.get("fusion_heads", 4)
    cand["fusion_ffn_dim"] = cfg.get("fusion_ffn_dim", 512)
    cand["fusion_drop"] = cfg.get("drop", cfg.get("fusion_drop", 0.0))
    cand["use_cls"] = cfg.get("use_cls", True)
    cand["out_dim"] = cfg.get("out_dim", 2)

    # mag MAE
    if "patch_size" in cfg:
        cand["mag_patch_size"] = cfg["patch_size"]
    if "patch_stride" in cfg:
        cand["mag_stride"] = cfg["patch_stride"]
    cand["mag_patch_size"] = cfg.get("mag_patch_size", cand.get("mag_patch_size", 10))
    cand["mag_stride"] = cfg.get("mag_stride", cand.get("mag_stride", 5))

    cand["mag_in_channels"] = cfg.get("mag_in_channels", 16)
    cand["mag_encoder_dim"] = cfg.get("mag_encoder_dim", 256)
    cand["mag_decoder_dim"] = cfg.get("mag_decoder_dim", 256)
    cand["mag_encoder_layers"] = cfg.get("mag_encoder_layers", 4)
    cand["mag_decoder_layers"] = cfg.get("mag_decoder_layers", 2)
    cand["mag_num_heads"] = cfg.get("mag_num_heads", 4)
    cand["mag_mask_ratio"] = cfg.get("mag_mask_ratio", 0.75)
    cand["mag_max_tokens"] = cfg.get("mag_max_tokens", 512)
    cand["freeze_mag_mae"] = cfg.get("freeze_mag_mae", True)

    # 预训练 MAE ckpt（构建时可加载；若融合 ckpt 已含 mag_mae 权重，可为空）
    cand["mag_mae_ckpt"] = cfg.get("mag_mae_ckpt", None)

    cand = filter_kwargs_for_callable(ModelCls.__init__, cand)
    return ModelCls(**cand)

def eval_one_mode(model, loader, device, mag_mode: str = "full"):
    model.eval()

    n = 0
    sum_l1_x = 0.0
    sum_l1_y = 0.0
    sum_mse_x = 0.0
    sum_mse_y = 0.0
    sum_euclid = 0.0

    rows = []  # 可选：保存每个样本的预测/GT/误差
    preds = []
    gts = []
    for batch in loader:
        # dataset: (seq, img, label, extra)
        seq, img, label, extra = batch
        seq = seq.to(device)
        img = img.to(device)
        label = label.to(device)
        gt = label[:, 0:2]  # [B,2]

        # 如果你已经在 forward 里加入 mag_mode，就直接传；没有的话删掉 mag_mode 参数即可
        out = model(img, seq, mag_mode=mag_mode, return_debug=True)  # [B,2]
        pred = out[0]
        gate = out[2]
        delta = out[3]
        # print("gate mean:", gate.mean(0), "gate std:", gate.std(0))
        # print("delta mean abs:", delta.abs().mean(0))
        # print("gate*delta abs:", (gate*delta).abs().mean(0))
        err = pred - gt
        # print("bias(mean err):", err.mean(0))
        # print("MAE:", err.abs().mean(0))
        # print("RMSE:", (err.pow(2).mean(0)).sqrt())

        
        l1 = err.abs()
        sum_l1_x += float(l1[:, 0].sum().item())
        sum_l1_y += float(l1[:, 1].sum().item())

        sum_mse_x += float((err[:, 0] ** 2).sum().item())
        sum_mse_y += float((err[:, 1] ** 2).sum().item())

        eu = torch.sqrt((err[:, 0] ** 2) + (err[:, 1] ** 2))
        sum_euclid += float(eu.sum().item())

        bs = gt.size(0)
        n += bs
        preds.append(pred.detach().cpu())
        gts.append(gt.detach().cpu())
        # print("FUSION gt min/max:", gt.min(0).values, gt.max(0).values)
        # print("FUSION pred min/max:", pred.min(0).values, pred.max(0).values)
        pred_cpu = pred.detach().cpu().numpy()
        gt_cpu = gt.detach().cpu().numpy()
        eu_cpu = eu.detach().cpu().numpy()
        for i in range(bs):
            rows.append([
                mag_mode,
                float(gt_cpu[i, 0]), float(gt_cpu[i, 1]),
                float(pred_cpu[i, 0]), float(pred_cpu[i, 1]),
                float(pred_cpu[i, 0] - gt_cpu[i, 0]),
                float(pred_cpu[i, 1] - gt_cpu[i, 1]),
                float(eu_cpu[i]),
            ])

    if n == 0:
        raise RuntimeError("Empty loader.")

    mean_l1_x = sum_l1_x / n
    mean_l1_y = sum_l1_y / n
    rmse_x = math.sqrt(sum_mse_x / n)
    rmse_y = math.sqrt(sum_mse_y / n)
    mean_euclid = sum_euclid / n
    preds = torch.cat(preds,0); gts = torch.cat(gts,0)
    # Pearson corr
    vx = preds[:,0] - preds[:,0].mean()
    wx = gts[:,0] - gts[:,0].mean()
    corr_x = (vx*wx).mean() / (vx.std()*wx.std() + 1e-8)
    vy = preds[:,1] - preds[:,1].mean()
    wy = gts[:,1] - gts[:,1].mean()
    corr_y = (vy*wy).mean() / (vy.std()*wy.std() + 1e-8)
    print("corr:", corr_x.item(), corr_y.item())
    print("pred std:", preds.std(0), "gt std:", gts.std(0))
    metrics = {
        "mode": mag_mode,
        "N": n,
        "L1_x": mean_l1_x,
        "L1_y": mean_l1_y,
        "RMSE_x": rmse_x,
        "RMSE_y": rmse_y,
        "Mean_Euclid": mean_euclid,
    }
    return metrics, rows

def main():
    if not os.path.isfile(CKPT_PATH):
        raise FileNotFoundError(f"ckpt not found: {CKPT_PATH}")

    # config 路径
    cfg_path = CFG_PATH
    if cfg_path is None:
        cfg_path = os.path.join(os.path.dirname(CKPT_PATH), "train_config.json")

    cfg = load_json(cfg_path)
    if cfg is None:
        print(f"[WARN] config not found: {cfg_path} (将用默认参数构建模型，可能与训练不一致)")

    # device
    if DEVICE.lower() == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"[INFO] device={device}")

    # import model class
    model = ResidualGatedFusionXY_NoTransformer(
        img_model_name="swinv2_base_window16_256.ms_in1k",
        img_reg_ckpt=IMG_REG_CKPT,       # 读取你训练好的图像回归 ckpt
        # freeze_img=True,                 # 固定图像 baseline，保证下限
        mag_patch_size=PATCH_SIZE,
        mag_stride=PATCH_STRIDE,
        mag_in_channels=16,
        # mag_token_dim=TOKEN_DIM,
        mag_encoder_dim=ENCODER_DIM,
        mag_decoder_dim=DECODER_DIM,
        mag_encoder_layers=ENCODER_LAYERS,
        mag_decoder_layers=DECODER_LAYERS,
        mag_num_heads=NUM_HEADS,
        mag_mask_ratio=MASK_RATIO,
        mag_max_tokens=512,
        mag_mae_ckpt=MAG_MAE_CKPT,       # 读取你训练好的 MAE ckpt
        freeze_mag_mae=True,             # 固定 MAE（让训练集中在门控/残差）

        # proj_dim=256,                    # 轻量投影维度
        # gate_hidden=256,
        # out_dim=2,
        # gate_mode="vector",              # 每个样本输出 2 维 gate（对应 x,y）
    ).to(DEVICE)

    # ---- after model = ... .to(device)
    print("gate_head trainable:",
        sum(p.requires_grad for p in model.gate_head.parameters()),
        "/", sum(1 for _ in model.gate_head.parameters()))

    for n, p in model.named_parameters():
        if "gate_head" in n:
            print("[PARAM]", n, "requires_grad=", p.requires_grad)

  
    # model = build_model_from_config(ModelCls, cfg).to(device)

    # load ckpt
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    sd = strip_module_prefix(unwrap_state_dict(ckpt))
    missing, unexpected = model.load_state_dict(sd, strict=bool(STRICT))
    model.eval()

    # print info
    epoch = ckpt.get("epoch", None) if isinstance(ckpt, dict) else None
    val_loss = ckpt.get("val_loss", None) if isinstance(ckpt, dict) else None

    dataset = MultiModalSegmentXYDataset(
        imu_txt_path=IMU_TXT,
        mag_txt_path=MAG_TXT,
        odom_csv_path=ODOM_CSV,
        image_root=IMG_ROOT,
        imu_start=IMU_START, imu_end=IMU_END,
        mag_start=MAG_START, mag_end=MAG_END,
        odom_start=ODOM_START, odom_end=ODOM_END,
        img_start=IMG_START, img_end=IMG_END,
        window_size=SEQ_WINDOW_SIZE,   # 每条样本长度 L
        image_size=256,
        imu_first_col=82,
        imu_num_cols=13,
        mag_cols=(0, 1, 2),
        return_extra=True,            # 返回 (seq, label_xy)，这里只用 seq
    )
    val_loader = DataLoader(dataset, batch_size=BATCH_SIZE,
                            shuffle=False, drop_last=False)
    print(f"[OK] Loaded: {CKPT_PATH}")
    all_rows = []
    for mode in ["full", "drop", "zero"]:
        metrics, rows = eval_one_mode(model, val_loader, device, mag_mode=mode)
        print(
            f"[TEST-{mode}] N={metrics['N']}  "
            f"L1=({metrics['L1_x']:.4f},{metrics['L1_y']:.4f})  "
            f"RMSE=({metrics['RMSE_x']:.4f},{metrics['RMSE_y']:.4f})  "
            f"Euclid={metrics['Mean_Euclid']:.4f}"
        )
        all_rows.extend(rows)
        
    if epoch is not None:
        print(f"     epoch={epoch}")
    if val_loss is not None:
        print(f"     val_loss={val_loss}")
    print(f"     params={count_params(model)/1e6:.3f} M")
    if not STRICT:
        print(f"     missing_keys={len(missing)}, unexpected_keys={len(unexpected)}")

    # （可选）最小 forward 自检：取消注释并按你的数据改尺寸
    # with torch.no_grad():
    #     B = 2
    #     img = torch.randn(B, 3, 256, 256, device=device)
    #     seq = torch.randn(B, 300, 16, device=device)
    #     out = model(img, seq)
    #     print("[SANITY] out shape:", tuple(out.shape))


if __name__ == "__main__":
    main()
