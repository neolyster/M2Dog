#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
训练脚本：Residual Gated Fusion（image baseline + mag/imu MAE embedding）
- 尽量少改动：保留你 train_model.py 的数据、日志、早停、保存逻辑
- 关键变化：
  1) model = ResidualGatedFusionXY_NoTransformer(...)
  2) optimizer 只优化 requires_grad=True 的参数（确保只训练门控/残差头）
  3) forward 调用：pred = model(img, seq, mag_mode="full")
"""

import os
import time
import logging
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from utils import MultiModalSegmentXYDataset

# 你自己的门控模型（确保该文件/类存在）
# e.g. Models/fusion_model_gate.py 里定义了 ResidualGatedFusionXY_NoTransformer
from Models.gate_fusion_model import ResidualGatedFusionXY_NoTransformer


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] 使用设备: {DEVICE}, CUDA 可用: {torch.cuda.is_available()}")

# --- 序列窗口长度（Dataset 输出的 L），10Hz 下 L=100 ≈ 10秒 ---
SEQ_WINDOW_SIZE = 100

# --- Tokenizer 的 patch 设置 ---
PATCH_SIZE = 10        # 每个 patch 使用 10 帧
PATCH_STRIDE = 5       # patch 步长 5 帧 → 每个样本大约有 ~ (L-10)/5+1 ≈ 19 个 token
TOKEN_DIM = 128        # token 嵌入维度

# --- MAE 超参数（这里主要用于构建 MAE 结构并加载你的 ckpt） ---
MASK_RATIO = 0.75
ENCODER_DIM = 256
DECODER_DIM = 256
ENCODER_LAYERS = 4
DECODER_LAYERS = 4
NUM_HEADS = 4

# --- 训练超参数 ---
BATCH_SIZE = 256
LR = 1e-4
EPOCHS = 20000
VAL_RATIO = 0.2
PATIENCE = 30
WEIGHT_DECAY = 1e-5
SAVE_EVERY_N_EPOCHS = 5

# --- 数据路径（按你的实际路径修改） ---
IMU_TXT = "./data/mag+imu/20260304/output.txt"
MAG_TXT = "./data/mag+imu/20260304/mag_serial.txt"
ODOM_CSV = "./data/mag+imu/20260304/0304标签_beijing_xyz.csv"
IMG_ROOT = "./data/pics/20260304223411_padded_10hz_v2_fixed"

# --- 行号/序号范围（按你实际可用区间修改） ---
IMU_START, IMU_END = 3998, 22941
MAG_START, MAG_END = 3998, 22941
ODOM_START, ODOM_END = 1, 18944
IMG_START, IMG_END = 3240, 22183

# --- 关键：预训练权重路径（你需要按实际 ckpt 改一下） ---
# 1) 图像 baseline（Swin+MLP 回归）ckpt
IMG_REG_CKPT = "./checkpoints/20260416_151019/magimu_mae_best.pt"   # TODO: 改成你真实的图像回归 ckpt
# 2) 你自己的 mag/imu MAE ckpt
MAG_MAE_CKPT = "./checkpoints/20260415_210105/best_model.pt"  # TODO: 改成你真实的 MAE ckpt

# --- 日志 & 模型保存 ---
current_date = time.strftime("%Y%m%d_%H%M%S")
LOG_DIR = f"./checkpoints/{current_date}"
CKPT_DIR = f"./checkpoints/{current_date}"
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

log_filename = os.path.join(LOG_DIR, f"train_{time.strftime('%Y%m%d_%H%M%S')}.log")
logging.basicConfig(
    filename=log_filename,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger()
logger.addHandler(logging.StreamHandler())


def save_checkpoint(model, epoch, val_loss, path):
    # 为了少改动，仍然沿用你原先的 key 名（mae_state_dict）
    ckpt = {
        "epoch": epoch,
        "val_loss": val_loss,
        "mae_state_dict": model.state_dict(),
    }
    torch.save(ckpt, path)
    logger.info(f"[INFO] 已保存 checkpoint 到 {path}")


# === 备份训练脚本 ===
current_script_path = os.path.abspath(__file__)
script_backup_path = os.path.join(LOG_DIR, "train_script_copy.py")
with open(current_script_path, "r", encoding="utf-8") as src_file:
    with open(script_backup_path, "w", encoding="utf-8") as dst_file:
        dst_file.write(src_file.read())

# === 保存配置 ===
RUN_CONFIG = {
    "device": str(DEVICE),
    "seq_window_size": SEQ_WINDOW_SIZE,
    "patch_size": PATCH_SIZE,
    "patch_stride": PATCH_STRIDE,
    "token_dim": TOKEN_DIM,
    "mae": {
        "mask_ratio": MASK_RATIO,
        "encoder_dim": ENCODER_DIM,
        "decoder_dim": DECODER_DIM,
        "encoder_layers": ENCODER_LAYERS,
        "decoder_layers": DECODER_LAYERS,
        "num_heads": NUM_HEADS,
        "ckpt": MAG_MAE_CKPT,
    },
    "img_reg": {
        "ckpt": IMG_REG_CKPT,
        "img_model_name": "swinv2_base_window16_256.ms_in1k",
    },
    "train": {
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "epochs": EPOCHS,
        "val_ratio": VAL_RATIO,
        "patience": PATIENCE,
        "weight_decay": WEIGHT_DECAY,
    },
    "data": {
        "imu_txt": IMU_TXT,
        "mag_txt": MAG_TXT,
        "odom_csv": ODOM_CSV,
        "img_root": IMG_ROOT,
        "imu_start": IMU_START,
        "imu_end": IMU_END,
        "mag_start": MAG_START,
        "mag_end": MAG_END,
        "odom_start": ODOM_START,
        "odom_end": ODOM_END,
        "img_start": IMG_START,
        "img_end": IMG_END,
        "imu_first_col": 82,
        "imu_num_cols": 13,
        "mag_cols": [0, 1, 2],
    },
}
with open(os.path.join(CKPT_DIR, "train_config.json"), "w") as f:
    json.dump(RUN_CONFIG, f, indent=4)


def compute_xy_metrics(pred_xy: torch.Tensor, gt_xy: torch.Tensor):
    """
    pred_xy, gt_xy: [B,2]
    返回：L1(x,y), RMSE(x,y), Euclid(mean)
    """
    err = pred_xy - gt_xy
    l1 = err.abs().mean(dim=0)  # [2]
    rmse = (err.pow(2).mean(dim=0)).sqrt()  # [2]
    euclid = (err.pow(2).sum(dim=1).sqrt()).mean()  # scalar
    return l1, rmse, euclid


def main():
    # ---------- 1. 构建 Dataset ----------
    logger.info("[STEP] 构建 MultiModalSegmentXYDataset ...")

    dataset = MultiModalSegmentXYDataset(
        imu_txt_path=IMU_TXT,
        mag_txt_path=MAG_TXT,
        odom_csv_path=ODOM_CSV,
        image_root=IMG_ROOT,
        imu_start=IMU_START, imu_end=IMU_END,
        mag_start=MAG_START, mag_end=MAG_END,
        odom_start=ODOM_START, odom_end=ODOM_END,
        img_start=IMG_START, img_end=IMG_END,
        window_size=SEQ_WINDOW_SIZE,
        image_size=256,
        imu_first_col=82,
        imu_num_cols=13,
        mag_cols=(0, 1, 2),
        return_extra=True,
    )

    N_total = len(dataset)
    train_size = int((1.0 - VAL_RATIO) * N_total)
    val_size = N_total - train_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    logger.info(f"[INFO] Dataset 总样本数={N_total}, train_size={train_size}, val_size={val_size}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

    # ---------- 2. 初始化 Gate-Residual 模型 ----------
    logger.info("[STEP] init ResidualGatedFusionXY_NoTransformer ...")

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

    # 只优化 requires_grad=True 的参数（关键：确保“某些层训练，某些层不训练”）
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    num_trainable = sum(p.numel() for p in trainable_params)
    num_total = sum(p.numel() for p in model.parameters())
    logger.info(f"[INFO] params: trainable={num_trainable/1e6:.3f}M / total={num_total/1e6:.3f}M")

    optimizer = optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)
    criterion = nn.SmoothL1Loss()

    # ---------- 3. 训练循环 ----------
    best_val_loss = float("inf")
    patience_counter = 0
    best_ckpt_path = os.path.join(CKPT_DIR, "best_model.pt")

    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.time()

        # ===== 3.1 Train =====
        model.train()
        tr_loss_sum, tr_n = 0.0, 0
        tr_l1_sum = torch.zeros(2, device=DEVICE)
        tr_rmse_sum = torch.zeros(2, device=DEVICE)
        tr_euclid_sum = torch.tensor(0.0, device=DEVICE)

        for batch in train_loader:
            seq, img, label, extra = batch
            seq = seq.to(DEVICE)      # [B,L,16]
            img = img.to(DEVICE)      # [B,3,H,W]
            label = label.to(DEVICE)
            xy = label[:, 0:2]        # [B,2]

            optimizer.zero_grad(set_to_none=True)

            pred = model(img, seq, mag_mode="full")  # 核心：门控 residual 融合
            sup_loss = criterion(pred, xy)

            sup_loss.backward()
            optimizer.step()

            B = seq.size(0)
            tr_loss_sum += float(sup_loss.item()) * B
            tr_n += B

            with torch.no_grad():
                l1, rmse, euclid = compute_xy_metrics(pred, xy)
                tr_l1_sum += l1 * B
                tr_rmse_sum += rmse * B
                tr_euclid_sum += euclid * B

        train_loss = tr_loss_sum / max(1, tr_n)
        tr_l1 = (tr_l1_sum / max(1, tr_n)).detach().cpu().tolist()
        tr_rmse = (tr_rmse_sum / max(1, tr_n)).detach().cpu().tolist()
        tr_euclid = (tr_euclid_sum / max(1, tr_n)).detach().cpu().item()

        # ===== 3.2 Validation =====
        model.eval()
        va_loss_sum, va_n = 0.0, 0
        va_l1_sum = torch.zeros(2, device=DEVICE)
        va_rmse_sum = torch.zeros(2, device=DEVICE)
        va_euclid_sum = torch.tensor(0.0, device=DEVICE)

        with torch.no_grad():
            for batch in val_loader:
                seq, img, label, extra = batch
                seq = seq.to(DEVICE)
                img = img.to(DEVICE)
                label = label.to(DEVICE)
                xy = label[:, 0:2]

                pred = model(img, seq, mag_mode="full")
                sup_loss = criterion(pred, xy)

                B = seq.size(0)
                va_loss_sum += float(sup_loss.item()) * B
                va_n += B

                l1, rmse, euclid = compute_xy_metrics(pred, xy)
                va_l1_sum += l1 * B
                va_rmse_sum += rmse * B
                va_euclid_sum += euclid * B

        val_loss = va_loss_sum / max(1, va_n)
        va_l1 = (va_l1_sum / max(1, va_n)).detach().cpu().tolist()
        va_rmse = (va_rmse_sum / max(1, va_n)).detach().cpu().tolist()
        va_euclid = (va_euclid_sum / max(1, va_n)).detach().cpu().item()

        scheduler.step(val_loss)

        # ===== 3.3 日志 & 早停 =====
        elapsed_epoch = time.time() - epoch_start
        elapsed_total = time.time() - start_time

        log_str = (
            f"[Epoch {epoch:04d}/{EPOCHS}] "
            f"train_loss={train_loss:.6f} "
            f"train_L1=({tr_l1[0]:.4f},{tr_l1[1]:.4f}) "
            f"train_RMSE=({tr_rmse[0]:.4f},{tr_rmse[1]:.4f}) "
            f"train_Euclid={tr_euclid:.4f} | "
            f"val_loss={val_loss:.6f} "
            f"val_L1=({va_l1[0]:.4f},{va_l1[1]:.4f}) "
            f"val_RMSE=({va_rmse[0]:.4f},{va_rmse[1]:.4f}) "
            f"val_Euclid={va_euclid:.4f} | "
            f"dt={elapsed_epoch:.1f}s total={elapsed_total/60:.1f}min"
        )
        logger.info(log_str)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            save_checkpoint(model, epoch, val_loss, best_ckpt_path)
            logger.info(f"[Epoch {epoch:04d}] val_loss 改善 -> {val_loss:.6f}，保存 best_model.")
        else:
            patience_counter += 1
            logger.info(f"[Epoch {epoch:04d}] val_loss 未提升，patience={patience_counter}/{PATIENCE}")

        if (epoch + 1) % SAVE_EVERY_N_EPOCHS == 0:
            save_pic = f"{epoch:04d}_model.pt"
            save_path = os.path.join(CKPT_DIR, save_pic)
            save_checkpoint(model, epoch, val_loss, save_path)

        if patience_counter >= PATIENCE:
            logger.info("[INFO] 触发早停，停止训练。")
            break

    logger.info(f"[INFO] 训练结束，best_val_loss={best_val_loss:.6f}")
    logger.info(f"[INFO] best_model: {best_ckpt_path}")


if __name__ == "__main__":
    main()
