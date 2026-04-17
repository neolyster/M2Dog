#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import time
import json
import logging

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from utils import MultiModalSegmentXYDataset   # 你工程里已有的dataset
from Models.mag_imu_mae_signal import MagImuSignalMAE

# ===================== 手动配置（你改这里） =====================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

imu_path  = "./data/mag+imu/20260304/output.txt"
mag_path  = "./data/mag+imu/20260304/mag_serial.txt"
odom_path = "./data/mag+imu/20260304/0304标签_beijing_xyz.csv"
img_root  = None

# --- 日志 & 模型保存 ---
current_date = time.strftime('%Y%m%d_%H%M%S')
LOG_DIR = f'./checkpoints/{current_date}'
CKPT_DIR = f'./checkpoints/{current_date}'
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

log_filename = os.path.join(LOG_DIR, f"train_{time.strftime('%Y%m%d_%H%M%S')}.log")
logging.basicConfig(
    filename=log_filename,
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger()
logger.addHandler(logging.StreamHandler())  # 同时打印到终端

# 行号范围（你说你会给开始结束）
imu_start, imu_end   = 3998, 22941
mag_start, mag_end   = 3998, 22941
odom_start, odom_end = 1, 18944
img_start, img_end   = 3240, 22183

# MAE用的序列长度（非常关键：不要太短）
SEQ_WINDOW_SIZE = 200   # 建议>=100；10Hz下200=20秒

# patch设置
PATCH_SIZE = 10
PATCH_STRIDE = 5

IN_CHANNELS = 16        # 3mag + 13imu
TOKEN_DIM = 128

MASK_RATIO = 0.75
ENC_DIM = 256
DEC_DIM = 256
ENC_LAYERS = 4
DEC_LAYERS = 2
HEADS = 4
MAX_TOKENS = 512

BATCH_SIZE = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 10000
VAL_RATIO = 0.2
PATIENCE = 50

# ===============================================================


def save_checkpoint(payload: dict, path: str, logger: logging.Logger):
    torch.save(payload, path)
    logger.info(f"[INFO] Saved checkpoint: {path}")


def main():
    # ---------- 0) 输出目录 ----------
    # current_date = time.strftime("%Y%m%d_%H%M%S")
    # checkpoint_dir = f"./checkpoints/{current_date}"
    # os.makedirs(checkpoint_dir, exist_ok=True)

    # # ---------- 1) 日志 ----------
    # log_path = os.path.join(checkpoint_dir, "train.log")
    # logging.basicConfig(
    #     filename=log_path,
    #     level=logging.INFO,
    #     format="%(asctime)s - %(levelname)s - %(message)s"
    # )
    # logger = logging.getLogger("train")
    # logger.addHandler(logging.StreamHandler())

    logger.info(f"[INFO] DEVICE={DEVICE}, cuda={torch.cuda.is_available()}")
    logger.info(f"[INFO] checkpoint_dir={CKPT_DIR}")

    # ---------- 2) 保存 train_config.json（你要求的参数快照） ----------
    train_cfg = {
        "data": {
            "imu_txt": imu_path,
            "mag_txt": mag_path,
            "odom_csv": odom_path,
            "img_root": img_root,
            "imu_start": imu_start, "imu_end": imu_end,
            "mag_start": mag_start, "mag_end": mag_end,
            "odom_start": odom_start, "odom_end": odom_end,
            "img_start": img_start, "img_end": img_end,
            "imu_first_col": 82,
            "imu_num_cols": 13,
            "mag_cols": [0, 1, 2],
            "window_size": SEQ_WINDOW_SIZE,
        },
        "mae": {
            "patch_size": PATCH_SIZE,
            "patch_stride": PATCH_STRIDE,
            "in_channels": IN_CHANNELS,
            "token_dim": TOKEN_DIM,
            "mask_ratio": MASK_RATIO,
            "encoder_dim": ENC_DIM,
            "decoder_dim": DEC_DIM,
            "encoder_layers": ENC_LAYERS,
            "decoder_layers": DEC_LAYERS,
            "num_heads": HEADS,
            "max_tokens": MAX_TOKENS,
        },
        "train": {
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "epochs": EPOCHS,
            "val_ratio": VAL_RATIO,
            "patience": PATIENCE,
        }
    }
    cfg_path = os.path.join(CKPT_DIR, "train_config.json")
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(train_cfg, f, ensure_ascii=False, indent=2)
    logger.info(f"[INFO] Saved config: {cfg_path}")

    # ---------- 3) Dataset ----------
    dataset = MultiModalSegmentXYDataset(
        imu_txt_path=imu_path,
        mag_txt_path=mag_path,
        odom_csv_path=odom_path,
        image_root=img_root,

        imu_start=imu_start, imu_end=imu_end,
        mag_start=mag_start, mag_end=mag_end,
        odom_start=odom_start, odom_end=odom_end,
        img_start=img_start, img_end=img_end,

        window_size=SEQ_WINDOW_SIZE,
        imu_first_col=82,
        imu_num_cols=13,
        mag_cols=(0, 1, 2),
        return_extra=False,
    )

    logger.info(f"[INFO] dataset windows={len(dataset)}")

    N = len(dataset)
    train_size = int((1.0 - VAL_RATIO) * N)
    val_size = N - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size],
                                    generator=torch.Generator().manual_seed(42))
    logger.info(f"[INFO] train_size={train_size}, val_size={val_size}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

    # ---------- 4) Model ----------
    model = MagImuSignalMAE(
        patch_size=PATCH_SIZE,
        stride=PATCH_STRIDE,
        in_channels=IN_CHANNELS,
        token_dim=TOKEN_DIM,
        encoder_dim=ENC_DIM,
        decoder_dim=DEC_DIM,
        encoder_layers=ENC_LAYERS,
        decoder_layers=DEC_LAYERS,
        num_heads=HEADS,
        mask_ratio=MASK_RATIO,
        max_tokens=MAX_TOKENS,
    ).to(DEVICE)

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)

    # ---------- 5) Train ----------
    best_val = 1e18
    patience = 0
    best_path = os.path.join(CKPT_DIR, "best_model.pt")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        tr_loss = 0.0
        tr_n = 0

        for seq, _xy in train_loader:
            # seq: [B, L, C_feat]
            seq = seq.to(DEVICE)

            # 取前16维：3mag + 13imu
            x = seq[..., 0:16].float()

            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = out.loss
            loss.backward()
            optimizer.step()

            tr_loss += loss.item() * x.size(0)
            tr_n += x.size(0)

        tr_loss = tr_loss / max(1, tr_n)

        model.eval()
        va_loss = 0.0
        va_n = 0
        with torch.no_grad():
            for seq, _xy in val_loader:
                seq = seq.to(DEVICE)
                x = seq[..., 0:16].float()
                out = model(x)
                loss = out.loss
                va_loss += loss.item() * x.size(0)
                va_n += x.size(0)
        va_loss = va_loss / max(1, va_n)

        scheduler.step(va_loss)

        logger.info(f"[Epoch {epoch:04d}] train_loss={tr_loss:.6f}  val_loss={va_loss:.6f}")

        # save best
        if va_loss < best_val:
            best_val = va_loss
            patience = 0
            payload = {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_loss": va_loss,
            }
            save_checkpoint(payload, best_path, logger)
        else:
            patience += 1
            if patience >= PATIENCE:
                logger.info("[INFO] Early stop triggered.")
                break

    logger.info(f"[INFO] done. best_val={best_val:.6f}, best_path={best_path}")


if __name__ == "__main__":
    main()
