#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import math
from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader, random_split

from utils import MultiModalSegmentXYDataset
from Models.swin_baseline import SwinXYRegressor  # 定义在 swin_baseline.py :contentReference[oaicite:3]{index=3}


# =========================
# 你只需要改这里
# =========================
CKPT_PATH = "./checkpoints/20260123_163436/magimu_mae_best.pt"  # 你的 Swin+MLP 最优 ckpt（名字可能不同）
DEVICE = "cuda"  # "cuda" or "cpu"

# 如果 CKPT 同目录下有 train_config.json，就会自动读取并复用 dataset/split/batch_size
CFG_PATH = None  # 不填则自动用: os.path.join(os.path.dirname(CKPT_PATH), "train_config.json")

# 如果你不想读 config（或 config 不存在），就在这里手动写 dataset 参数（需与融合评估保持一致）
FALLBACK_DATA = dict(
    IMU_TXT="./data/mag+imu/2026-01-14_22-12-36/output.txt",
    MAG_TXT="./data/mag+imu/2026-01-14_22-12-36/mag_serial.txt",
    ODOM_CSV="./data/mag+imu/2026-01-14_22-12-36/odom_path_data.csv",
    IMG_ROOT="./data/pics/20260114221132_fixed",

    # 强烈建议：这里用你融合评估时用的范围（否则不可比）
    # 例如你另一份脚本中常用：IMU/MAG 1960~13025 :contentReference[oaicite:4]{index=4}
    IMU_START=1960, IMU_END=13025,
    MAG_START=1960, MAG_END=13025,
    ODOM_START=363, ODOM_END=11428,
    IMG_START=2579, IMG_END=13644,

    SEQ_WINDOW_SIZE=100,
    IMAGE_SIZE=256,
    IMU_FIRST_COL=82,
    IMU_NUM_COLS=13,
    MAG_COLS=(0, 1, 2),
)

FALLBACK_TRAIN = dict(
    BATCH_SIZE=32,
    VAL_RATIO=0.2,
    SEED=42,
)


# -------------------------
# utils
# -------------------------
def load_json(path: str) -> Optional[dict]:
    if path and os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

def unwrap_state_dict(ckpt: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for k in ["mae_state_dict", "model_state_dict", "state_dict", "net", "model"]:
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k]
        # 直接就是 state_dict
        if all(torch.is_tensor(v) for v in ckpt.values()):
            return ckpt
    raise RuntimeError(f"Unrecognized ckpt format: {type(ckpt)}")

def strip_module(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if any(k.startswith("module.") for k in sd.keys()):
        return {k[len("module."):]: v for k, v in sd.items()}
    return sd


@torch.no_grad()
def eval_metrics(model, loader, device):
    model.eval()

    n = 0
    sum_l1_x = 0.0
    sum_l1_y = 0.0
    sum_mse_x = 0.0
    sum_mse_y = 0.0
    sum_euclid = 0.0
    preds = []
    gts = []
    for batch in loader:
        # dataset 返回: (seq, img, label, extra) :contentReference[oaicite:5]{index=5}
        seq, img, label, extra = batch
        img = img.to(device)
        label = label.to(device)
        gt = label[:, 0:2]  # xy，训练脚本也是这么取 :contentReference[oaicite:6]{index=6}

        pred = model(img)   # SwinXYRegressor forward: pred_xy [B,2] :contentReference[oaicite:7]{index=7}
        err = pred - gt

        l1 = err.abs()
        sum_l1_x += float(l1[:, 0].sum().item())
        sum_l1_y += float(l1[:, 1].sum().item())

        sum_mse_x += float((err[:, 0] ** 2).sum().item())
        sum_mse_y += float((err[:, 1] ** 2).sum().item())

        eu = torch.sqrt(err[:, 0] ** 2 + err[:, 1] ** 2)
        sum_euclid += float(eu.sum().item())

        n += gt.size(0)
        preds.append(pred.detach().cpu())
        gts.append(gt.detach().cpu())
        
        # print("gt_xy min/max:", gt.min(dim=0).values, gt.max(dim=0).values)
        # print("pred_xy min/max:", pred.min(dim=0).values, pred.max(dim=0).values)
    mean_l1_x = sum_l1_x / n
    mean_l1_y = sum_l1_y / n
    rmse_x = math.sqrt(sum_mse_x / n)
    rmse_y = math.sqrt(sum_mse_y / n)
    mean_euclid = sum_euclid / n
    preds = torch.cat(preds,0); gts = torch.cat(gts,0)
    print("pred std:", preds.std(0), "gt std:", gts.std(0))
    return dict(N=n, L1_x=mean_l1_x, L1_y=mean_l1_y, RMSE_x=rmse_x, RMSE_y=rmse_y, Euclid=mean_euclid)


def main():
    device = torch.device("cuda" if (DEVICE == "cuda" and torch.cuda.is_available()) else "cpu")
    print(f"[INFO] device={device}")

    cfg_path = CFG_PATH or os.path.join(os.path.dirname(CKPT_PATH), "train_config.json")
    cfg = load_json(cfg_path)

    # ---- dataset params
    if cfg is not None:
        data_cfg = cfg.get("data", {})
        train_cfg = cfg.get("train", {})
        seq_window = int(cfg.get("seq_window_size", FALLBACK_DATA["SEQ_WINDOW_SIZE"]))
        image_size = int(data_cfg.get("image_size", FALLBACK_DATA["IMAGE_SIZE"]))
        batch_size = int(train_cfg.get("batch_size", FALLBACK_TRAIN["BATCH_SIZE"]))
        val_ratio = float(train_cfg.get("val_ratio", FALLBACK_TRAIN["VAL_RATIO"]))
        seed = int(cfg.get("seed", FALLBACK_TRAIN["SEED"]))  # 你的脚本里 split 是 manual_seed(42) :contentReference[oaicite:8]{index=8}

        dataset = MultiModalSegmentXYDataset(
            imu_txt_path=data_cfg.get("imu_txt", FALLBACK_DATA["IMU_TXT"]),
            mag_txt_path=data_cfg.get("mag_txt", FALLBACK_DATA["MAG_TXT"]),
            odom_csv_path=data_cfg.get("odom_csv", FALLBACK_DATA["ODOM_CSV"]),
            image_root=data_cfg.get("img_root", FALLBACK_DATA["IMG_ROOT"]),
            imu_start=data_cfg.get("imu_start", FALLBACK_DATA["IMU_START"]),
            imu_end=data_cfg.get("imu_end", FALLBACK_DATA["IMU_END"]),
            mag_start=data_cfg.get("mag_start", FALLBACK_DATA["MAG_START"]),
            mag_end=data_cfg.get("mag_end", FALLBACK_DATA["MAG_END"]),
            odom_start=data_cfg.get("odom_start", FALLBACK_DATA["ODOM_START"]),
            odom_end=data_cfg.get("odom_end", FALLBACK_DATA["ODOM_END"]),
            img_start=data_cfg.get("img_start", FALLBACK_DATA["IMG_START"]),
            img_end=data_cfg.get("img_end", FALLBACK_DATA["IMG_END"]),
            window_size=seq_window,
            imu_first_col=int(data_cfg.get("imu_first_col", FALLBACK_DATA["IMU_FIRST_COL"])),
            imu_num_cols=int(data_cfg.get("imu_num_cols", FALLBACK_DATA["IMU_NUM_COLS"])),
            image_size=image_size,
            mag_cols=tuple(data_cfg.get("mag_cols", list(FALLBACK_DATA["MAG_COLS"]))),
            return_extra=True,
        )
    else:
        # fallback（一定要和融合评估用同一段数据，否则不可比）
        dataset = MultiModalSegmentXYDataset(
            imu_txt_path=FALLBACK_DATA["IMU_TXT"],
            mag_txt_path=FALLBACK_DATA["MAG_TXT"],
            odom_csv_path=FALLBACK_DATA["ODOM_CSV"],
            image_root=FALLBACK_DATA["IMG_ROOT"],
            imu_start=FALLBACK_DATA["IMU_START"], imu_end=FALLBACK_DATA["IMU_END"],
            mag_start=FALLBACK_DATA["MAG_START"], mag_end=FALLBACK_DATA["MAG_END"],
            odom_start=FALLBACK_DATA["ODOM_START"], odom_end=FALLBACK_DATA["ODOM_END"],
            img_start=FALLBACK_DATA["IMG_START"], img_end=FALLBACK_DATA["IMG_END"],
            window_size=FALLBACK_DATA["SEQ_WINDOW_SIZE"],
            imu_first_col=FALLBACK_DATA["IMU_FIRST_COL"],
            imu_num_cols=FALLBACK_DATA["IMU_NUM_COLS"],
            image_size=FALLBACK_DATA["IMAGE_SIZE"],
            mag_cols=FALLBACK_DATA["MAG_COLS"],
            return_extra=True,
        )
        batch_size = FALLBACK_TRAIN["BATCH_SIZE"]
        val_ratio = FALLBACK_TRAIN["VAL_RATIO"]
        seed = FALLBACK_TRAIN["SEED"]

    N = len(dataset)
    n_train = int((1.0 - val_ratio) * N)
    n_val = N - n_train
    train_set, val_set = random_split(dataset, [n_train, n_val],
                                      generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    print(f"[INFO] dataset N={N}, val N={len(val_set)} (val_ratio={val_ratio}, seed={seed})")

    # ---- model
    model = SwinXYRegressor().to(device)  # 默认 backbone: swinv2_base_window16_256.ms_in1k :contentReference[oaicite:9]{index=9}

    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    sd = strip_module(unwrap_state_dict(ckpt))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[OK] load ckpt: {CKPT_PATH}")
    print(f"     missing={len(missing)}, unexpected={len(unexpected)}")
    if isinstance(ckpt, dict):
        print(f"     epoch={ckpt.get('epoch', None)}  val_loss={ckpt.get('val_loss', None)}")

    # ---- eval
    m = eval_metrics(model, val_loader, device)
    print(f"[TEST-img] N={m['N']}  L1=({m['L1_x']:.4f},{m['L1_y']:.4f})  RMSE=({m['RMSE_x']:.4f},{m['RMSE_y']:.4f})  Euclid={m['Euclid']:.4f}")


if __name__ == "__main__":
    main()
