#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
MAE signal-level 重建可视化脚本（仅画磁场前三维，并且三轴分开画）

功能：
- 从 RUN_DIR 中读取：
    - train_config.json
    - bestmodel.pt
- 构建与训练一致的 Dataset
- 随机取一个样本窗口，跑 MAE forward
- 优先挑选若干个 masked patch
- 对每个 patch：分别画 MagX/MagY/MagZ 三张子图（GT vs Recon）
- 远程环境不弹窗，保存 PNG 到 RUN_DIR/viz_recon/

注意：
1) 你可能需要按工程实际情况修改 Dataset 的 import 行：
   from utils import MultiModalSegmentXYDataset
2) 本脚本假设 Dataset 返回的 seq 中，前 16 维就是 (mag3 + imu13)，并且磁场在 0:3。
   如果你的 seq 不是这个排列，请在 _preprocess_x() 中改索引。
"""

import os
import json
import random
import numpy as np

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Models.mag_imu_mae_signal import MagImuSignalMAE

# TODO: 按你工程结构修改这一行
from utils import MultiModalSegmentXYDataset


# =========================
# 手动指定：训练输出目录
# =========================
RUN_DIR = "./checkpoints/20260119_221603"  # 改成你的目录（含 bestmodel.pt / train_config.json）
CKPT_PATH = os.path.join(RUN_DIR, "bestmodel.pt")
CFG_PATH  = os.path.join(RUN_DIR, "train_config.json")

OUT_DIR = os.path.join(RUN_DIR, "viz_recon")
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_cfg(cfg_path: str) -> dict:
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _build_dataset(cfg: dict):
    d = cfg["data"]
    ds = MultiModalSegmentXYDataset(
        imu_txt_path=d["imu_txt"],
        mag_txt_path=d["mag_txt"],
        odom_csv_path=d["odom_csv"],
        image_root=d.get("img_root", None),

        imu_start=d["imu_start"], imu_end=d["imu_end"],
        mag_start=d["mag_start"], mag_end=d["mag_end"],
        odom_start=d["odom_start"], odom_end=d["odom_end"],
        img_start=d.get("img_start", 0), img_end=d.get("img_end", 10**18),

        window_size=d["window_size"],
        imu_first_col=d.get("imu_first_col", 82),
        imu_num_cols=d.get("imu_num_cols", 13),
        mag_cols=tuple(d.get("mag_cols", (0, 1, 2))),
        return_extra=False,
    )
    return ds


def _build_model(cfg: dict):
    m = cfg["mae"]
    model = MagImuSignalMAE(
        patch_size=m["patch_size"],
        stride=m["patch_stride"],
        in_channels=m["in_channels"],
        token_dim=m["token_dim"],
        encoder_dim=m["encoder_dim"],
        decoder_dim=m["decoder_dim"],
        encoder_layers=m["encoder_layers"],
        decoder_layers=m["decoder_layers"],
        num_heads=m["num_heads"],
        mask_ratio=m["mask_ratio"],
        max_tokens=m["max_tokens"],
    )
    return model


def _preprocess_x(seq: torch.Tensor) -> torch.Tensor:
    """
    seq: [L, C_total] 或 [B, L, C_total]
    返回：x [B, L, 16] 用于 MAE（3mag + 13imu）
    处理：
      - 磁场三轴除以 30000
      - nan_to_num
      - batch+time 维度做 per-channel z-score
      - clamp
    """
    if seq.dim() == 2:
        seq = seq.unsqueeze(0)  # [1,L,C]

    x = seq[..., 0:16].float()          # [B,L,16]：与训练脚本保持一致
    # x[..., 0:3] = x[..., 0:3] / 30000.0 # 仅磁场三轴缩放

    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    eps = 1e-6
    mu = x.mean(dim=(0, 1), keepdim=True)
    sd = x.std(dim=(0, 1), keepdim=True)
    x = (x - mu) / (sd + eps)

    x = x.clamp(-10.0, 10.0)
    return x


def plot_mag_patch_3rows(fig, total_rows, row_base, gt_patch, pred_patch, title_prefix):
    """
    gt_patch/pred_patch: [patch_size, 16]
    只画磁场三轴 (0,1,2)，每个轴单独一张子图。
    """
    T = gt_patch.shape[0]
    t = np.arange(T)
    names = ["Mag X (c0)", "Mag Y (c1)", "Mag Z (c2)"]

    for k, c in enumerate([0, 1, 2]):
        ax = fig.add_subplot(total_rows, 1, row_base + k + 1)
        ax.plot(t, gt_patch[:, c], label="GT")
        ax.plot(t, pred_patch[:, c], linestyle="--", label="Recon")
        ax.set_title(f"{title_prefix} | {names[k]}")
        ax.set_xlabel("within-patch time index")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)


def main():
    assert os.path.exists(CKPT_PATH), f"missing ckpt: {CKPT_PATH}"
    assert os.path.exists(CFG_PATH), f"missing config: {CFG_PATH}"

    cfg = _load_cfg(CFG_PATH)
    ds = _build_dataset(cfg)
    print("[INFO] dataset windows:", len(ds))

    model = _build_model(cfg).to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    # 选一个样本（你也可以固定 idx）
    idx = random.randint(0, len(ds) - 1)
    seq, xy = ds[idx]  # seq: [L, C_total]
    x = _preprocess_x(seq).to(DEVICE)  # [1,L,16]

    with torch.no_grad():
        out = model(x)

    patch_raw = out.patch_raw[0].cpu().numpy()    # [N,P]
    pred_patch = out.pred_patch[0].cpu().numpy()  # [N,P]
    mask = out.mask[0].cpu().numpy()              # [N] True=masked

    patch_size = cfg["mae"]["patch_size"]
    C = cfg["mae"]["in_channels"]
    N = patch_raw.shape[0]

    masked_ids = np.where(mask)[0].tolist()
    kept_ids = np.where(~mask)[0].tolist()
    print(f"[INFO] sample idx={idx}, N_tokens={N}, masked={len(masked_ids)}, kept={len(kept_ids)}")
    print("[INFO] loss =", float(out.loss.item()))

    # 优先挑 masked patches 展示
    n_show = min(6, len(masked_ids)) if len(masked_ids) > 0 else min(6, N)
    show_ids = masked_ids[:n_show] if len(masked_ids) > 0 else list(range(n_show))

    # 每个 patch 画 3 行（磁场三轴）
    total_rows = n_show * 3
    fig = plt.figure(figsize=(10, 2.2 * total_rows), dpi=160)

    for i, pid in enumerate(show_ids):
        gt = patch_raw[pid].reshape(patch_size, C)    # [patch_size,16]
        pr = pred_patch[pid].reshape(patch_size, C)   # [patch_size,16]

        tag = "MASKED" if mask[pid] else "VISIBLE"
        title_prefix = f"Patch {pid}/{N-1} [{tag}] (sample idx={idx})"

        row_base = i * 3
        plot_mag_patch_3rows(fig, total_rows, row_base, gt, pr, title_prefix)

    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, f"mae_recon_mag3_idx{idx}.png")
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print("[INFO] saved:", out_png)

    # 可选：保存 npz 方便你二次分析
    out_npz = os.path.join(OUT_DIR, f"mae_recon_mag3_idx{idx}.npz")
    np.savez(
        out_npz,
        patch_raw=patch_raw,
        pred_patch=pred_patch,
        mask=mask,
        show_ids=np.array(show_ids, dtype=np.int64),
    )
    print("[INFO] saved:", out_npz)


if __name__ == "__main__":
    main()
