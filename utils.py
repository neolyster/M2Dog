#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
MultiModalSegmentXYDataset

功能：
- 从惯导 txt、磁力 txt、真值 odom CSV、图像目录中，
  只按用户给定的 “开始/结束 行号/序号” 截取一段数据。
- 在截取的片段上对齐长度（取四者的最小长度），
  然后用滑动窗口构造样本。
- 标签使用真值 odom 的 (x, y) 作为回归目标。

注意：
- 行号 / 序号采用 0-based 索引（第一行/第一张图是 0）。
- 传入的是“包含式区间”：start 和 end 都会被包含在截取范围内。
- 图像是按文件名最后一个 "_数字" 排序后的序号，
  比如 20260112215340_0.jpg → 序号 0。

使用示例（在训练脚本中）：
    from segmented_multimodal_xy_dataset import MultiModalSegmentXYDataset
    from torch.utils.data import DataLoader

    ds = MultiModalSegmentXYDataset(
        imu_txt_path="output.txt",
        mag_txt_path="mag_serial.txt",
        odom_csv_path="odom_path_data.csv",
        image_root="./images_10hz",
        imu_start=1000, imu_end=3000,
        mag_start=1005, mag_end=3005,
        odom_start=995, odom_end=2995,
        img_start=10, img_end=2010,
        window_size=10,
        imu_first_col=82,
        imu_num_cols=13,
        mag_cols=(0, 1, 2),
    )

    loader = DataLoader(ds, batch_size=64, shuffle=True)

    for seq, img, label_xy in loader:
        # seq: [B, L, C_feat]
        # img: [B, 3, H, W]
        # label_xy: [B, 2] (x, y)
        ...
"""

import os
import re
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


# ===================== 工具函数 =====================

def parse_txt_with_timestamp(txt_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    解析类似：
        "2025-12-22_21-36-57.832 -31442.27 15048.38 28991.49 ..."
    的 txt 文件。

    返回：
        time_strs: [N]，dtype=object
        values:    [N, D]，float32
    """
    time_strs: List[str] = []
    values: List[List[float]] = []

    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            tstr = parts[0]
            try:
                vals = [float(x) for x in parts[1:]]
            except ValueError:
                # 有异常行就跳过
                continue
            time_strs.append(tstr)
            values.append(vals)

    if not values:
        raise RuntimeError(f"[ERROR] 文件 {txt_path} 中没有解析到有效数值行。")

    time_arr = np.array(time_strs, dtype=object)        # [N]
    vals_arr = np.asarray(values, dtype=np.float32)     # [N, D]
    return time_arr, vals_arr


def list_images_sorted_by_index(image_root: str,
                                image_ext: str = ".jpg") -> List[str]:
    """
    遍历 image_root 下所有图像文件，按文件名最后 "_数字" 排序。

    示例：
        20260112215340_0.jpg   -> index=0
        abcd_37.jpg           -> index=37

    匹配规则：文件名中最后一个 "_" 后面到 "." 前的必须是纯数字。
    """
    pattern = re.compile(r"_(\d+)\.[^.]+$")  # 匹配最后 "_" 后的一串数字

    items: List[Tuple[int, str]] = []
    for fname in os.listdir(image_root):
        if not fname.lower().endswith(image_ext.lower()):
            continue
        m = pattern.search(fname)
        if not m:
            # 不符合 "*_idx.jpg" 格式的跳过
            continue
        idx = int(m.group(1))
        full_path = os.path.join(image_root, fname)
        items.append((idx, full_path))

    if not items:
        raise RuntimeError(
            f"[ERROR] 在 {image_root} 中没有找到匹配 '*_数字{image_ext}' 的图像文件。"
        )

    items.sort(key=lambda x: x[0])  # 按数字排序
    img_paths = [p for _, p in items]
    return img_paths



# ===================== 主 Dataset =====================

class MultiModalSegmentXYDataset(Dataset):
    """
    多模态分段 Dataset（惯导 + 磁场 + 真值 + 图像），
    通过 8 个“开始/结束”参数，控制每个文件读取的行号/序号。

    - 惯导：只读 [imu_start, imu_end] 行（含）
    - 磁场：只读 [mag_start, mag_end] 行（含）
    - 真值：只读 [odom_start, odom_end] 行（含）
    - 图像：按 "_数字" 排序后，只取 [img_start, img_end] 序号（含）

    然后对四个片段再对齐长度（取它们的 min 长度），
    基于这个对齐后的段进行滑动窗口：
        窗口中心 center 从 (L-1) 到 N_seg-1
        seq = [center-L+1 : center] 上的特征
        label_xy = (x[center], y[center])
    """

    def __init__(
        self,
        imu_txt_path: str,
        mag_txt_path: str,
        odom_csv_path: str,
        image_root: Optional[str],
        # 8 个关键输入：开始/结束 行号/序号（0-based，包含 end）
        imu_start: int,
        imu_end: int,
        mag_start: int,
        mag_end: int,
        odom_start: int,
        odom_end: int,
        img_start: int,
        img_end: int,
        # 其它参数
        window_size: int = 10,
        imu_first_col: int = 82,
        imu_num_cols: int = 13,
        mag_cols: Tuple[int, int, int] = (0, 1, 2),
        image_size: int = 224,
        return_extra: bool = False,
        image_normalize: bool = True,
    ):
        super().__init__()

        self.window_size = int(window_size)
        self.return_extra = return_extra

        # ---------- 1. 读取惯导 & 磁场，按行号截取 ----------
        imu_times, imu_vals_all = parse_txt_with_timestamp(imu_txt_path)
        mag_times, mag_vals_all = parse_txt_with_timestamp(mag_txt_path)

        N_imu_all = imu_vals_all.shape[0]
        N_mag_all = mag_vals_all.shape[0]

        # 行号合法性检查（0-based，包含 end）
        if not (0 <= imu_start <= imu_end < N_imu_all):
            raise RuntimeError(
                f"[ERROR] imu_start/imu_end 不合法：imu_start={imu_start}, imu_end={imu_end}, "
                f"N_imu_all={N_imu_all}"
            )
        if not (0 <= mag_start <= mag_end < N_mag_all):
            raise RuntimeError(
                f"[ERROR] mag_start/mag_end 不合法：mag_start={mag_start}, mag_end={mag_end}, "
                f"N_mag_all={N_mag_all}"
            )

        imu_vals_seg = imu_vals_all[imu_start: imu_end + 1, :]
        mag_vals_seg = mag_vals_all[mag_start: mag_end + 1, :]/30000    

        N_imu_seg = imu_vals_seg.shape[0]
        N_mag_seg = mag_vals_seg.shape[0]

        # ---------- 2. 读取真值 ODOM，按行号截取 ----------
        odom_df_all = pd.read_csv(odom_csv_path)
        if not {"x", "y"}.issubset(odom_df_all.columns):
            raise RuntimeError("[ERROR] odom CSV 中缺少 x, y 列。")

        N_odom_all = len(odom_df_all)
        if not (0 <= odom_start <= odom_end < N_odom_all):
            raise RuntimeError(
                f"[ERROR] odom_start/odom_end 不合法：odom_start={odom_start}, odom_end={odom_end}, "
                f"N_odom_all={N_odom_all}"
            )

        odom_seg = odom_df_all.iloc[odom_start: odom_end + 1].reset_index(drop=True)
        x_seg = odom_seg["x"].values.astype(np.float32)
        y_seg = odom_seg["y"].values.astype(np.float32)
        N_odom_seg = len(x_seg)

        # ---------- 3. 读取图像，按序号截取 ----------
        self.img_paths: Optional[List[str]] = None
        self.img_transform = None

        if image_root is not None:
            img_paths_all = list_images_sorted_by_index(image_root=image_root, image_ext=".jpg")
            N_img_all = len(img_paths_all)
            if not (0 <= img_start <= img_end < N_img_all):
                raise RuntimeError(
                    f"[ERROR] img_start/img_end 不合法：img_start={img_start}, img_end={img_end}, "
                    f"N_img_all={N_img_all}"
                )
            img_paths_seg = img_paths_all[img_start: img_end + 1]
            N_img_seg = len(img_paths_seg)
        else:
            img_paths_seg = None
            N_img_seg = float("inf")  # 不参与 min 约束

        print(f"[INFO] 片段长度：N_imu_seg={N_imu_seg}, N_mag_seg={N_mag_seg}, "
              f"N_odom_seg={N_odom_seg}, N_img_seg={N_img_seg if image_root is not None else 'N/A'}")

        # ---------- 4. 在“截取片段内部”再对齐长度 ----------
        # 统一使用片段内部的最小长度
        N_seg = min(N_imu_seg, N_mag_seg, N_odom_seg, N_img_seg if image_root is not None else N_odom_seg)

        if N_seg <= self.window_size:
            raise RuntimeError(
                f"[ERROR] 片段对齐后的长度 N_seg={N_seg} <= window_size={self.window_size}"
            )

        # 截取前 N_seg 行 / 序号
        imu_vals_seg = imu_vals_seg[:N_seg, :]
        mag_vals_seg = mag_vals_seg[:N_seg, :]
        x_seg = x_seg[:N_seg]
        y_seg = y_seg[:N_seg]
        if img_paths_seg is not None:
            img_paths_seg = img_paths_seg[:N_seg]

        # ---------- 5. 提取特征（磁场 + IMU） ----------
        if imu_first_col + imu_num_cols > imu_vals_seg.shape[1]:
            raise RuntimeError(
                f"[ERROR] IMU 列数不足：imu_vals_seg.shape[1]={imu_vals_seg.shape[1]}, "
                f"imu_first_col={imu_first_col}, imu_num_cols={imu_num_cols}"
            )
        imu_feat = imu_vals_seg[:, imu_first_col: imu_first_col + imu_num_cols]  # [N_seg, imu_num_cols]

        m0, m1, m2 = mag_cols
        if max(mag_cols) >= mag_vals_seg.shape[1]:
            raise RuntimeError(
                f"[ERROR] MAG 列数不足：mag_vals_seg.shape[1]={mag_vals_seg.shape[1]}, mag_cols={mag_cols}"
            )
        mag_feat = mag_vals_seg[:, [m0, m1, m2]]  # [N_seg, 3]

        feats = np.concatenate([mag_feat, imu_feat], axis=1)  # [N_seg, C_feat]
        self.feats = feats.astype(np.float32)
        self.C_feat = self.feats.shape[1]
        self.N_seg = N_seg

        self.x = x_seg
        self.y = y_seg

        print(f"[INFO] 对齐后的片段长度 N_seg={self.N_seg}, C_feat={self.C_feat}")

        # ---------- 6. 图像 transform ----------
        if img_paths_seg is not None:
            self.img_paths = img_paths_seg
            tfms = [
                T.Resize((image_size, image_size)),
                T.ToTensor(),
            ]
            if image_normalize:
                tfms.append(T.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ))
            self.img_transform = T.Compose(tfms)
        else:
            self.img_paths = None

        # ---------- 7. 窗口中心索引 ----------
        # 我们在“片段内部”使用局部索引 0..N_seg-1
        # 合法中心：center ∈ [window_size-1, N_seg-1]
        centers = list(range(self.window_size - 1, self.N_seg))
        self.center_indices = np.array(centers, dtype=np.int64)
        print(f"[INFO] 有效窗口样本数 = {len(self.center_indices)}")

    def __len__(self) -> int:
        return len(self.center_indices)

    def __getitem__(self, idx: int):
        center = int(self.center_indices[idx])
        L = self.window_size
        start = center - L + 1
        end = center + 1  # python 切片右开区间

        # 1) 序列特征 [L, C_feat]
        seq = self.feats[start:end, :]
        seq_tensor = torch.from_numpy(seq)  # float32

        # 2) 标签 (x, y)
        x = float(self.x[center])
        y = float(self.y[center])
        label_xy = torch.tensor([x, y], dtype=torch.float32)

        # 3) 图像（如有）
        img_tensor = None
        img_path = None
        if self.img_paths is not None:
            img_path = self.img_paths[center]
            # img = Image.open(img_path).convert("RGB")
            try:
                img = Image.open(img_path).convert("RGB")
            except Exception as e:
                import os
                size = os.path.getsize(img_path) if os.path.exists(img_path) else -1
                print(f"[BAD IMG] idx={idx} path={img_path} size={size} err={repr(e)}")
                raise
            img_tensor = self.img_transform(img)

        if not self.return_extra:
            if img_tensor is None:
                return seq_tensor, label_xy
            else:
                return seq_tensor, img_tensor, label_xy

        # 4) 额外信息（可选）
        extra: Dict[str, Any] = {
            "center_local_index": center,
            "window_start_local": start,
            "window_end_local": end - 1,
        }
        if img_path is not None:
            extra["img_path"] = img_path

        if img_tensor is None:
            return seq_tensor, label_xy, extra
        else:
            return seq_tensor, img_tensor, label_xy, extra


# ===================== 自测入口 =====================

if __name__ == "__main__":
    """
    按需修改下面的路径和 8 个索引，直接运行：
        python segmented_multimodal_xy_dataset.py
    看看打印出来的长度和 sample 形状是否正常。
    """
    imu_path = "./data/mag+imu/20260304/output.txt"
    mag_path = "./data/mag+imu/20260304/mag_serial.txt"
    odom_path = "./data/mag+imu/20260304/0304标签_beijing_xyz.csv"
    img_root = "./data/pics/20260304223411_padded_10hz_v2"

    # 下面这些数字你可以改成你自己想要的行号/序号（0-based，包含 end）
    ds = MultiModalSegmentXYDataset(
        imu_txt_path=imu_path,
        mag_txt_path=mag_path,
        odom_csv_path=odom_path,
        image_root=img_root,
        imu_start=3998, imu_end=22941,
        mag_start=3998, mag_end=22941,
        odom_start=1, odom_end=18944,
        img_start=3240, img_end=22183,
        window_size=10,
        imu_first_col=82,
        imu_num_cols=13,
        mag_cols=(0, 1, 2),
        return_extra=True,
    )

    print(f"[TEST] Dataset size = {len(ds)}")
    sample = ds[0]
    if len(sample) == 3:
        seq0, label0, extra0 = sample
        print(f"[TEST] seq.shape={seq0.shape}, label_xy={label0}, extra={extra0}")
    else:
        seq0, img0, label0, extra0 = sample
        print(f"[TEST] seq.shape={seq0.shape}, img.shape={img0.shape}, "
              f"label_xy={label0}, extra={extra0}")
