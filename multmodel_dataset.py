#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
MultiModalMagImuImageDataset

功能：
  - 读取 imu(txt) + mag(txt)，按时间戳对齐，拼成 [N, C_feat] 的时间序列
  - 读取 image_labels.csv（filename,label,segment）
  - 用图像时间戳在时间序列中找到最近的一个时刻作为窗口中心，截取长度为 window_size 的序列
  - 返回 (seq, image, label)，其中：
        seq:   [L, C_feat] 的 Tensor（如 [10, 16]）
        image: [3, H, W] 的 Tensor（由 transform 决定）
        label: 标量 Long Tensor

假设：
  - imu_txt 每行格式： "YYYY-MM-DD_HH-MM-SS.mmm  v1 v2 ... vM"
  - mag_txt 每行格式： 同上，数值列数不同无所谓
  - image_labels.csv 至少包含： filename, label
      * filename 如 "20251222213844.jpg"
      * label 为整数类别，未标注可为 -1（可选择 drop_unlabeled=True 时丢弃）
"""

import os
from datetime import datetime
from typing import Sequence, Tuple, List, Dict, Any, Optional

import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset


# ===================== 时间解析函数 =====================

def parse_sensor_time_str(t_str: str) -> float:
    """
    将 txt 第一列里的 'YYYY-MM-DD_HH-MM-SS.mmm' 转为 Unix 时间戳（秒）

    例如: '2025-12-22_21-36-57.832'
    """
    from datetime import datetime
    try:
        dt = datetime.strptime(t_str, "%Y-%m-%d_%H-%M-%S.%f")
    except ValueError:
        dt = datetime.strptime(t_str, "%Y-%m-%d_%H-%M-%S")
    return dt.timestamp()


def parse_image_filename_ts(fname: str) -> float:
    """
    将图像文件名中的 'YYYYMMDDHHMMSS' 转为 Unix 时间戳（秒）

    例如: '20251222213844.jpg'
    """
    base = os.path.splitext(os.path.basename(fname))[0]  # 去掉扩展名
    dt = datetime.strptime(base, "%Y%m%d%H%M%S")
    return dt.timestamp()


# ===================== 文本时间序列读取工具 =====================

def load_txt_time_series(txt_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    读取类似：
      2025-12-22_21-36-57.832  v1 v2 v3 ...
    的 txt 文件。

    返回：
      time_strs: [N] str 数组
      t_arr:     [N] float 时间戳（秒）
      vals:      [N, M] float32 数值矩阵
    """
    raw_time: List[str] = []
    raw_vals: List[List[float]] = []

    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            raw_time.append(parts[0])
            if len(parts) > 1:
                vals = [float(x) for x in parts[1:]]
            else:
                vals = []
            raw_vals.append(vals)

    time_strs = np.array(raw_time, dtype=str)
    t_arr = np.array([parse_sensor_time_str(s) for s in time_strs], dtype=float)
    vals = np.array(raw_vals, dtype=np.float32)  # [N, M]

    # 按时间排序（以防有乱序）
    order = np.argsort(t_arr)
    time_strs = time_strs[order]
    t_arr = t_arr[order]
    vals = vals[order]

    return time_strs, t_arr, vals


# ===================== 主 Dataset =====================

class MultiModalMagImuImageDataset(Dataset):
    """
    多模态 Dataset：mag+IMU 序列 + 图像 + label

    Parameters
    ----------
    imu_txt_path : str
        imu 原始 txt（如 output.txt）
    mag_txt_path : str
        磁场 txt（如 mag_serial.txt）
    image_root : str
        图像所在目录（里面有 2025xxxxxx.jpg）
    image_label_csv : str
        image_labels.csv，至少包含列： filename, label
    imu_first_col : int
        在 imu 数值列中，惯导/IMU 起始列索引（相对于数值部分，从 0 开始）
    imu_num_cols : int
        惯导/IMU 使用的列数
    mag_cols : Sequence[int]
        在 mag 数值列中，使用的列索引（相对于数值部分，从 0 开始），默认 (0,1,2)
    window_size : int
        时间序列窗口长度 L
    drop_unlabeled : bool
        是否丢弃 label < 0 的样本
    max_time_diff : float
        图像时间与传感器时间允许的最大差值（秒）；超出则丢弃该图像
    img_transform : callable or None
        作用于 PIL.Image -> Tensor 的变换（如 torchvision.transforms）
    to_tensor : bool
        是否将序列转为 torch.Tensor
    """

    def __init__(
        self,
        imu_txt_path: str,
        mag_txt_path: str,
        image_root: str,
        image_label_csv: str,
        imu_first_col: int,
        imu_num_cols: int,
        mag_cols: Sequence[int] = (0, 1, 2),
        window_size: int = 10,
        drop_unlabeled: bool = True,
        max_time_diff: float = 0.2,
        img_transform: Optional[Any] = None,
        to_tensor: bool = True,
    ):
        super().__init__()

        self.window_size = window_size
        self.img_transform = img_transform
        self.to_tensor = to_tensor
        self.image_root = image_root

        # ---------- 1. 读取 imu / mag 并按时间戳对齐 ----------
        imu_time_strs, imu_t_arr, imu_vals = load_txt_time_series(imu_txt_path)
        mag_time_strs, mag_t_arr, mag_vals = load_txt_time_series(mag_txt_path)

        # 建立 time_str -> index 映射
        imu_index_map = {s: i for i, s in enumerate(imu_time_strs)}
        mag_index_map = {s: i for i, s in enumerate(mag_time_strs)}

        # 共同时间戳的交集（保证中间对齐，头尾不一致的会被丢掉）
        common_times = sorted(
            set(imu_index_map.keys()) & set(mag_index_map.keys()),
            key=lambda s: parse_sensor_time_str(s),
        )

        if len(common_times) == 0:
            raise RuntimeError("imu_txt 和 mag_txt 没有共同的时间戳，无法对齐。")

        feat_list: List[np.ndarray] = []
        t_list: List[float] = []
        time_str_list: List[str] = []

        mag_cols = list(mag_cols)

        for s in common_times:
            i_imu = imu_index_map[s]
            i_mag = mag_index_map[s]

            imu_row = imu_vals[i_imu]
            mag_row = mag_vals[i_mag]

            # 选取 IMU 特征
            if imu_first_col < 0 or imu_first_col + imu_num_cols > imu_row.shape[0]:
                raise ValueError(
                    f"IMU 列选择越界: imu_first_col={imu_first_col}, imu_num_cols={imu_num_cols}, "
                    f"实际列数={imu_row.shape[0]}"
                )
            imu_feat = imu_row[imu_first_col: imu_first_col + imu_num_cols]  # [imu_num_cols]

            # 选取 MAG 特征
            if any(c < 0 or c >= mag_row.shape[0] for c in mag_cols):
                raise ValueError(
                    f"MAG 列选择越界: mag_cols={mag_cols}, 实际列数={mag_row.shape[0]}"
                )
            mag_feat = mag_row[mag_cols]  # [len(mag_cols)]

            feat = np.concatenate([mag_feat, imu_feat], axis=-1)  # [C_feat]
            feat_list.append(feat)
            t_list.append(parse_sensor_time_str(s))
            time_str_list.append(s)

        self.t_arr = np.array(t_list, dtype=float)              # [N_seq]
        self.time_strs = np.array(time_str_list, dtype=str)     # [N_seq]
        self.feats = np.stack(feat_list, axis=0).astype(np.float32)  # [N_seq, C_feat]

        # ---------- 2. 读取图像标签 CSV ----------
        df = pd.read_csv(image_label_csv)
        if "filename" not in df.columns or "label" not in df.columns:
            raise ValueError("image_label_csv 必须至少包含 'filename' 和 'label' 列。")

        # ---------- 3. 为每张图像寻找最近的时间点，并构建样本 ----------
        samples: List[Dict[str, Any]] = []

        for _, row in df.iterrows():
            fname = str(row["filename"])
            label = int(row["label"])

            if drop_unlabeled and label < 0:
                continue

            img_path = os.path.join(image_root, fname)
            if not os.path.isfile(img_path):
                # 图片不存在，跳过
                continue

            t_img = parse_image_filename_ts(fname)

            # 在 self.t_arr 中找到最近的一个时刻
            idx = np.searchsorted(self.t_arr, t_img)
            if idx <= 0:
                nearest_idx = 0
            elif idx >= len(self.t_arr):
                nearest_idx = len(self.t_arr) - 1
            else:
                # 比较 idx 和 idx-1 哪个更近
                if abs(self.t_arr[idx] - t_img) < abs(self.t_arr[idx - 1] - t_img):
                    nearest_idx = idx
                else:
                    nearest_idx = idx - 1

            # 时间差检查
            dt = abs(self.t_arr[nearest_idx] - t_img)
            if dt > max_time_diff:
                # 图像时间与传感器时间差太大，认为无法对齐，跳过
                continue

            # 确保可以截出完整窗口 [nearest_idx - (L-1) ... nearest_idx]
            start_idx = nearest_idx - (window_size - 1)
            if start_idx < 0:
                # 太靠前，窗口放不下，直接跳过
                continue

            samples.append(
                {
                    "img_path": img_path,
                    "center_idx": nearest_idx,
                    "start_idx": start_idx,
                    "label": label,
                }
            )

        if len(samples) == 0:
            raise RuntimeError("没有任何图像与传感器序列成功对齐，请检查时间戳和 max_time_diff 设置。")

        self.samples = samples
        print(f"[MultiModalMagImuImageDataset] 有效样本数: {len(self.samples)}")
        print(f"[MultiModalMagImuImageDataset] 序列长度 N_seq={len(self.t_arr)}, 特征维数 C_feat={self.feats.shape[1]}")

    # ===================== Dataset 接口 =====================

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        start = s["start_idx"]
        center = s["center_idx"]
        label = s["label"]
        img_path = s["img_path"]

        end = center + 1  # Python 切片右开区间
        seq = self.feats[start:end]  # [L, C_feat]

        if self.to_tensor:
            seq = torch.from_numpy(seq).float()
            label = torch.tensor(label, dtype=torch.long)

        # 读取图像
        img = Image.open(img_path).convert("RGB")
        if self.img_transform is not None:
            img = self.img_transform(img)

        return seq, img, label


# ===================== 自测用例（可选） =====================

if __name__ == "__main__":
    """
    简单自测：
      - 这里的路径请换成你自己的实际路径
      - 只用于确认 Dataset 是否能正常跑通
    """
    from torchvision import transforms

    imu_path = "./data/mag+imu/20251222/output.txt"
    mag_path = "./data/mag+imu/20251222/mag_serial.txt"
    image_root = "./data/pics/20251222"  # 你的图片目录
    image_label_csv = "./image_labels.csv"

    dataset = MultiModalMagImuImageDataset(
        imu_txt_path=imu_path,
        mag_txt_path=mag_path,
        image_root=image_root,
        image_label_csv=image_label_csv,
        imu_first_col=82,
        imu_num_cols=13,
        mag_cols=(0, 1, 2),
        window_size=10,
        drop_unlabeled=True,
        max_time_diff=0.2,
        img_transform=transforms.ToTensor(),
        to_tensor=True,
    )

    print("Dataset length:", len(dataset))
    seq, img, label = dataset[0]
    print("seq.shape:", seq.shape)   # 预期: [10, C_feat]
    print("img.shape:", img.shape)   # 预期: [3, H, W]
    print("label:", label)