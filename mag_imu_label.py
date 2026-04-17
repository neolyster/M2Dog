#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
mag_imu_dataset.py

功能：
  - 同时读取 mag_serial.txt（惯导 IMU）和 output.txt（磁场），按时间轴近似对齐。
  - 从 mag_serial.txt 中取第 82 列起的 13 个惯导通道。
  - 从 output.txt 中取 Bx, By, Bz 三个磁场通道。
  - 允许两个文件行数不一致：自动截断为 min(N_imu, N_mag) 行，尾部多余行丢弃。
  - 基于时间戳和预定义的轨迹段（ADVANCED_SEGMENTS_DEF）生成进度标签 0..K-1。
  - 提供两个 Dataset：
      1) MagImuPointDataset: 点级别样本 x[t, C] + label[t]
      2) MagImuWindowDataset: 窗口级样本 seq[ L, C ] + label_center

用法示例：
  from mag_imu_dataset import MagImuPointDataset, MagImuWindowDataset

  point_ds = MagImuPointDataset(imu_txt_path, mag_txt_path, ...)
  window_ds = MagImuWindowDataset(point_ds, window_size=10, stride=1, ...)
"""

import math
from datetime import datetime
from typing import List, Dict, Any, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset


# ===================== 0. 配置：进度标签段定义 =====================

# 进度标签类别数
K = 10

# 你的四段“去程/回程”定义
ADVANCED_SEGMENTS_DEF = [
    {
        "name": "lap1_forward",
        "t_start": "20251222214201",
        "t_end":   "20251222214248",
        "type": "forward",
    },
    {
        "name": "lap1_return",
        "t_start": "20251222214305",
        "t_end":   "20251222214354",
        "type": "return",
    },
    {
        "name": "lap2_forward",
        "t_start": "20251222214408",
        "t_end":   "20251222214456",
        "type": "forward",
    },
    {
        "name": "lap2_return",
        "t_start": "20251222214512",
        "t_end":   "20251222214555",
        "type": "return",
    },
]

# 若未来想用简单的整段形式，可在这里填入 ("YYYYMMDDHHMMSS", "YYYYMMDDHHMMSS")
SEGMENTS_RAW: List[tuple] = []


# ===================== 1. 时间 & 标签工具函数 =====================

def parse_segment_time_str(t_str: str) -> float:
    """
    将 segment 定义里的 'YYYYMMDDHHMMSS' 转为 Unix 时间戳（秒）
    例如: '20251222214201'
    """
    dt = datetime.strptime(t_str, "%Y%m%d%H%M%S")
    return dt.timestamp()


def parse_sensor_time_str(t_str: str) -> float:
    """
    将 txt 第一列里的 'YYYY-MM-DD_HH-MM-SS.mmm' 转为 Unix 时间戳（秒）

    例如: '2025-12-22_21-36-57.832'
    """
    try:
        dt = datetime.strptime(t_str, "%Y-%m-%d_%H-%M-%S.%f")
    except ValueError:
        dt = datetime.strptime(t_str, "%Y-%m-%d_%H-%M-%S")
    return dt.timestamp()


def build_segments_advanced(def_list: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    segments: List[Dict[str, Any]] = []
    for item in def_list:
        t_start = parse_segment_time_str(item["t_start"])
        t_end = parse_segment_time_str(item["t_end"])
        segments.append({
            "name": item.get("name", "seg"),
            "t_start": t_start,
            "t_end": t_end,
            "type": item.get("type", "lap"),
        })
    return segments


def build_segments(use_advanced: bool = True) -> List[Dict[str, Any]]:
    """
    构造 segments 列表
    """
    if use_advanced:
        return build_segments_advanced(ADVANCED_SEGMENTS_DEF)
    else:
        if not SEGMENTS_RAW:
            raise RuntimeError("SEGMENTS_RAW is empty.")
        segments: List[Dict[str, Any]] = []
        for idx, (t_start_str, t_end_str) in enumerate(SEGMENTS_RAW):
            t_start = parse_segment_time_str(t_start_str)
            t_end = parse_segment_time_str(t_end_str)
            segments.append({
                "name": f"lap_{idx + 1}",
                "t_start": t_start,
                "t_end": t_end,
                "type": "lap",
            })
        return segments


def get_segment_for_time(t: float, segments: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    给定一个时间戳 t，从 segments 中找到它所属的时间段。
    如果找不到（不在任何段内），返回 None。
    """
    for seg in segments:
        if seg["t_start"] <= t <= seg["t_end"]:
            return seg
    return None


def progress_label(t: float, seg: Dict[str, Any], K: int = 10, reverse: bool = False) -> int:
    """
    根据时间 t 在段 seg 中的位置，生成 0..K-1 的进度标签。
    reverse = True 时，对标签做反向（回程）。
    """
    t0 = seg["t_start"]
    t1 = seg["t_end"]
    if t1 <= t0:
        return -1
    p = (t - t0) / (t1 - t0)
    p = max(0.0, min(1.0, p))
    y = int(math.floor(p * K))
    y = min(K - 1, max(0, y))
    if reverse:
        y = K - 1 - y
    return y


# ===================== 2. 点级别 Dataset：MagImuPointDataset =====================

class MagImuPointDataset(Dataset):
    """
    同时读取 mag_serial.txt (IMU) 和 output.txt (磁场)，在时间戳大致对齐且采样率一致的前提下，
    将两者按行拼接成一个特征向量，并基于时间戳生成进度标签。

    假设：
      - mag_serial.txt 每行:
            time_str  v1 v2 v3 ...
        第 1 列: 时间字符串 'YYYY-MM-DD_HH-MM-SS.mmm'
        第 82 列开始: 惯导相关 13 维 (四元数4 + 角速度3 + 加速度3 + RPY3)

      - output.txt 每行:
            time_str  Bx By Bz ...
        第 1 列: 时间字符串 (与 mag_serial 大致一致)
        第 2~4 列: Bx, By, Bz

    特性：
      - 若两个文件行数不一致：自动截断为前 min(N_imu, N_mag) 行，尾部多余行丢弃；
      - 时间戳不完全一致时，仅打印 warning，不抛异常。

    输出：
      __getitem__ -> dict:
        {
            "x": Tensor[C],      # 13 维 IMU + 3 维磁场 = 16 维（默认）
            "y": LongTensor[],   # 进度标签 in [0, K-1]，未标注为 -1（可选择丢弃）
            "segment_name": str,
            "time_str": str,
        }
    """

    def __init__(
        self,
        imu_txt_path: str,
        mag_txt_path: str,
        imu_first_col: int = 82,
        imu_num_cols: int = 13,
        mag_cols: Sequence[int] = (0, 1, 2),
        k: int = K,
        segments: Optional[List[Dict[str, Any]]] = None,
        drop_unlabeled: bool = True,
        to_tensor: bool = True,
    ):
        super().__init__()
        self.imu_txt_path = imu_txt_path
        self.mag_txt_path = mag_txt_path
        self.imu_first_col = imu_first_col
        self.imu_num_cols = imu_num_cols
        self.mag_cols = list(mag_cols)
        self.k = k
        self.to_tensor = to_tensor

        # 段定义
        self.segments = segments if segments is not None else build_segments(use_advanced=True)

        # ==== 1) 读取 IMU 文件 ====
        imu_raw = []
        with open(imu_txt_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                imu_raw.append(parts)
        imu_raw = np.array(imu_raw, dtype=object)  # [N_imu, 1+M_imu]

        # ==== 2) 读取磁场文件 ====
        mag_raw = []
        with open(mag_txt_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                mag_raw.append(parts)
        mag_raw = np.array(mag_raw, dtype=object)  # [N_mag, 1+M_mag]

        # ==== 3) 行数对齐（只保留前 min(N_imu, N_mag) 行） ====
        N_imu = imu_raw.shape[0]
        N_mag = mag_raw.shape[0]
        N = min(N_imu, N_mag)

        if N_imu != N_mag:
            print(f"[WARN] IMU 行数 {N_imu} 与 MAG 行数 {N_mag} 不一致，"
                  f"将自动截断为前 {N} 行对齐（尾部多余行丢弃）。")

        imu_raw = imu_raw[:N]
        mag_raw = mag_raw[:N]

        # ==== 4) 时间字符串 & 数值转换 ====
        imu_time_strs = imu_raw[:, 0].astype(str)
        imu_vals = imu_raw[:, 1:].astype(np.float32)  # 去掉时间后剩下所有数值
        t_imu = np.array([parse_sensor_time_str(s) for s in imu_time_strs], dtype=float)

        mag_time_strs = mag_raw[:, 0].astype(str)
        mag_vals = mag_raw[:, 1:].astype(np.float32)
        t_mag = np.array([parse_sensor_time_str(s) for s in mag_time_strs], dtype=float)

        # 惯导列索引（相对 vals）
        imu_start = imu_first_col - 2  # 文件第2列->vals第0列，所以82->80
        imu_end = imu_start + imu_num_cols
        imu_feat = imu_vals[:, imu_start:imu_end]  # [N, imu_num_cols]

        # 磁场特征（默认去掉时间后的 0,1,2 列）
        mag_feat = mag_vals[:, self.mag_cols]      # [N, len(mag_cols)]，默认 3

        # ==== 5) 时间戳一致性检查（软检查，仅告警不抛异常） ====
        # 先看字符串是否完全一致
        num_mismatch = 0
        for i in range(N):
            if imu_time_strs[i] != mag_time_strs[i]:
                num_mismatch += 1
        if num_mismatch > 0:
            print(f"[WARN] 有 {num_mismatch} 行 IMU/MAG 时间字符串不完全一致，"
                  f"将进一步做数值时间戳检查。")

        # 数值时间戳检查，只打印警告，不中断
        if not np.allclose(t_imu, t_mag, atol=1e-3):
            max_diff = float(np.max(np.abs(t_imu - t_mag)))
            print(f"[WARN] IMU 与 MAG 数值时间戳存在偏差（max_diff={max_diff:.4f}s），"
                  "当前实现将继续按当前顺序对齐使用。")

        # 时间采用 IMU 的
        t_all = t_imu
        time_strs_all = imu_time_strs

        # ==== 6) 拼接 IMU + MAG 特征 ====
        x_all = np.concatenate([imu_feat, mag_feat], axis=1)  # [N, C]

        # ==== 7) 为每个时间点生成进度标签 ====
        labels = []
        seg_names = []
        for t in t_all:
            seg = get_segment_for_time(t, self.segments)
            if seg is None:
                labels.append(-1)
                seg_names.append("")
                continue
            seg_type = seg.get("type", "lap")
            reverse = (seg_type == "return")
            y = progress_label(t, seg, K=self.k, reverse=reverse)
            labels.append(y)
            seg_names.append(seg["name"])

        labels = np.array(labels, dtype=np.int64)
        seg_names = np.array(seg_names, dtype=object)

        # ==== 8) 可选：丢掉未标注样本 ====
        if drop_unlabeled:
            mask = labels >= 0
            x_all = x_all[mask]
            labels = labels[mask]
            seg_names = seg_names[mask]
            time_strs_all = time_strs_all[mask]
            t_all = t_all[mask]

        self.x = x_all.astype(np.float32)   # [N_eff, C]
        self.y = labels                     # [N_eff]
        self.seg_names = seg_names
        self.time_strs = time_strs_all
        self.t_all = t_all

        print(f"[MagImuPointDataset] Loaded IMU: {imu_txt_path}")
        print(f"[MagImuPointDataset] Loaded MAG: {mag_txt_path}")
        print(f"  - original lines: IMU={N_imu}, MAG={N_mag}, used={len(self.y)}")
        print(f"  - feature dims (IMU+MAG): {self.x.shape[1]}")
        if len(self.y) > 0:
            print(f"  - label range: {self.y.min()} .. {self.y.max()}")
        print(f"  - segments used: {[s['name'] for s in self.segments]}")

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        feat = self.x[idx]             # numpy [C]
        label = self.y[idx]            # int
        seg_name = self.seg_names[idx]
        t_str = self.time_strs[idx]

        if self.to_tensor:
            feat = torch.from_numpy(feat).float()
            label = torch.tensor(label, dtype=torch.long)

        return {
            "x": feat,             # [C] 例如 16
            "y": label,
            "segment_name": seg_name,
            "time_str": t_str,
        }


# ===================== 3. 窗口级 Dataset：MagImuWindowDataset =====================

class MagImuWindowDataset(Dataset):
    """
    基于 MagImuPointDataset 的输出，构造窗口样本：
      - 输入 point_dataset.x: [N, C], point_dataset.y: [N]
      - 窗口大小 window_size = L，步长 stride
      - 每个样本:
          seq: [L, C]
          label: 窗口中心点的标签 y_center

    通常用于 1D CNN / Transformer 输入 [B, L, C]。
    """

    def __init__(
        self,
        point_dataset: MagImuPointDataset,
        window_size: int = 10,
        stride: int = 1,
        drop_unlabeled: bool = True,
        to_tensor: bool = True,
    ):
        super().__init__()
        self.point_dataset = point_dataset
        self.window_size = window_size
        self.stride = stride
        self.to_tensor = to_tensor

        x_all = point_dataset.x   # [N, C]
        y_all = point_dataset.y   # [N]
        time_strs = point_dataset.time_strs

        N = x_all.shape[0]
        if N < window_size:
            raise ValueError(f"N={N} < window_size={window_size}")

        starts = list(range(0, N - window_size + 1, stride))

        self.samples = []  # list of (start_idx, label)
        for s in starts:
            e = s + window_size
            center = s + window_size // 2
            label = y_all[center]
            if drop_unlabeled and label < 0:
                continue
            self.samples.append((s, label))

        self.x_all = x_all
        self.y_all = y_all
        self.time_strs = time_strs

        print(f"[MagImuWindowDataset] N={N}, window_size={window_size}, stride={stride}, "
              f"total_windows={len(starts)}, valid_samples={len(self.samples)}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s, label = self.samples[idx]
        e = s + self.window_size
        seq = self.x_all[s:e, :]  # [L, C]

        if self.to_tensor:
            seq = torch.from_numpy(seq).float()
            label = torch.tensor(label, dtype=torch.long)

        return seq, label


# ===================== 4. 简单自测 =====================

if __name__ == "__main__":
    from torch.utils.data import DataLoader

    # TODO: 把这两个路径改成你的实际路径
    imu_path = "./data/mag+imu/20251222/output.txt"
    mag_path = "./data/mag+imu/20251222/mag_serial.txt"

    # ---- 点级别 Dataset 测试 ----
    point_dataset = MagImuPointDataset(
        imu_txt_path=imu_path,
        mag_txt_path=mag_path,
        imu_first_col=82,
        imu_num_cols=13,
        mag_cols=(0, 1, 2),
        k=K,
        drop_unlabeled=True,
        to_tensor=True,
    )

    print("\n===== POINT DATASET FIRST 10 SAMPLES =====")
    num_show = min(10, len(point_dataset))
    for i in range(num_show):
        item = point_dataset[i]
        x = item["x"]
        y = item["y"].item()
        seg = item["segment_name"]
        t_str = item["time_str"]
        feat_preview = x[:5].cpu().numpy()
        print(f"[{i:03d}] time={t_str}, seg={seg}, label={y}, x_dim={x.shape[0]}, x[:5]={feat_preview}")

    # ---- 窗口级 Dataset 测试 ----
    window_size = 10
    stride = 1
    window_dataset = MagImuWindowDataset(
        point_dataset=point_dataset,
        window_size=window_size,
        stride=stride,
        drop_unlabeled=True,
        to_tensor=True,
    )

    loader = DataLoader(window_dataset, batch_size=8, shuffle=False, drop_last=False)
    print("\n===== WINDOW DATASET FIRST BATCH =====")
    for seq, label in loader:
        # seq: [B, L, C]
        # label: [B]
        print("seq.shape =", seq.shape)
        print("label.shape =", label.shape)
        print("labels[0:8] =", label[:8].tolist())
        break
    y_all = point_dataset.y           # numpy array
    print("\n===== POINT LABEL SUMMARY =====")
    print("样本总数:", len(y_all))
    print("label 最小值:", y_all.min(), "最大值:", y_all.max())
    unique, counts = np.unique(y_all, return_counts=True)
    print("标签种类及数量:")
    for u, c in zip(unique.tolist(), counts.tolist()):
        print(f"  label={u}: {c} samples")

    print("\n===== POINT DATASET FIRST 10 SAMPLES =====")
    num_show = min(10, len(point_dataset))
    for i in range(num_show):
        item = point_dataset[i]
        x = item["x"]
        y = item["y"].item()
        seg = item["segment_name"]
        t_str = item["time_str"]
        feat_preview = x[:5].cpu().numpy()
        print(f"[{i:03d}] time={t_str}, seg={seg}, label={y}, x_dim={x.shape[0]}, x[:5]={feat_preview}")
