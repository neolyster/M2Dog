#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
根据图片文件名中的时间戳（格式：YYYYMMDDHHMMSS），
以及手动给定的“去程/回程时间段”，
为每一张图片构造一个离散的“位置进度标签”。

标签构造规则：
  1) 对每一段轨迹（比如每一圈的去程/回程）给出起止时间 [t_start, t_end]
  2) 对时间 t 计算归一化进度：
       p = (t - t_start) / (t_end - t_start)
  3) 将进度区间 [0,1] 均匀划分为 K 份，标签：
       y = floor(p * K)，并裁剪到 [0, K-1]
"""

import os
import math
import csv
from datetime import datetime
from typing import List, Dict, Any

# ===================== 用户需要修改的配置 =====================

# 图片所在目录
IMAGE_DIR = r"./data/pics/20251222"          # TODO: 改成你的图片目录，比如 r"D:\data\imgs"

# 输出 CSV 文件路径
OUT_CSV = r"./image_labels.csv"

# 每一条轨迹划分的段数 K（标签范围为 0 ... K-1）
K = 20

# 如果你只是“按整圈”划分，可以用 SEGMENTS_RAW。
# 这里我们启用“去程/回程”的高级写法：
USE_ADVANCED_SEGMENTS = True

# 高级写法：一圈拆成去程 + 回程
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

# 下面这个是“整圈一段”的简单写法，这里不用，留空即可
SEGMENTS_RAW = [
    # 例如：
    # ("20251222214201", "20251222214354"),
]


# ===================== 工具函数区 =====================

def parse_time_str(t_str: str) -> float:
    """
    将 'YYYYMMDDHHMMSS' 转换为 Unix 时间戳（秒，float）
    """
    dt = datetime.strptime(t_str, "%Y%m%d%H%M%S")
    return dt.timestamp()


def parse_time_from_filename(fname: str) -> float:
    """
    从文件名中解析时间戳（不含路径），假定格式为 'YYYYMMDDHHMMSS.jpg'
    """
    base = os.path.basename(fname)
    stem = os.path.splitext(base)[0]  # 去掉扩展名，例如 '20251222213844'
    return parse_time_str(stem)


def build_segments_from_raw(raw_list: List[tuple]) -> List[Dict[str, Any]]:
    """
    将简单的 [("start_str", "end_str"), ...] 转换为带 name/type 的 segments
    每一条视为一圈，type 都为 "lap"。
    """
    segments: List[Dict[str, Any]] = []
    for idx, (t_start_str, t_end_str) in enumerate(raw_list):
        t_start = parse_time_str(t_start_str)
        t_end = parse_time_str(t_end_str)
        seg = {
            "name": f"lap_{idx + 1}",
            "t_start": t_start,
            "t_end": t_end,
            "type": "lap",  # 不区分去程/回程时统一叫 lap
        }
        segments.append(seg)
    return segments


def build_segments_advanced(def_list: List[Dict[str, str]]) -> List[Dict[str, Any]]:
    """
    将高级写法的段定义（含 name / t_start_str / t_end_str / type）转换为统一结构
    """
    segments: List[Dict[str, Any]] = []
    for item in def_list:
        t_start = parse_time_str(item["t_start"])
        t_end = parse_time_str(item["t_end"])
        seg = {
            "name": item.get("name", "seg"),
            "t_start": t_start,
            "t_end": t_end,
            "type": item.get("type", "lap"),
        }
        segments.append(seg)
    return segments


def get_segment_for_time(t: float, segments: List[Dict[str, Any]]) -> Dict[str, Any]:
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
    计算时间 t 在某一段 seg 内的离散标签（0..K-1）

    reverse=True 时，标签做反向映射（用于回程可选）
    """
    t0 = seg["t_start"]
    t1 = seg["t_end"]
    if t1 <= t0:
        return -1  # 异常情况

    p = (t - t0) / (t1 - t0)         # 归一化进度 [0,1]
    p = max(0.0, min(1.0, p))        # 数值裁剪
    y = int(math.floor(p * K))       # 离散化
    y = min(K - 1, max(0, y))        # 保证在 0..K-1

    if reverse:
        y = K - 1 - y

    return y


# ===================== 主流程 =====================

def main():
    # 1) 构造 segments
    if USE_ADVANCED_SEGMENTS:
        segments = build_segments_advanced(ADVANCED_SEGMENTS_DEF)
    else:
        if not SEGMENTS_RAW:
            raise RuntimeError("未开启高级段定义且 SEGMENTS_RAW 为空，请至少配置一种段定义方式！")
        segments = build_segments_from_raw(SEGMENTS_RAW)

    print(f"[INFO] 共定义 {len(segments)} 条轨迹段：")
    for seg in segments:
        print(f"  - {seg['name']}: {datetime.fromtimestamp(seg['t_start'])} "
              f"~ {datetime.fromtimestamp(seg['t_end'])}, type={seg['type']}")

    # 2) 遍历图片目录，为每张图片计算标签
    labels_for_images = []  # list of (filename, label, segment_name)

    if not os.path.isdir(IMAGE_DIR):
        raise RuntimeError(f"IMAGE_DIR 不存在，请检查路径: {IMAGE_DIR}")

    image_files = sorted(os.listdir(IMAGE_DIR))
    n_processed = 0

    for fname in image_files:
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        t_img = parse_time_from_filename(fname)
        seg = get_segment_for_time(t_img, segments)

        if seg is None:
            # 不在任何轨迹段内，标签置为 -1
            labels_for_images.append((fname, -1, ""))
            continue

        # forward 段：reverse=False；return 段：reverse=True
        seg_type = seg.get("type", "lap")
        reverse = (seg_type == "return")

        y = progress_label(t_img, seg, K=K, reverse=reverse)
        labels_for_images.append((fname, y, seg["name"]))
        n_processed += 1

    print(f"[INFO] 有效处理图片数量：{n_processed} 张")

    # 3) 写出 CSV
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label", "segment"])
        for fname, label, seg_name in labels_for_images:
            writer.writerow([fname, label, seg_name])

    print(f"[INFO] 标签已写入: {OUT_CSV}")


if __name__ == "__main__":
    main()
