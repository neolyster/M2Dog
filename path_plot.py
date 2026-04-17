#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import os
import matplotlib.pyplot as plt

# ======== 直接在这里改路径 ========
csv_file = "./data/mag+imu/20260112/odom_path_data.csv"
save_file = "path_xy.png"
show_figure = True
# ===============================


def find_column(columns, candidates):
    for c in candidates:
        if c in columns:
            return c
    return None


if not os.path.exists(csv_file):
    raise FileNotFoundError(f"文件不存在: {csv_file}")

xs = []
ys = []

with open(csv_file, "r", newline="") as f:
    reader = csv.DictReader(f)
    columns = reader.fieldnames

    if not columns:
        raise ValueError("CSV 表头为空，无法解析。")

    # 兼容 rostopic echo -p 常见表头格式
    x_col = find_column(columns, [
        "field.pose.pose.position.x",
        "pose.pose.position.x",
        "field.pose.position.x",
        "pose.position.x",
        "x"
    ])

    y_col = find_column(columns, [
        "field.pose.pose.position.y",
        "pose.pose.position.y",
        "field.pose.position.y",
        "pose.position.y",
        "y"
    ])

    if x_col is None or y_col is None:
        print("没找到 position.x / position.y 对应的列。")
        print("当前 CSV 表头如下：")
        for c in columns:
            print(c)
        raise ValueError("CSV 列名不匹配。")

    print(f"使用列: x = {x_col}, y = {y_col}")

    for row in reader:
        try:
            x = float(row[x_col])
            y = float(row[y_col])
            xs.append(x)
            ys.append(y)
        except (ValueError, KeyError):
            continue

if len(xs) == 0:
    raise ValueError("没有读取到有效的 x, y 数据。")

plt.figure(figsize=(8, 6))
plt.plot(xs, ys, linewidth=1.5)
plt.xlabel("Position X [m]")
plt.ylabel("Position Y [m]")
plt.title("Trajectory XY")
plt.axis("equal")
plt.grid(True)
plt.tight_layout()
plt.savefig(save_file, dpi=200)
print(f"图已保存到: {save_file}")

if show_figure:
    plt.show()
else:
    plt.close()