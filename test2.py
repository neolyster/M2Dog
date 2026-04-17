import torch
from torch.utils.data import DataLoader, random_split
from utils import MultiModalSegmentXYDataset

# --- 数据路径（按你的实际路径修改） ---
IMU_TXT = "./data/mag+imu/2026-01-14_22-12-36/output.txt"
MAG_TXT = "./data/mag+imu/2026-01-14_22-12-36/mag_serial.txt"
ODOM_CSV = "./data/mag+imu/2026-01-14_22-12-36/odom_path_data.csv"
IMG_ROOT = './data/pics/20260114221132_fixed'
# --- 行号/序号范围（按你实际可用区间修改） ---
IMU_START, IMU_END = 1960, 13025
MAG_START, MAG_END = 1960, 13025
ODOM_START, ODOM_END = 363, 11428
IMG_START, IMG_END = 2579, 13644     # 这里不用图像，只是占位
SEQ_WINDOW_SIZE = 100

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
all_xy = []
for i in range(len(dataset)):
    _, _, label, _ = dataset[i]
    all_xy.append(label[:2].unsqueeze(0))
all_xy = torch.cat(all_xy, dim=0)  # [N,2]

print("label mean:", all_xy.mean(0))
print("label median:", all_xy.median(0).values)
print("label std:", all_xy.std(0))