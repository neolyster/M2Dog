#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Query image vs all images in ./pics, output Top-k most similar (Swin-Tiny, timm).
- Put images under ./pics
- Set QUERY_NAME and TOPK below
"""

import os
import glob
import torch
import torch.nn.functional as F
import timm
from PIL import Image
from torchvision import transforms

# =========================
# 配置区：只改这里即可
# =========================
IMG_DIR = "./pics/20251222"
QUERY_NAME = "20251222214431.jpg"   # 你的查询图文件名（在 pics 目录里）
TOPK = 5                   # 输出最相似的前 K 张
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
# =========================

def build_transform(img_size=224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

@torch.no_grad()
def extract_feature(model, img_path, device, tfm):
    img = Image.open(img_path).convert("RGB")
    x = tfm(img).unsqueeze(0).to(device)  # [1,3,224,224]
    feat = model(x)                        # [1,C]
    feat = F.normalize(feat, dim=-1)       # L2 normalize -> cosine similarity = dot
    return feat.squeeze(0)                 # [C]

def list_images(img_dir):
    files = []
    for ext in EXTS:
        files.extend(glob.glob(os.path.join(img_dir, f"*{ext}")))
        files.extend(glob.glob(os.path.join(img_dir, f"*{ext.upper()}")))
    # 去重并排序，保证输出稳定
    files = sorted(list(set(files)))
    return files

def main():
    query_path = os.path.join(IMG_DIR, QUERY_NAME)
    if not os.path.exists(query_path):
        raise FileNotFoundError(f"Query image not found: {query_path}")

    all_imgs = list_images(IMG_DIR)
    # 排除 query 本身
    cand_imgs = [p for p in all_imgs if os.path.abspath(p) != os.path.abspath(query_path)]
    if len(cand_imgs) == 0:
        raise RuntimeError(f"No candidate images found in {IMG_DIR} (besides query).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model_name = "swin_tiny_patch4_window7_224.ms_in1k"
    print("Loading model:", model_name)
    model = timm.create_model(model_name, pretrained=True, num_classes=0).to(device).eval()

    tfm = build_transform(img_size=224)

    # 1) 提取 query 特征
    q_feat = extract_feature(model, query_path, device, tfm)  # [C]

    # 2) 遍历候选图，计算相似度
    results = []
    for p in cand_imgs:
        try:
            f = extract_feature(model, p, device, tfm)
            sim = float(torch.dot(q_feat, f).item())  # cosine similarity
            results.append((sim, p))
        except Exception as e:
            print(f"[WARN] skip {p} due to error: {e}")

    if len(results) == 0:
        raise RuntimeError("All candidate images failed to process.")

    # 3) 排序输出 Top-k
    results.sort(key=lambda x: x[0], reverse=True)
    topk = results[: min(TOPK, len(results))]

    print("\n=== Query ===")
    print(query_path)
    print("\n=== Top-k Similar Images ===")
    for rank, (sim, p) in enumerate(topk, start=1):
        print(f"{rank:02d}. sim={sim:.6f}  file={p}")

    # 4) 可选：给出简单统计
    sims = [r[0] for r in results]
    print("\n=== Similarity Stats (all candidates) ===")
    print(f"count={len(sims)}  min={min(sims):.4f}  mean={sum(sims)/len(sims):.4f}  max={max(sims):.4f}")

if __name__ == "__main__":
    main()
