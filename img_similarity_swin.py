#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute image similarity using pretrained Swin-Tiny (timm).
Images are fixed in ./pics directory.
"""

import os
import torch
import torch.nn.functional as F
import timm
from PIL import Image
from torchvision import transforms

# =========================
# 固定图片路径（你只改这里）
# =========================
IMG_DIR = "./pics/20251222"
IMG1_NAME = "20251222214105.jpg"
IMG2_NAME = "20251222214409.jpg"
# =========================

def build_transform(img_size=224):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

@torch.no_grad()
def extract_feature(model, img_path, device, tfm):
    img = Image.open(img_path).convert("RGB")
    x = tfm(img).unsqueeze(0).to(device)   # [1,3,224,224]
    feat = model(x)                        # [1,C]
    feat = F.normalize(feat, dim=-1)       # L2 normalize
    return feat

def main():
    img1_path = os.path.join(IMG_DIR, IMG1_NAME)
    img2_path = os.path.join(IMG_DIR, IMG2_NAME)

    assert os.path.exists(img1_path), f"Not found: {img1_path}"
    assert os.path.exists(img2_path), f"Not found: {img2_path}"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # 预训练 Swin-Tiny（自动下载权重）
    model_name = "swin_tiny_patch4_window7_224.ms_in1k"
    print("Loading model:", model_name)
    model = timm.create_model(
        model_name,
        pretrained=True,
        num_classes=0   # 去掉分类头，直接输出特征
    ).to(device).eval()

    tfm = build_transform(img_size=224)

    f1 = extract_feature(model, img1_path, device, tfm)
    f2 = extract_feature(model, img2_path, device, tfm)

    # 余弦相似度
    sim = (f1 @ f2.t()).item()
    dist = 1.0 - sim

    print(f"\nImage 1: {img1_path}")
    print(f"Image 2: {img2_path}")
    print(f"Cosine similarity: {sim:.6f}")
    print(f"Cosine distance : {dist:.6f}")

if __name__ == "__main__":
    main()
