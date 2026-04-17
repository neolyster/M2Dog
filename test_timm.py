"""
Test timm pretrained Swin-Tiny:
- auto-download pretrained weights
- extract last stage feature map
- convert to vision tokens
"""

import os
import torch
import timm

def main():
    # 1) Basic environment info
    print("PyTorch:", torch.__version__)
    print("timm:", timm.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("CUDA device:", torch.cuda.get_device_name(0))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2) Load pretrained Swin-Tiny as feature extractor (last stage only)
    model_name = "swin_tiny_patch4_window7_224.ms_in1k"
    print(f"\nLoading model: {model_name} (pretrained=True)")

    backbone = timm.create_model(
        model_name,
        pretrained=True,
        features_only=True,      # return multi-stage feature maps
        out_indices=(3,),        # only last stage (stage4)
    ).to(device).eval()

    # 3) Fake input (same size you will use after resize)
    x = torch.randn(2, 3, 224, 224, device=device)

    with torch.no_grad():
        feats = backbone(x)      # list with one element because out_indices=(3,)
        last = feats[0]          # B x C x H x W

    print("\nLast feature map shape:", tuple(last.shape))

    # 4) Convert last feature map to tokens: B x (H*W) x C
    vision_tokens = last.flatten(2).transpose(1, 2)
    print("Vision tokens shape:", tuple(vision_tokens.shape))

    # 5) Example: project tokens to fusion dimension d
    B, N, C = vision_tokens.shape
    d = 256
    proj = torch.nn.Linear(C, d).to(device).eval()

    with torch.no_grad():
        tokens_d = proj(vision_tokens)

    print("Projected tokens shape:", tuple(tokens_d.shape))
    print(f"(Expect: B={B}, N={N}, d={d})")

    # 6) Optional: show where torch hub checkpoints are cached (common default)
    # Note: actual path can differ by OS/env; this is typical on Linux.
    home = os.path.expanduser("~")
    print("\nTypical torch hub cache dir (Linux):", os.path.join(home, ".cache/torch/hub/checkpoints/"))
    print("Done.")

if __name__ == "__main__":
    main()
