import os
from PIL import Image, ImageFile
from utils import MultiModalSegmentXYDataset

ImageFile.LOAD_TRUNCATED_IMAGES = True  # 允许尽量读出来再重存

in_dir  = "./data/pics/20260304223411_padded_10hz_v2"
out_dir = "./data/pics/20260304223411_padded_10hz_v2_fixed"
os.makedirs(out_dir, exist_ok=True)

bad = []
for fn in sorted(os.listdir(in_dir)):
    if not fn.lower().endswith((".jpg",".jpeg",".png")):
        continue
    src = os.path.join(in_dir, fn)
    dst = os.path.join(out_dir, fn.rsplit(".",1)[0] + ".jpg")
    try:
        with Image.open(src) as im:
            im = im.convert("RGB")
            im.load()
            im.save(dst, "JPEG", quality=95, optimize=True)
    except Exception as e:
        bad.append((src, repr(e)))

print("fixed saved to:", out_dir)
print("bad count:", len(bad))
for p,e in bad[:30]:
    print("[BAD]", p, e)




