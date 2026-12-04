"""Test data for the functional cases: python make_fixtures.py OUTDIR  (needs Pillow and scikit-learn: server/.venv)."""
import csv
import io
import os
import random
import shutil
import sys
import zipfile

from PIL import Image, ImageDraw, ImageFilter

OUT = sys.argv[1]
rng = random.Random(11)


def jpeg(img: Image.Image) -> bytes:
    b = io.BytesIO()
    img.save(b, "JPEG", quality=90)
    return b.getvalue()


def bg(w=128, h=128):
    base = (rng.randint(170, 235), rng.randint(170, 235), rng.randint(170, 235))
    img = Image.new("RGB", (w, h), base)
    d = ImageDraw.Draw(img)
    for _ in range(30):
        x, y, r = rng.randint(0, w), rng.randint(0, h), rng.randint(2, 7)
        d.ellipse((x - r, y - r, x + r, y + r), fill=tuple(max(0, min(255, v + rng.randint(-18, 18))) for v in base))
    return img.filter(ImageFilter.GaussianBlur(0.6))


def animal(kind: str) -> bytes:
    img = bg()
    d = ImageDraw.Draw(img)
    cx, cy = rng.randint(52, 76), rng.randint(60, 80)
    if kind == "cat":  # a grey body with pointed ears
        d.ellipse((cx - 30, cy - 18, cx + 30, cy + 26), fill=(rng.randint(110, 150),) * 3)
        d.polygon([(cx - 26, cy - 12), (cx - 14, cy - 40), (cx - 4, cy - 14)], fill=(120, 120, 120))
        d.polygon([(cx + 26, cy - 12), (cx + 14, cy - 40), (cx + 4, cy - 14)], fill=(120, 120, 120))
    else:  # a brown body with floppy ears
        d.ellipse((cx - 32, cy - 20, cx + 32, cy + 26), fill=(rng.randint(120, 160), rng.randint(80, 100), 50))
        d.ellipse((cx - 36, cy - 26, cx - 18, cy + 4), fill=(90, 60, 30))
        d.ellipse((cx + 18, cy - 26, cx + 36, cy + 4), fill=(90, 60, 30))
    d.ellipse((cx - 10, cy - 4, cx - 4, cy + 2), fill=(20, 20, 20))
    d.ellipse((cx + 4, cy - 4, cx + 10, cy + 2), fill=(20, 20, 20))
    return jpeg(img)


def write(path: str, data: bytes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "wb").write(data)


shutil.rmtree(OUT, ignore_errors=True)
# FR-05_01 / FR-05_02: cat/ and dog/, 20 images each
for kind in ("cat", "dog"):
    for i in range(20):
        write(f"{OUT}/catdog/{kind}/{kind}_{i:02d}.jpg", animal(kind))
# FR-05_03: ten files, one of them text renamed .jpg
for kind, n in (("cat", 4), ("dog", 5)):
    for i in range(n):
        write(f"{OUT}/catdog_bad/{kind}/{kind}_{i:02d}.jpg", animal(kind))
write(f"{OUT}/catdog_bad/cat/broken.jpg", b"this is not an image, it is a text file renamed to .jpg\n")
# FR-05_04: wine.csv (178 rows, target "class"), and a 20-row batch without the target
from sklearn.datasets import load_wine

wine = load_wine(as_frame=True)
frame = wine.frame.copy()
frame["class"] = frame["target"].map(lambda v: f"class_{v}")
frame = frame.drop(columns=["target"])
cols = ["class"] + [c for c in frame.columns if c != "class"]
os.makedirs(OUT, exist_ok=True)
frame[cols].to_csv(f"{OUT}/wine.csv", index=False)
frame.drop(columns=["class"]).sample(20, random_state=3).to_csv(f"{OUT}/wine_batch.csv", index=False)


# FR-05_05 / HT-06: a YOLO dataset with two classes, boxes known exactly, and background images
def scene(n_objects):
    w, h = 192, 128
    img = Image.new("RGB", (w, h), (rng.randint(150, 175),) * 3)
    d = ImageDraw.Draw(img)
    d.rectangle((0, h - 30, w, h), fill=(120, 120, 125))
    labels, placed = [], []
    for _ in range(n_objects):
        cls = rng.choice([0, 1])
        bw, bh = (rng.randint(30, 48), rng.randint(26, 40)) if cls == 0 else (rng.randint(54, 76), rng.randint(14, 20))
        for _ in range(40):
            x, y = rng.randint(4, w - bw - 4), rng.randint(20, h - bh - 6)
            if all(x + bw < a or x > c or y + bh < b or y > e for a, b, c, e in placed):
                break
        placed.append((x, y, x + bw, y + bh))
        d.rectangle((x, y, x + bw, y + bh), fill=(176, 124, 70) if cls == 0 else (110, 78, 44), outline=(60, 40, 20), width=2)
        labels.append(f"{cls} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
    return jpeg(img), "\n".join(labels) + ("\n" if labels else "")


for split, count in (("train", 24), ("val", 6)):
    for i in range(count):
        n = 0 if i % 8 == 7 else rng.randint(1, 3)  # every eighth image is a background image
        data, label = scene(n)
        write(f"{OUT}/yolo/images/{split}/img_{split}_{i:02d}.jpg", data)
        write(f"{OUT}/yolo/labels/{split}/img_{split}_{i:02d}.txt", label.encode())
open(f"{OUT}/yolo/data.yaml", "w").write("path: .\ntrain: images/train\nval: images/val\nnames:\n  0: box\n  1: pallet\n")
shutil.make_archive(f"{OUT}/yolo", "zip", f"{OUT}/yolo")
# FR-14_02: a model archive whose only weights are a pickle
with zipfile.ZipFile(f"{OUT}/pickle_model.zip", "w") as z:
    z.writestr("config.json", '{"architectures": ["ViTForImageClassification"], "model_type": "vit"}')
    z.writestr("pytorch_model.bin", os.urandom(2048))
# HT-08: 200 images of two classes; one in the wrong folder, duplicates, one corrupted file
for kind in ("cat", "dog"):
    for i in range(98):
        write(f"{OUT}/ht08/{kind}/{kind}_{i:03d}.jpg", animal(kind))
write(f"{OUT}/ht08/dog/misplaced_cat.jpg", animal("cat"))  # a cat in the dog folder
dup = open(f"{OUT}/ht08/cat/cat_000.jpg", "rb").read()
for k in range(3):
    write(f"{OUT}/ht08/cat/duplicate_of_000_{k}.jpg", dup)  # three duplicates of one image
write(f"{OUT}/ht08/dog/corrupt.jpg", b"\xff\xd8\xff\xe0 truncated jpeg")
print(sum(len(f) for _, _, f in os.walk(f"{OUT}/ht08")), "files in ht08")
