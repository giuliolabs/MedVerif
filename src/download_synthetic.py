import csv
from pathlib import Path
import numpy as np
from PIL import Image
from datasets import load_dataset
from tqdm import tqdm

N = 5000
OUT = Path("data/raw/synthetic")
OUT.mkdir(parents=True, exist_ok=True)

def to_pil(raw):
    arr = np.asarray(raw)
    if arr.ndim == 3 and arr.shape[0] in (1, 3):      # channels-first -> channels-last
        arr = np.moveaxis(arr, 0, -1)
    if arr.ndim == 3:
        arr = arr.mean(axis=-1)                        # to greyscale
    arr = arr.astype(np.float32)
    lo, hi = arr.min(), arr.max()
    if hi <= 1.0 and lo >= -1.0:                       # stored as [0,1] or [-1,1]
        arr = (arr - lo) / max(hi - lo, 1e-8) * 255 if lo < 0 else arr * 255
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")

ds = load_dataset("raman07/SynthCheX-75K-v2", split="train", streaming=True)

with open("data/raw/synthetic_labels.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "label"])
    for i, ex in enumerate(tqdm(ds.take(N), total=N)):
        if i == 0:
            a = np.asarray(ex["image"])
            print(f"\nFirst image: shape={a.shape}, dtype={a.dtype}, min={a.min()}, max={a.max()}")
        name = f"sana_{i:05d}.png"
        to_pil(ex["image"]).resize((512, 512), Image.BICUBIC).save(OUT / name)
        writer.writerow([name, ex["label"]])